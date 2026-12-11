#!/usr/bin/env python3
"""Bind existing PfTimer records to complete cold PP4 host traces.

Integer-millisecond stream-event intervals include queue/host waits. They are
not GPU busy time and are never summed across owners into request wall time.
This reader does not establish which GDN or BLAS device symbol was launched.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


PHASES = (
    'embed+steps', 'hc read', 'gdn', 'qsa proj', 'qsa indexer', 'qsa select',
    'qsa attn', 'router+shared', 'host grouping', 'gather', 'wait copy',
    'dequant', 'gemm gate/up', 'gemm down', 'combine', 'ple', 'kv stage',
    'gdn conv+gates', 'gdn recurrence', 'gdn out proj', 'loop adapter',
    'handoff upload',
)
REQUIRED = {'hc read', 'gdn', 'gdn conv+gates', 'gdn recurrence', 'gdn out proj',
            'qsa proj', 'qsa select', 'qsa attn', 'gemm gate/up', 'gemm down'}
TIMING = re.compile(
    r'^strata prefill timing: (\d+) tokens, GPU timeline (\d+) ms, wall (\d+) ms, '
    r'host staging (\d+) ms, device (\d+) layers (\d+)\.\.(\d+) pos (\d+):(.*)$')
ENTRY = re.compile(r' ([^()]+?) (\d+) \((\d+\.\d)%\)')
HOST = re.compile(r'^strata prefill timing: host: chunk setup \(PLE rows, the expert stream plan\) '
                  r'(\d+) ms, waiting for each chunk (\d+) ms, '
                  r'after each chunk \(the draft layer, progress\) (\d+) ms, PLE (\d+) ms$')
SUMMARY = 'strata serve: prompt '


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def phase_line(line, number):
    match = TIMING.fullmatch(line)
    need(match is not None, 'Malformed or interleaved PfTimer record')
    n, timeline, wall, staging, device, lb, le, pos = map(int, match.groups()[:8])
    need(n > 0 and pos >= 0 and 0 <= device < 4 and (lb, le) == (10*device, 10*device+10),
         'Unexpected phase owner/extent')
    need(timeline > 0 and wall > 0 and timeline <= wall + max(2, wall/1000),
         'Invalid single-stream timeline/wall')
    entries, offset = {}, 0
    for part in ENTRY.finditer(match[9]):
        need(part.start() == offset, 'Unparsed phase payload')
        name, milliseconds, percentage = part.groups()
        need(name in PHASES and name not in entries, 'Unknown or duplicate phase')
        ms, pct = int(milliseconds), float(percentage)
        need(math.isfinite(pct) and 0 <= pct <= 100, 'Invalid phase percentage')
        need(abs(ms - timeline*pct/100) <= 1 + timeline*0.0005,
             'Printed phase duration/percentage disagree beyond rounding')
        entries[name] = ms
        offset = part.end()
    need(offset == len(match[9]) and REQUIRED <= set(entries), 'Missing required phase')
    need([PHASES.index(k) for k in entries] == sorted(PHASES.index(k) for k in entries),
         'Phase order differs from the pinned emitter')
    residual = timeline - sum(entries.values())
    need(abs(residual) <= (len(entries)+1)/2, 'Phase sum exceeds integer rounding bound')
    return {'line': number, 'device': device, 'layers': [lb, le], 'pos': pos, 'rows': n,
            'stream_interval_ms': timeline, 'run_impl_wall_ms': wall,
            'host_staging_counter_ms': staging, 'phases_ms': entries,
            'rounding_residual_ms': residual}


def trace_line(line, number):
    match = re.fullmatch(r'PFTRACE (span|chunk|route|mmq) (.+)', line)
    need(match is not None, 'Malformed or interleaved PFTRACE record')
    fields = re.findall(r'(\w+)=([^\s]+)', match[2])
    need(' '.join(k+'='+v for k, v in fields) == match[2], 'Unparsed trace payload')
    need(len(fields) == len(dict(fields)), 'Duplicate trace field')
    row = {'kind': match[1], 'line': number}
    for key, value in fields:
        row[key] = int(value) if re.fullmatch(r'-?\d+', value) else value
    for key in ('request', 'device', 'lb', 'le', 'pos', 'rows'):
        need(type(row.get(key)) is int, 'Missing or nonintegral trace '+key)
    device = row['device']
    need(row['request'] > 0 and 0 <= device < 4 and
         (row['lb'], row['le']) == (10*device, 10*device+10) and
         row['pos'] >= 0 and row['rows'] > 0, 'Unexpected trace owner/extent')
    if row['kind'] in ('span', 'chunk'):
        for key in ('start_us', 'end_us'):
            need(type(row.get(key)) is int and row[key] > 0, 'Invalid trace timestamp')
        need(row['start_us'] <= row['end_us'], 'Reversed trace interval')
    if row['kind'] == 'chunk':
        need(type(row.get('work_end_us')) is int and
             row['start_us'] <= row['work_end_us'] <= row['end_us'], 'Incomplete owner chunk')
    return row


def request_report(records, phases, native, timing, host_timers):
    need(native['case'] == 'cold/'+str(native['prompt']) and native['reused'] == 0 and
         native['read_n'] == native['prompt'] and native['finish'] != 'cancel',
         'Only complete cold requests are admitted')
    roots = [r for r in records if r['kind'] == 'span' and r.get('name') == 'request']
    need(len(roots) == 1, 'Expected one root request interval')
    root = roots[0]
    need(all(p['line'] < root['line'] for p in phases), 'Phase print follows root completion')
    need(len(host_timers) == len(phases) and all(h['line'] < root['line'] for h in host_timers),
         'Missing/extra or late host timer companion within request')
    need(root['pos'] == 0 and root['rows'] == native['prompt']-1 and root['device'] == 0,
         'Native/PFTRACE extent mismatch')
    need({r['request'] for r in records} == {root['request']}, 'Cross-request trace leakage')
    for r in records:
        if r['kind'] in ('span', 'chunk'):
            need(root['start_us'] <= r['start_us'] <= r['end_us'] <= root['end_us'],
                 'Owner span outside root wall')
        if r is not root:
            need(r['line'] < root['line'], 'Root completion precedes owner trace')
    wall_us = root['end_us'] - root['start_us']
    need(wall_us > 0, 'Empty root wall')
    owners, chunk_keys = [], set()
    for device in range(4):
        chunks = [r for r in records if r['kind'] == 'chunk' and r['device'] == device]
        need(chunks and chunks[0]['pos'] == 0, 'Missing owner chunks')
        cursor, previous_end = 0, root['start_us']
        for c in chunks:
            need(c['pos'] == cursor and c['rows'] <= 4096 and c['start_us'] >= previous_end,
                 'Owner chunks reordered, overlapping or incomplete')
            chunk_keys.add((device, c['pos'], c['rows']))
            cursor += c['rows']
            previous_end = c['end_us']
        need(cursor == root['rows'], 'Owner did not cover the complete prompt')
        if device == 0:
            layout = [(c['pos'], c['rows']) for c in chunks]
        else:
            need([(c['pos'], c['rows']) for c in chunks] == layout, 'Owner chunk layouts differ')
        spans = Counter()
        for r in records:
            if r is not root and r['kind'] == 'span' and r['device'] == device:
                spans[r['name']] += r['end_us'] - r['start_us']
        service = sum(c['work_end_us']-c['start_us'] for c in chunks)
        chunk_wall = sum(c['end_us']-c['start_us'] for c in chunks)
        fill = chunks[0]['start_us']-root['start_us']
        gaps = sum(b['start_us']-a['end_us'] for a, b in zip(chunks, chunks[1:]))
        after = root['end_us']-chunks[-1]['end_us']
        need(fill+chunk_wall+gaps+after == wall_us, 'Owner wall decomposition does not close')
        pp = [p for p in phases if p['device'] == device]
        wanted = [(0, root['rows'])] if device == 0 else layout
        need([(p['pos'], p['rows']) for p in pp] == (wanted if timing else []),
             'Phase coverage differs from actual owner execution')
        for i,p in enumerate(pp):
            preceding_chunk = chunks[-1] if device == 0 else chunks[i]
            need(preceding_chunk['line'] < p['line'], 'Phase print precedes its completed run_impl chunks')
            if device != 0 and i+1 < len(chunks):
                need(p['line'] < chunks[i+1]['line'], 'Phase print crossed a later owner run_impl')
        intervals, phase_ms = 0, Counter()
        for p in pp:
            intervals += p['stream_interval_ms']
            phase_ms.update(p['phases_ms'])
        owners.append({'device': device, 'layers': [device*10, device*10+10],
            'chunks': len(chunks), 'fill_ms': fill/1000, 'service_host_ms': service/1000,
            'chunk_wall_ms': chunk_wall/1000, 'between_chunks_ms': gaps/1000,
            'after_last_chunk_ms': after/1000,
            'host_spans_ms': {k:v/1000 for k,v in sorted(spans.items())},
            'phase_records': len(pp), 'stream_interval_ms': intervals if timing else None,
            'printed_phase_ms': dict(phase_ms) if timing else None,
            'phase_rounding_bound_ms': sum((len(p['phases_ms'])+1)/2 for p in pp) if timing else None,
            'phase_rounding_residual_ms': intervals-sum(phase_ms.values()) if timing else None,
            'owner0_embed_can_include_interchunk_backpressure': device == 0,
            'host_staging_counter_is_not_summed': True})
    routes = [r for r in records if r['kind'] == 'route']
    actual, layer_types = set(), {}
    for r in routes:
        layer = r.get('layer')
        need(type(layer) is int and r['lb'] <= layer < r['le'], 'Invalid routed layer')
        key = (r['device'], r['pos'], r['rows'], layer)
        need(key not in actual and r.get('mmq') == 1 and r.get('routes') == r['rows']*8,
             'Duplicate or invalid routed coverage')
        actual.add(key)
        pair = (r.get('gu_type'), r.get('down_type'))
        need(layer not in layer_types or layer_types[layer] == pair, 'Layer quantization changed')
        layer_types[layer] = pair
    expected = {(d,p,n,l) for d,p,n in chunk_keys for l in range(d*10,d*10+10)}
    need(actual == expected, 'Missing/extra routed layer/chunk coverage')
    need(Counter(layer_types.values()) == Counter({(12,13):24,(23,13):8,(13,14):8}),
         'Actual quantization inventory differs from Qwen4')
    return {'case': native['case'], 'input_sha256': native['input_sha256'],
            'request': root['request'], 'input_tokens': native['prompt'],
            'traced_rows': root['rows'], 'native_pp_ms_diagnostic': native['pp_ms'],
            'shared_host_wall_ms': wall_us/1000, 'owners': owners,
            'phase_records': phases, 'unattributed_host_timer_records': host_timers,
            'routed_layer_chunks': len(routes),
            'mmq_dispatch_records': [r for r in records if r['kind'] == 'mmq'],
            'qsa_dispatch_records': [r for r in records if r.get('name') == 'qsa_pattn_dispatch']}


def analyze(text, native_rows, timing=True):
    records, phases, reports, host_timers = [], [], [], []
    for number, line in enumerate(text.splitlines(), 1):
        if 'PFTRACE ' in line:
            need(line.startswith('PFTRACE '), 'Interleaved trace prefix')
            records.append(trace_line(line, number))
        elif line.startswith('strata prefill timing: host:'):
            match = HOST.fullmatch(line)
            need(match is not None, 'Malformed unowned host timer companion')
            # These counters have no owner ID; validate framing but do not
            # attribute them or sum runtime-stat counters into elapsed time.
            host_timers.append({'line': number, 'printed_ms': list(map(int,match.groups()))})
            need(len(host_timers) <= len(phases), 'Host companion has no preceding phase record')
        elif 'strata prefill timing:' in line:
            need(line.startswith('strata prefill timing: '), 'Interleaved phase prefix')
            phases.append(phase_line(line, number))
        elif line.startswith(SUMMARY):
            need(len(reports) < len(native_rows), 'Extra native request summary')
            native = native_rows[len(reports)]
            need(line == native['stderr_summary'].rstrip('\n'), 'Native summary/order mismatch')
            reports.append(request_report(records, phases, native, timing, host_timers))
            records, phases, host_timers = [], [], []
    need(reports and len(reports) == len(native_rows) and not records and not phases and not host_timers,
         'Incomplete diagnostic request framing')
    host_timer_lines = sum(len(r['unattributed_host_timer_records']) for r in reports)
    need(timing or host_timer_lines == 0, 'Unexpected timer on the control arm')
    return {'status': 'PHASE_COVERAGE_PASS' if timing else 'CONTROL_TRACE_PASS',
            'scope': 'diagnostic host timeline and per-owner stream intervals; not clean PP or GPU busy',
            'actual_gdn_or_blas_launch_names_observed': False,
            'cross_owner_event_sum_used_as_wall': False,
            'unattributed_host_timer_lines': host_timer_lines, 'requests': reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log', required=True, type=Path)
    p.add_argument('--requests', required=True, type=Path)
    p.add_argument('--control', action='store_true')
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    raw = a.log.read_bytes()
    rows = json.loads(a.requests.read_text())
    result = analyze(raw.decode(), rows, not a.control)
    result['log_sha256'] = hashlib.sha256(raw).hexdigest()
    result['requests_sha256'] = hashlib.sha256(a.requests.read_bytes()).hexdigest()
    with a.out.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    main()
