#!/usr/bin/env python3
"""Strict reader for adaptive MICRO4 phase envelopes, never occupancy.

Every timed window has all 40 layers and all four owners. Native width counters
and real request intervals bind the samples to actual adaptive execution. Clock
offset uncertainty is retained; overlapping parent/subphase spans are not added.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import statistics

from phase_clock import Clock, require

FIELDS = {
    'meta': {'version','nominal_khz','resolution_ns','capacity','limit','windows','count','dropped','shared_fork'},
    'width': {'T','seen','sampled'},
    'cal': {'side','ordinal','before','tick','after'},
    'sample': {'tick','window','pos','T','phase','layer'},
    'route': {'window','pos','T','layer','c0','c1','c2','c3','d0','d1','d2','d3'},
    'ids': {'window','pos','T','layer'} | {'i'+str(i) for i in range(24)},
    'rx': {'window','pos','T','visit','row','n','ctas','entered','first','last','longest'},
    'gather': {'T','pos','published','synced','drained','merged'},
    'complete': {'count','dropped'},
}
SPANS = {
    'hc_attn': (11,12), 'hc_ffn': (19,20), 'mixer_including_state': (13,18),
    'router_and_resident_plan': (20,21), 'shared_dispatch_on_main': (22,23),
    'routed_input_quantize': (23,24), 'routed_gu': (24,25),
    'routed_hidden_quantize': (25,26), 'routed_down': (26,27),
    'shared_join': (27,28), 'combine': (28,29), 'layer_total': (10,30),
}
PARTITION = tuple(k for k in SPANS if k != 'layer_total')
# V6 refines only the existing QSA mixer envelope. These spans form its own
# partition, never additional work beside mixer_including_state/layer_total.
QSA_SPANS = {
    'qsa_input_quantize_subset': (13,60),
    'qsa_key_value_projection_norm_subset': (60,61),
    'qsa_state_append_subset': (61,62),
    'qsa_query_projection_subset': (62,63),
    'qsa_query_norm_rope_subset': (63,64),
    'qsa_index_query_projection_subset': (64,65),
    'qsa_index_query_norm_rope_subset': (65,66),
    'qsa_scores_topk_subset': (66,67),
    'qsa_kv_resolve_subset': (67,16),
    'qsa_attention_subset': (16,17),
    'qsa_output_gate_subset': (17,68),
    'qsa_output_quantize_subset': (68,69),
    'qsa_output_projection_subset': (69,18),
}


# Same V8 IDs, moved to the real paired launches. Tile32 has already
# quantized the input, and the gate writes the final Q8 image itself.
FRONT_SPANS = {
    'qsa_input_ready_subset': (13,60),
    'qsa_front_qkv_subset': (60,63),
    'qsa_front_index_pair_subset': (63,65),
    'qsa_key_norm_rope_subset': (65,61),
    'qsa_state_append_subset': (61,62),
    'qsa_query_norm_rope_subset': (62,64),
    'qsa_index_query_norm_rope_subset': (64,66),
    'qsa_scores_topk_subset': (66,67),
    'qsa_kv_resolve_subset': (67,16),
    'qsa_attention_subset': (16,17),
    'qsa_gate_q8_subset': (17,69),
    'qsa_output_projection_subset': (69,18),
}


# Even R20 groups normalize Q, K and index-Q together immediately after 65.
# 61 still follows the optional KV rotation, 64 the optional Q rotation;
# 64->66 is now a handoff between markers, not another normalization.
ROPE2_RENAME = {
    'qsa_key_norm_rope_subset': 'qsa_fused_q_k_indexq_rope2_and_kv_rotation_subset',
    'qsa_query_norm_rope_subset': 'qsa_query_rotation_tail_subset',
    'qsa_index_query_norm_rope_subset': 'qsa_index_query_ready_tail_subset',
}
ROPE2_FRONT_SPANS = {ROPE2_RENAME.get(k, k): v for k, v in FRONT_SPANS.items()}


def require_r20(log, paired_captures):
    """Bind every RoPE2 capture to the corresponding paired QSA graph."""
    lines = log.splitlines()
    expected = [f'SWIFT_DRAFT_TILES gpu={gpu} B=8 layers=5 qkv=8 gu=4' for gpu in (0, 3)]
    # This proves selection of the MID-capable wide kernel, not entry into
    # its device-side 16385..65536-cell branch on short prompts.
    expected += [f'SWIFT_TOPK_MID selected dev={gpu} nq=2 wide=1' for gpu in range(4)]
    require({c['gpu'] for c in paired_captures} == set(range(4)), 'missing RoPE2 owner')
    for c in paired_captures:
        gpu, t = c['gpu'], c['T']
        expected.extend([f'SWIFT_ROPE2 capture dev={gpu} T={t} groups={t//2}'] * c['count'])
    actual = sorted(line for line in lines if line.startswith(('SWIFT_DRAFT_TILES', 'SWIFT_ROPE2', 'SWIFT_TOPK_MID')))
    require(actual == sorted(expected), 'Swift20 draft, RoPE2 or top-k dispatch mismatch')
    return actual


def require_r10(log, results, *, shortlist=False):
    """Check every arm against actual decode counters, not requested flags."""
    from compare_resident_checkpoints import owner_admission
    windows = owner_admission(log, len(results), shortlist=shortlist)
    require(windows == [r['diagnostics']['dflash']['windows'] for r in results],
            'checkpoint post-graph windows disagree with decode')
    active = {t for t in (2,4,6,8) if any(r['diagnostics']['widths']['noninitial_counts'][t-1]
                                           for r in results)}
    require(active, 'no even R10 parent widths')
    parity = re.findall(r'strata hc: device(\d+) HC5 tile32 T2 parity=(\w+)',log)
    require(sorted(parity)==[(str(g),'PASS') for g in range(4)] and 'tile32 launch:' not in log,
            'missing or failed HC5 Tile32 parity')
    tiles,front = defaultdict(int),defaultdict(int)
    for line in log.splitlines():
        if line.startswith('strata hc: device') and 'HC5 tile32 record' in line:
            match = re.fullmatch(r'strata hc: device([0-3]) HC5 tile32 record T([1-8]) groups=(\d+) '
                                 r'attn=(\d+) ffn=(\d+) n2_groups=(\d+) layers=10',line)
            require(match is not None, 'invalid HC5 Tile32 capture')
            gpu,t,g,a,f,n = map(int,match.groups())
            if t%2 == 0:
                require(g == n == t//2 and a == f == 10*g, 'incomplete HC5 Tile32 reads')
                tiles[gpu,t]+=1
        elif line.startswith('QSA_FRONT capture'):
            match = re.fullmatch(r'QSA_FRONT capture dev=([0-3]) T=([2468]) groups=([1-4]) qkv=1 index=1 gate=1',line)
            require(match is not None, 'invalid QSA front capture')
            gpu,t,g = map(int,match.groups())
            require(g == t//2, 'QSA front group count')
            front[gpu,t]+=1
    require(tiles == front and all((gpu,t) in tiles for gpu in range(4) for t in active),
            'missing paired HC5 Tile32 or QSA front activation')
    return dict(checkpoint_owner_windows=windows, tile32_parity_devices=list(range(4)),
                paired_captures=[dict(gpu=gpu,T=t,count=count) for (gpu,t),count in sorted(tiles.items())])


def require_qsa_rows(text):
    """R9 admission for EACH arm, independent of phase marker sampling.

    The native launcher reports once per device after a successful launch
    check. This is not a count of replays or evidence for every QSA layer.
    """
    prefix = 'strata qsa: STRATA_GFX906_QSA_ROW='
    devices = {}
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        match = re.fullmatch(r'1 active on device([0-3]) G8 INT8 nq=2 cap=(\d+) chunks=(\d+)',
                             line[len(prefix):])
        require(match is not None, 'invalid R9 QSA row activation')
        gpu,cap,chunks = map(int,match.groups())
        require(gpu not in devices and 0 < cap <= 2112 and chunks == (cap+63)//64,
                'duplicate device or invalid R9 QSA row geometry')
        devices[gpu] = dict(gpu=gpu,cap=cap,chunks=chunks)
    require(set(devices) == set(range(4)), 'R9 QSA row activation required on all four devices')
    return [devices[gpu] for gpu in range(4)]


def parse(text):
    data = defaultdict(lambda: {k: [] for k in FIELDS})
    for line in text.splitlines():
        if not line.startswith('Q4PHASE '):
            continue
        _, kind, *items = line.split()
        require(kind in FIELDS, 'phase observer error or unknown record')
        values = {}
        for item in items:
            require(item.count('=') == 1, 'malformed phase field')
            key, value = item.split('=')
            require(key not in values, 'duplicate phase field')
            values[key] = int(value)
        require('gpu' in values, 'missing phase owner')
        gpu = values.pop('gpu')
        optional = {'warm_only'} if kind == 'meta' else {'eligible'} if kind == 'width' else (
            {'row','n'} if kind in ('sample','ids','route') else set())
        require(gpu in range(4) and set(values) in (FIELDS[kind], FIELDS[kind] | optional),
                'phase owner/field schema')
        data[gpu][kind].append(values)
    require(set(data) == set(range(4)), 'all four phase owners required')
    return data


def layer_phases(layer, qsa_detail):
    inner = ((60,61,62,63,64,65,66,67,16,17,68,69) if qsa_detail else (16,17)) if layer % 4 == 3 else (14,15)
    return (10,11,12,13,*inner,18,19,20,21,22,23,24,25,26,27,28,29,30)


def expected_sequence(gpu, qsa_detail=False):
    seq = [(-1,p) for p in (0,1,2)]
    for layer in range(gpu*10, gpu*10+10):
        seq.extend((layer,p) for p in layer_phases(layer, qsa_detail))
    if gpu == 3:
        seq.extend((40,p) for p in (40,41,42,43,44))
        seq.append((-1,5))
    else:
        seq.extend((-1,p) for p in (3,4,5))
    return seq


V7_WIDTHS = (2,3,4,6,8)


def groups(t):
    return [(0,t)] if t < 4 else [(row,2) for row in range(0,t,2)]


def sequence(gpu, t, detail):
    base = expected_sequence(gpu, detail)
    if t < 4:
        return [(0,t,l,p) for l,p in base]
    result = [(0,t,-1,0)]
    for row,n in groups(t):
        result.append((row,n,row,6))
        result.extend((row,n,l,p) for l,p in base if p in (1,2) or 0 <= l < 40)
        result.extend((row,n,-1,p) for p in (3,4))
    result.extend((0,t,l,p) for l,p in base if l == 40 or p == 5)
    return result


TAP_INPUTS = (20, 24, 28, 32, 36)


@lru_cache(maxsize=1)
def cycle_cuts():
    # One physical partition, from the exact source tree beside the reader.
    header = Path(__file__).resolve().parents[2] / 'include/strata/core/swift_cycle.hpp'
    match = re.search(r'constexpr int cuts\[\]\s*=\s*\{([0-9,\s]+)\}', header.read_text())
    require(match, 'missing Swift cycle cuts')
    cuts = tuple(map(int, match[1].split(',')))
    require(len(cuts)==17 and cuts[0]==0 and cuts[-1]==40 and all(a<b for a,b in zip(cuts,cuts[1:])),
            'invalid Swift cycle partition')
    for gpu in range(4):
        physical = [l for v in range(gpu,16,4) for l in range(cuts[v],cuts[v+1])]
        require(len(physical)==10 and sum(l%4==3 for l in physical)==2+gpu%2 and
                all((l>=32)==(i>=8) for i,l in enumerate(physical)), 'bad cyclic storage budget')
    return cuts


def visit_layers(visit):
    cuts = cycle_cuts()
    return range(cuts[visit], cuts[visit+1])


def owner_layers(gpu, cyclic):
    if not cyclic:
        return range(10*gpu,10*gpu+10)
    return tuple(l for v in range(gpu,16,4) for l in visit_layers(v))


def cycle_sequence(gpu, t, rx):
    seq = [(0,t,-1,0)]
    for visit in range(gpu,16,4):
        for row,n in groups(t):
            seq.append((row,n,visit,8 if rx and visit else 7))
            if visit and not rx:
                seq.append((row,n,visit,1))
            seq.append((row,n,visit,2))
            for layer in visit_layers(visit):
                for phase in layer_phases(layer, True):
                    seq.append((row,n,layer,phase))
                    if phase==12 and layer in TAP_INPUTS:
                        tap = TAP_INPUTS.index(layer)
                        if not row and t in (4,6,8):
                            seq.append((row,n,layer,95+tap))
                        seq.append((row,n,layer,90+tap))
            seq.append((row,n,visit,3))  # includes the final early-verdict tail
            if visit != 15:
                seq.append((row,n,visit,4))
    if gpu==3:
        seq.extend((0,t,40,k) for k in (40,41,42,43,44))
    seq.append((0,t,-1,5))
    return seq


def r8_sequence(gpu,t,front=False,cycle_rx=None):
    result = []
    base = sequence(gpu,t,True) if cycle_rx is None else cycle_sequence(gpu,t,cycle_rx)
    for row,n,l,p in base:
        if front and t%2 == 0 and p in (61,62,63,64,65):
            p = {61:63,62:65,63:61,64:62,65:64}[p]
        if p == 25:
            p = 80 if l < 32 else 81  # actual fused GU + hidden quantization launcher
        result.append((row,n,l,p))
        if p == 42 and t%2 == 0:
            result.extend((0,t,40,k) for k in (70,71))
    if gpu < 3 and t%2 == 0:
        result.extend((0,t,40,k) for k in (72,73,74,75))
    return result


def compact_head(windows,clocks,window,host,request):
    # Helper graphs execute only after their own PP streams drain. GPU3's
    # StageDone is NOT the end of the compact head: host syncs and merges.
    published,synced,drained,merged = (host[k] for k in ('published','synced','drained','merged'))
    require(request['raw_before_ns'] <= published <= synced <= drained <= merged <= request['raw_after_ns'],
            'compact gather order/request')
    h = {s['phase']:s['tick'] for s in windows[3][window] if s['layer']==40 or s['phase']==5}
    owner = clocks[3]
    require(owner.bounds(h[42])[0] <= published and owner.bounds(h[5])[0] <= synced,
            'compact owner sync order')
    done = [owner.bounds(h[43])]
    peers = []
    for gpu in range(3):
        c = clocks[gpu]
        peer = {s['phase']:s['tick'] for s in windows[gpu][window] if s['layer']==40}
        begin,end = c.bounds(peer[72]),c.bounds(peer[75])
        require(published <= begin[1] and end[0] <= drained, 'compact helper outside publish/drain')
        done.append(end)
        peers.append(dict(gpu=gpu,shard=gpu+1,launch_gap_ms_bounds=gap(begin,[published]*2),
                          input_ms_bounds=c.duration(peer[72],peer[73]),matrix_ms_bounds=c.duration(peer[73],peer[74]),
                          pick_ms_bounds=c.duration(peer[74],peer[75]),end_ns_bounds=list(map(float,end))))
    latest = [max(x[i] for x in done) for i in (0,1)]
    return dict(host_ns=host,helpers=peers,latest_pick_ns_bounds=list(map(float,latest)),
                local_pick_to_merge_ms_bounds=gap([merged]*2,done[0]),
                latest_pick_to_merge_ms_bounds=gap([merged]*2,latest),
                critical_ms_bounds=gap([merged]*2,owner.bounds(h[42])),
                host_helper_drain_ms=(drained-synced)/1e6,host_merge_ms=(merged-drained)/1e6)


def gap(end, start):
    return [float((end[i]-start[1-i])/1000000) for i in (0,1)]


def pipeline(stages):
    # Compare brackets, not raw ticks across cards. Publish can signal before
    # its trailing marker, so the signed trailing-marker gap can be negative.
    links = []
    for prev,cur in zip(stages,stages[1:]):
        for a,b in zip(prev['groups'],cur['groups']):
            ready = [max(x,y) for x,y in zip(a['publish_end'],b['entry'])]
            require(b['wait_end'][1] >= a['publish_begin'][0], 'consumer before publication')
            links.append(dict(gpu=cur['gpu'],row=b['row'],
                publish_to_wait_end_ms_bounds=gap(b['wait_end'],a['publish_end']),
                critical_gap_ms_bounds=gap(b['wait_end'],ready)))
    overlaps = []
    for i,stage in enumerate(stages):
        for other in stages[i+1:]:
            for a in stage['groups']:
                for b in other['groups']:
                    end = [min(x,y) for x,y in zip(a['compute_end'],b['compute_end'])]
                    start = [max(x,y) for x,y in zip(a['compute_begin'],b['compute_begin'])]
                    span = [max(0.,x) for x in gap(end,start)]
                    if span[1]:
                        overlaps.append(dict(gpus=[i,other['gpu']],rows=[a['row'],b['row']],ms_bounds=span))
    for stage in stages:
        for group in stage['groups']:
            for key in ('entry','wait_end','compute_begin','compute_end','publish_begin','publish_end'):
                if key in group:
                    group[key+'_ns_bounds'] = list(map(float,group.pop(key)))
    return dict(links=links,pairwise_layer_envelope_intersections=overlaps)


def mean_bounds(rows):
    require(bool(rows), 'empty interval population')
    return [statistics.fmean(x[i] for x in rows) for i in (0,1)]


def add_bounds(rows):
    rows = list(rows)
    return [sum(x[i] for x in rows) for i in (0,1)]


def comparable_front(bounds, rope2):
    """Compare only the combined moved work, not the skipped single norms."""
    labels = ROPE2_RENAME.values() if rope2 else ROPE2_RENAME.keys()
    require(all(k in bounds for k in labels), 'incomplete paired normalization spans')
    result = dict(bounds)
    result['qsa_norm_rope_and_rotations_subset'] = add_bounds(result.pop(k) for k in labels)
    return result


def cycle_group(clock, phases, visit, row, n, t, rx, prev_tick):
    layers = visit_layers(visit)
    entry = phases[visit,8 if rx else 7]
    payload = phases[visit,2]
    done = phases[visit,3] if visit==15 else phases[visit,4]
    timing = dict(
        previous_local_end_to_entry=clock.duration(prev_tick, entry),
        group_elapsed=clock.duration(entry, done),
        receive_envelope=clock.duration(entry, payload),
        before_layers=clock.duration(payload, phases[layers.start,10]),
        layers_elapsed=clock.duration(phases[layers.start,10], phases[layers.stop-1,30]),
        post_layer_tail=clock.duration(phases[layers.stop-1,30], phases[visit,3]),
    )
    if visit!=15:
        timing['publish'] = clock.duration(phases[visit,3], done)
    if rx:
        require(rx['ctas']==10*n and entry<=rx['entered']<=rx['first']<=rx['last']<=payload and
                rx['first']-rx['entered']<=rx['longest']<=rx['last']-rx['entered'], 'invalid RX CTA timing')
        # Earliest post-acquire fence splits a local envelope; the last CTAs
        # can still be waiting as the first begin copying. No grid-wide barrier.
        timing.update(entry_to_first_cta=clock.duration(entry,rx['entered']),
                      wait_to_first_acquire=clock.duration(rx['entered'],rx['first']),
                      payload_tail=clock.duration(rx['first'],payload),
                      acquire_spread_subset=clock.duration(rx['first'],rx['last']),
                      longest_cta_wait_subset=clock.duration(rx['entered'],rx['entered']+rx['longest']))
    elif visit:
        timing.update(wait=clock.duration(entry,phases[visit,1]),payload=clock.duration(phases[visit,1],payload))
    return dict(visit=visit, gpu=visit%4, row=row, n=n, T=t, layers=list(layers),
                timing_ms_bounds=timing, phase_ms_bounds=defaultdict(lambda:[0.,0.])), done


def local_head(windows, clocks, window, host, req):
    published,synced,drained,merged = (host[k] for k in ('published','synced','drained','merged'))
    require(req['raw_before_ns']<=published<=synced<=drained<=merged<=req['raw_after_ns'], 'host gather order')
    helpers=[]
    for gpu in range(3):
        p={s['phase']:s['tick'] for s in windows[gpu][window] if s['layer']==40}
        clock=clocks[gpu]
        require(published<=clock.bounds(p[72])[1] and clock.bounds(p[75])[0]<=drained, 'helper outside host gather')
        helpers.append(dict(gpu=gpu, input_ms_bounds=clock.duration(p[72],p[73]),
                            matrix_ms_bounds=clock.duration(p[73],p[74]), pick_ms_bounds=clock.duration(p[74],p[75])))
    return dict(helpers=helpers, host_publish_to_merge_ms=(merged-published)/1e6,
                host_drain_ms=(drained-synced)/1e6,host_merge_ms=(merged-drained)/1e6)


def analyze(data, requests, minimum_per_width=16, warm=False, qsa_front=False, qsa_rope2=False, cycle_rx=None):
    cyclic = cycle_rx is not None
    require(not cyclic or (type(cycle_rx) is bool and warm and qsa_rope2), 'cycle requires warm V8 RoPE2')
    require(not qsa_rope2 or qsa_front, 'RoPE2 requires paired QSA fronts')
    require(type(minimum_per_width) is int and minimum_per_width > 0, 'positive sample coverage required')
    require(len(requests) >= 2 if warm else len(requests) == 2, 'actual adaptive request sequence required')
    if warm:
        require([x['corpus_index'] for x in requests] == list(range(len(requests))), 'complete ordered warm sequence')
        require(all(type(x.get('reused')) is int and 0 <= x['reused'] < x['input_tokens'] and
                    (x['reused'] == 0) == (i == 0) for i,x in enumerate(requests)), 'cold seed then actual warm reuse required')
    else:
        require([x['corpus_index'] for x in requests] == [2,18], 'frozen actual requests')
    require(all(x['first_width'] == 1 and x['raw_before_ns'] < x['raw_after_ns'] and
                x['input_tokens'] > 0 and (x['generated'] > 0 if warm else x['generated'] == 512) and
                len(x['noninitial_counts']) == 8 and
                all(type(n) is int and n >= 0 for n in x['noninitial_counts']) for x in requests),
            'actual request geometry/native counters')
    require(all(sum(r['noninitial_counts']) <= r['generated']-1 <=
                sum((i+1)*n for i,n in enumerate(r['noninitial_counts'])) for r in requests),
            'native window census cannot cover generated work')
    require(all(a['raw_after_ns'] < b['raw_before_ns'] for a,b in zip(requests,requests[1:])), 'request intervals overlap')
    expected_counts = [sum(x['noninitial_counts'][t] for x in requests) for t in range(8)]
    expected_counts[0] += len(requests)
    clocks, cards, windows, routes, receivers = {}, {}, {}, {}, {}
    for gpu in range(4):
        d = data[gpu]
        physical = owner_layers(gpu, cyclic)
        require(len(d['meta']) == len(d['complete']) == 1, 'unique metadata and completion required')
        m, footer = d['meta'][0], d['complete'][0]
        v8 = m['version'] == 8
        require(not qsa_front or v8, 'paired QSA front requires V8')
        v7 = m['version'] >= 7
        require((v8 and gpu == 3) or not d['gather'], 'foreign compact gather')
        selected = V7_WIDTHS if v7 else (2,3)
        require(m['version'] in (4,5,6,7,8) and (m['capacity'],m['limit']) == ((65536,20) if v7 else (32768,48)) and
                m['shared_fork'] in (0,1),
                'observer version/capacity/limit')
        require((m['version'] == 4 and 'warm_only' not in m) or
                (m['version'] >= 5 and m.get('warm_only') in (0,1)), 'observer request scope metadata')
        warm_only = bool(m.get('warm_only',0))
        require(not cyclic or warm_only, 'cycle requires warm-only selection')
        require(not warm_only or warm, 'warm-only observer requires warm corpus')
        require(m['dropped'] == footer['dropped'] == 0 and
                m['count'] == footer['count'] == len(d['sample']) <= m['capacity'],
                'dropped or incomplete observer records')
        require(len(d['width']) == 8 and {r['T'] for r in d['width']} == set(range(1,9)),
                'complete unique width inventory')
        width = {r['T']:r for r in d['width']}
        require([width[t]['seen'] for t in range(1,9)] == expected_counts and
                m['windows'] == sum(expected_counts), 'native counters/actual executions differ')
        eligible_requests = [r for r in requests if r.get('reused',0)>0] if warm_only else requests
        eligible_counts = [sum(r['noninitial_counts'][t] for r in eligible_requests) for t in range(8)]
        eligible_counts[0] += len(eligible_requests)
        for t in range(1,9):
            require(('eligible' not in width[t]) if m['version'] == 4 else
                    width[t].get('eligible') == eligible_counts[t-1], 'eligible request width census differs')
            require(width[t]['sampled'] == (min(m['limit'],eligible_counts[t-1]) if t in selected else 0),
                    'sampling census differs')
        clock = Clock(d['cal'],m['nominal_khz'],m['resolution_ns']);clocks[gpu] = clock
        grouped = defaultdict(list)
        for kind in ('sample','route','ids'):
            for r in d[kind]:
                require(('row' in r) == ('n' in r) == v7 and r['T'] in selected and
                        (not v7 or (r['row'],r['n']) in groups(r['T']) or
                         (kind == 'sample' and (r['row'],r['n']) == (0,r['T']))), 'local group geometry')
        for sample in d['sample']:
            require(1 <= sample['window'] <= m['windows'] and sample['T'] in selected and
                    sample['pos'] >= 0, 'sample window/width/position')
            clock.bounds(sample['tick'])
            grouped[sample['window']].append(sample)
        require(list(grouped) == sorted(grouped), 'nonmonotonic sampled window order')
        require({t:sum(ss[0]['T']==t for ss in grouped.values()) for t in selected} ==
                {t:width[t]['sampled'] for t in selected}, 'sampled window count')
        for window, ss in grouped.items():
            main=[s for s in ss if s['phase'] not in (50,51)]
            side=[s for s in ss if s['phase'] in (50,51)]
            t = ss[0]['T']
            def identity_key(s):
                return (s.get('row',0),s.get('n',t),s['layer'],s['phase'])
            require(list(map(identity_key,main)) == (r8_sequence(gpu,t,qsa_front,cycle_rx) if v8 else sequence(gpu,t,m['version'] >= 6)) and
                    len(side)==20*len(groups(t)) and set(map(identity_key,side))==
                    {(row,n,layer,phase) for row,n in groups(t)
                     for layer in physical for phase in (50,51)},
                    'complete ordered main and unique shared-stream phase coverage required')
            require(len({(s['pos'],s['T']) for s in ss}) == 1 and
                    all(a['tick'] < b['tick'] for a,b in zip(main,main[1:])), 'phase identity/main order')
            phases = {identity_key(s):s['tick'] for s in ss}
            for row,n in groups(t):
                for layer in physical:
                    ticks = [phases[row,n,layer,p] for p in ((20,50,51,28) if m['shared_fork'] else (22,50,51,23))]
                    require(all(a < b for a,b in zip(ticks,ticks[1:])), 'shared-stream fork/join dependency order')
        rx_rows = d.get('rx', [])
        expected_rx = [(s['window'],s['pos'],s['T'],s['layer'],s['row'],s['n'])
                       for ss in grouped.values() for s in ss if s['phase']==8]
        require([(x['window'],x['pos'],x['T'],x['visit'],x['row'],x['n']) for x in rx_rows] == expected_rx,
                'missing, reordered or duplicate cycle RX groups')
        receivers[gpu] = {(x['window'],x['visit'],x['row']):x for x in rx_rows}
        windows[gpu] = grouped
        route_ids={}
        for r in d['ids']:
            key=r['window'],r.get('row',0),r['layer']
            n=r.get('n',r['T'])
            require(key not in route_ids and r['window'] in grouped and
                    r['layer'] in physical, 'duplicate/foreign route-ID snapshot')
            first=grouped[r['window']][0]
            ids=[r['i'+str(i)] for i in range(24)]
            require((r['pos'],r['T'])==(first['pos'],first['T']) and
                    all(0<=i<256 for i in ids[:n*8]) and
                    all(i==-1 for i in ids[n*8:]) and
                    all(len(set(ids[t*8:t*8+8]))==8 for t in range(n)),
                    'invalid actual route-ID snapshot')
            route_ids[key]=ids[:n*8]
        route_map={}
        for r in d['route']:
            key=r['window'],r.get('row',0),r['layer']
            n=r.get('n',r['T'])
            require(key not in route_map and r['window'] in grouped and
                    r['layer'] in physical, 'duplicate/foreign route record')
            first=grouped[r['window']][0]
            counts=[r['c'+str(i)] for i in range(4)]
            distinct=[r['d'+str(i)] for i in range(4)]
            require(key in route_ids, 'route census without source IDs')
            ids=route_ids[key]
            require(counts==[sum(e%4==i for e in ids) for i in range(4)] and
                    distinct==[len({e for e in ids if e%4==i}) for i in range(4)],
                    'host census differs from captured native route IDs')
            require((r['pos'],r['T'])==(first['pos'],first['T']) and
                    sum(counts)==n*8 and all(c>=0 and 0<=d<=min(c,64) and
                    (c==0)==(d==0) for c,d in zip(counts,distinct)), 'invalid actual route census')
            route_map[key]={'counts4':counts,'distinct4':distinct,
                'counts2':[counts[0]+counts[2],counts[1]+counts[3]],
                'distinct2':[distinct[0]+distinct[2],distinct[1]+distinct[3]]}
        require(set(route_map)=={(w,row,l) for w,ss in grouped.items() for row,n in groups(ss[0]['T']) for l in physical},
                'complete forty-layer actual route census required')
        require(set(route_ids)==set(route_map), 'route-ID and census coverage differs')
        routes[gpu]=route_map
        cards[str(gpu)] = {'clock':clock.report,'records':m['count'],'widths':d['width'],'shared_fork':bool(m['shared_fork']),
                          'warm_only':warm_only,'observer_version':m['version'],
                          'stage_entry_to_wait_scope':'see group waits and separate wide setup' if v7 else 'embedding plus broadcast' if gpu==0 else 'consumer wait',
                          'stage_done_excludes_commit':True}
    require(all(set(windows[g]) == set(windows[0]) for g in range(1,4)), 'cross-owner window inventory')
    require(len({cards[str(g)]['shared_fork'] for g in range(4)})==1, 'cross-owner shared scheduling differs')
    require(len({(cards[str(g)]['observer_version'],cards[str(g)]['warm_only']) for g in range(4)})==1,
            'cross-owner request sampling scope differs')
    by_width = defaultdict(list)
    per_layer = defaultdict(lambda:defaultdict(list))
    all_windows = []
    gathers = {}
    if v8:
        compact = [w for w,ss in windows[3].items() if ss[0]['T']%2==0]
        require(len(compact)==len(data[3]['gather']), 'compact gather coverage')
        for w,host in zip(compact,data[3]['gather']):
            first = windows[3][w][0]
            require((host['T'],host['pos'])==(first['T'],first['pos']), 'compact gather identity')
            gathers[w] = host
    previous_pick = None
    remaining = {}
    if v7:
        budget = dict.fromkeys(selected, m['limit'])
        for req in requests:
            if not warm_only or req['reused']:
                for t in selected:
                    take = min(budget[t],req['noninitial_counts'][t-1])
                    remaining[req['corpus_index'],t] = take
                    budget[t] -= take
    for window in windows[0]:
        identity = {(windows[g][window][0]['pos'],windows[g][window][0]['T']) for g in range(4)}
        require(len(identity)==1, 'cross-owner position/width differs')
        pos,T = identity.pop()
        if cyclic:
            # Bind by request ordinal. Check each local calibration against that
            # request independently; never order clocks from different GPUs.
            matched = []
            base = 0
            for r in requests:
                last_window = base+1+sum(r['noninitial_counts'])
                if base+1<window<=last_window and r['input_tokens']<=pos<r['input_tokens']+r['generated']:
                    matched.append(r)
                    for g,clock in clocks.items():
                        ss = windows[g][window]
                        require(clock.bounds(ss[0]['tick'])[0]>=r['raw_before_ns'] and
                                clock.bounds(ss[-1]['tick'])[1]<=r['raw_after_ns'], 'owner outside request')
                base = last_window
        else:
            start = clocks[0].bounds(windows[0][window][0]['tick'])
            end = clocks[3].bounds(windows[3][window][-1]['tick'])
            matched = [r for r in requests if r['raw_before_ns'] <= start[0] and
                       end[1] <= r['raw_after_ns'] and r['input_tokens'] <= pos < r['input_tokens']+r['generated']]
        require(len(matched)==1, 'sample outside one actual noninitial request')
        require(not cards['0']['warm_only'] or matched[0].get('reused',0)>0,
                'cold sample in warm-only observer')
        if v7:
            req = matched[0]
            key = req['corpus_index'],T
            remaining[key] -= 1
            base = 1+sum(1+sum(r['noninitial_counts']) for r in requests if r['corpus_index'] < key[0])
            require(remaining[key] >= 0 and base < window <= base+sum(req['noninitial_counts']),
                    'sample outside request width budget or ordinal range')
        totals = defaultdict(lambda:[0.,0.]); stages = []; route_load=[]; taps=[]
        for gpu in range(4):
            ss = windows[gpu][window];clock=clocks[gpu]
            first,stage_end = ss[0]['tick'],next(s['tick'] for s in ss if s['phase']==5)
            stage = {'gpu':gpu,'stage_ms_bounds':clock.duration(first,stage_end), 'groups':[]}
            if not cyclic:
                stage.update(host_entry_ns_bounds=list(map(float,clock.bounds(first))),
                             host_done_ns_bounds=list(map(float,clock.bounds(stage_end))))
            prev_tick = first
            visits = range(gpu,16,4) if cyclic else [gpu]
            for visit,(offset,n) in ((v,g) for v in visits for g in groups(T)):
                phases = {(s['layer'],25 if s['phase'] in (80,81) else s['phase']):s['tick']
                          for s in ss if s.get('row',0)==offset}
                duration = lambda layer,a,b:clock.duration(phases[layer,a],phases[layer,b])
                if cyclic:
                    layers = visit_layers(visit)
                    rx = receivers[gpu].get((window,visit,offset))
                    group,prev_tick = cycle_group(clock,phases,visit,offset,n,T,rx,prev_tick)
                    local = group['phase_ms_bounds']
                else:
                    layers = owner_layers(gpu,False)
                    entry = phases[offset,6] if T>=4 else first
                    local = defaultdict(lambda:[0.,0.])
                    group = dict(row=offset,n=n,T=T,entry=clock.bounds(entry),wait_end=clock.bounds(phases[-1,1]),
                                 entry_to_wait_ms_bounds=clock.duration(entry,phases[-1,1]),payload_ms_bounds=duration(-1,1,2),
                                 compute_begin=clock.bounds(phases[gpu*10,10]),compute_end=clock.bounds(phases[gpu*10+9,30]),
                                 phase_ms_bounds=local)
                    if gpu < 3:
                        group.update(publish_begin=clock.bounds(phases[-1,3]),publish_end=clock.bounds(phases[-1,4]),
                                     handoff_ms_bounds=duration(-1,3,4))
                    if T<4:
                        stage.update({k:v for k,v in group.items() if k.endswith('_ms_bounds')})
                    elif not offset:
                        stage['setup_ms_bounds']=clock.duration(first,entry)
                stage['groups'].append(group)
                for layer in layers:
                    route_load.append({'layer':layer,'row':offset,'n':n,**routes[gpu][window,offset,layer]})
                    row = {name:duration(layer,a,b) for name,(a,b) in SPANS.items()}
                    if v8:
                        # Both exact sidecars fuse GU and HQ. Marker 26 is
                        # adjacent to marker 80/81, not another quantizer.
                        row['exact_gu_hq'] = row['routed_gu']
                        row['exact_down5' if layer < 32 else 'exact_tail56'] = row['routed_down']
                    a,b=(16,17) if layer%4==3 else (14,15)
                    row['qsa_attention_subset' if layer%4==3 else 'gdn_recurrence_subset']=duration(layer,a,b)
                    if layer%4==3 and cards[str(gpu)]['observer_version'] >= 6:
                        paired = ROPE2_FRONT_SPANS if qsa_rope2 else FRONT_SPANS
                        spans = paired if qsa_front and T%2==0 else QSA_SPANS
                        row.update({name:duration(layer,a,b) for name,(a,b) in spans.items()})
                        qsa_covered=add_bounds(row[k] for k in spans)
                        require(all(abs(qsa_covered[i]-row['mixer_including_state'][i]) < 1e-8 for i in (0,1)),
                                'QSA detail must partition its parent mixer')
                    if cyclic and layer in TAP_INPUTS:
                        tap = TAP_INPUTS.index(layer)
                        early = offset==0 and T in (4,6,8)
                        if early:
                            row['tap_early_publish_subset'] = duration(layer,12,95+tap)
                        row['tap_copy_subset'] = duration(layer,95+tap if early else 12,90+tap)
                        taps.append(dict(tap=tap, input_layer=layer, gpu=gpu, visit=visit, row=offset, n=n,
                                         early=early, copy_ms_bounds=row['tap_copy_subset']))
                    covered=add_bounds(row[k] for k in PARTITION)
                    # All partition spans share this card's affine rate; subtraction
                    # pairs the same endpoint, rather than subtracting independent bounds.
                    row['layer_other']=[row['layer_total'][i]-covered[i] for i in (0,1)]
                    require(min(row['layer_other']) >= -1e-8, 'overlapping layer partition')
                    row['shared_expert_elapsed_subset']=duration(layer,50,51)
                    # Intersecting stream envelopes do not prove simultaneous
                    # compute, and are not added to the main-stream partition.
                    first=max(phases[layer,50],phases[layer,24]);last=min(phases[layer,51],phases[layer,27])
                    row['shared_routed_envelope_intersection_subset']=clock.duration(first,last) if last>first else [0.,0.]
                    for key,value in row.items():
                        if not warm or matched[0]['reused'] > 0:
                            per_layer[layer,T,offset,n][key].append(value)
                        for i in (0,1):
                            totals[key][i]+=value[i]
                            local[key][i]+=value[i]
            if cyclic:
                stage['local_tail_ms_bounds'] = clock.duration(prev_tick,stage_end)
            if gpu==3:
                head = {s['phase']:s['tick'] for s in ss if s['layer']==40}
                spans = [('head_hc',40,41),('head_input_quantize',41,42)]
                if window in gathers:
                    spans.extend([('head_publish',42,70),('head_local_matrix',70,71),('head_local_pick',71,43)])
                else:
                    spans.extend([('head_matrix',42,43),('head_pick',43,44)])
                for name,a,b in spans:
                    totals[name]=clock.duration(head[a],head[b])
            if not v7:
                stage.pop('groups')
            stages.append(stage)
        route=add_bounds(totals[k] for k in ('routed_gu','routed_hidden_quantize','routed_down'))
        body=totals['layer_total']
        # C is only the observed serial sum minus routed E, not an EP forecast.
        other=[body[i]-route[i] for i in (0,1)]
        result={'window':window,'position':pos,'T':T,'corpus_index':matched[0]['corpus_index'],
                'cache_scope':'warm' if matched[0].get('reused',0)>0 else 'cold',
                'phase_ms_bounds':dict(totals),'routed_E_ms_bounds':route,
                'actual_route_load':route_load,
                'body_C_without_routed_E_ms_bounds':other,'owners':stages}
        if cyclic:
            # This is logical path order, not a reconstruction of wall-clock order.
            taps.sort(key=lambda x:(x['row'],x['visit'],x['input_layer']))
            require([(x['row'],x['tap']) for x in taps]==[(o,k) for o,_ in groups(T) for k in range(5)],
                    'incomplete ordered block-input taps')
            result['ordered_taps'] = taps
            if window in gathers:
                result['compact_target'] = local_head(windows,clocks,window,gathers[window],req)
        else:
            result['first_entry_to_final_pick_ms_bounds'] = gap(end,start)
        if v7 and not cyclic:
            result.update(pipeline(stages))
            pick = next(s for s in windows[3][window] if s['phase']==44)
            pick_bounds = clocks[3].bounds(pick['tick'])
            if window in gathers:
                top = compact_head(windows,clocks,window,gathers[window],req)
                result['compact_target'] = top
                result['phase_ms_bounds']['head_input_to_host_merge_critical'] = top['critical_ms_bounds']
                pick_bounds = [gathers[window]['merged']]*2
            result['first_entry_to_final_pick_ms_bounds'] = gap(pick_bounds,start)
            if previous_pick and previous_pick[:2] == (window-1,req['corpus_index']):
                result['previous_pick_to_entry_ms_bounds'] = gap(start,previous_pick[2])
            previous_pick = window,req['corpus_index'],pick_bounds
        if not cyclic:
            require(result['first_entry_to_final_pick_ms_bounds'][0]>0,'cross-owner clock order')
        if not warm or matched[0]['reused'] > 0:
            by_width[T].append(result)
        all_windows.append(result)
    if v7:
        require(bool(by_width) and not any(remaining.values()), 'missing actual MICRO4 samples')
    else:
        require(set(by_width)=={2,3} and all(len(by_width[t])>=minimum_per_width for t in (2,3)),
            'insufficient actual warm adaptive T2/T3 coverage' if warm else 'insufficient actual adaptive T2/T3 coverage')
    width_report={}
    for t,rows in sorted(by_width.items()):
        width_report[str(t)]={'windows':len(rows),
            'phase_mean_ms_bounds':{k:mean_bounds([r['phase_ms_bounds'][k] for r in rows]) for k in rows[0]['phase_ms_bounds']},
            'routed_E_mean_ms_bounds':mean_bounds([r['routed_E_ms_bounds'] for r in rows]),
            'body_C_without_routed_E_mean_ms_bounds':mean_bounds([r['body_C_without_routed_E_ms_bounds'] for r in rows])}
        if not cyclic:
            width_report[str(t)]['entry_to_final_pick_mean_ms_bounds'] = mean_bounds([r['first_entry_to_final_pick_ms_bounds'] for r in rows])
        if v7:
            width_report[str(t)]['below_minimum'] = len(rows)<minimum_per_width
            group_report = width_report[str(t)]['groups'] = []
            for gpu in range(4):
                for i,group in enumerate(rows[0]['owners'][gpu]['groups']):
                    def group_mean(field):
                        return {k:mean_bounds([r['owners'][gpu]['groups'][i][field][k] for r in rows])
                                for k in group[field]}
                    detail = dict(gpu=gpu,row=group['row'],n=group['n'],phase_mean_ms_bounds=group_mean('phase_ms_bounds'))
                    if cyclic:
                        detail.update(visit=group['visit'], layers=group['layers'],
                                      timing_mean_ms_bounds=group_mean('timing_ms_bounds'))
                    group_report.append(detail)
            if cyclic:
                group_report.sort(key=lambda x:(x['visit'],x['row']))
                width_report[str(t)]['owners'] = [dict(gpu=gpu,
                    stage_mean_ms_bounds=mean_bounds([r['owners'][gpu]['stage_ms_bounds'] for r in rows]),
                    local_tail_mean_ms_bounds=mean_bounds([r['owners'][gpu]['local_tail_ms_bounds'] for r in rows]))
                    for gpu in range(4)]
        for ranks in (2,4):
            loads=[max(layer['counts'+str(ranks)])/(layer['n']*8/ranks)
                   for r in rows for layer in r['actual_route_load']]
            width_report[str(t)]['route_count_imbalance_'+str(ranks)]={
                'mean_max_over_balanced':statistics.fmean(loads),'max_max_over_balanced':max(loads),
                'scope':'Counts per actual layer/group, not weighted kernel cost or achieved EP speedup'}
    report = {'schema':'qwen4.adaptive-phase-timeline.v8' if v8 else 'qwen4.adaptive-phase-timeline.v7' if v7 else 'qwen4.adaptive-phase-timeline.v6' if cards['0']['observer_version'] >= 6 else 'qwen4.adaptive-phase-timeline.v5',
            'status':'MICRO4_OBSERVER_DIAGNOSTIC' if v7 else 'VALID_ACTUAL_WARM_ADAPTIVE_T2_T3_DIAGNOSTIC' if warm else 'VALID_ACTUAL_ADAPTIVE_T2_T3_DIAGNOSTIC',
            'cards':cards,'widths':width_report,'windows':all_windows,
            'layers':[{'layer':layer,'T':t,'row':offset,'n':n,'mean_ms_bounds':{k:mean_bounds(v) for k,v in values.items()}}
                      for (layer,t,offset,n),values in sorted(per_layer.items())],
            'scope':{'paired_rope2_even_widths':qsa_rope2,'paired_qsa_front_even_widths':qsa_front,'exact_sidecar_dispatch_verified':v8,'compact_even_widths_include_host_merge':v8,
                     'native_operators_unchanged':True,'adaptive_policy_unchanged':True,
                     'cache_semantics':'warm_continuations_only' if warm else 'historical_cold_fixture',
                     'cold_seed_samples_excluded_from_aggregates':warm,
                     'route_census_verified_from_native_ID_snapshots':True,
                     'operator_envelopes_include_marker_overhead':True,'subphases_not_additive_with_parent':True,
                     'qsa_detail_partitions_mixer':cards['0']['observer_version'] >= 6,
                     'body_C_and_routed_E_are_instrumented_sums_not_OFF_cost':True,
                     'shared_elapsed_and_intersection_are_subsets_not_additive':True,
                     'stage_done_excludes_commit':True,'phase_envelopes_are_not_compute_overlap_proof':True,
                     'original_OFF_ON_cost_controls_required':True,'clean_speed_claim':False}}

    if cyclic:
        report['scope'].update(cycle_cuts=list(cycle_cuts()), fused_receive=cycle_rx,
            first_gap_includes_setup=True, terminal_tail_includes_early_verdict=True,
            clock_scope='owner-local durations only; no cross-device timestamps or critical path',
            work_scope='sums of local layer intervals are not elapsed time or utilization',
            receive_scope='first fenced CTA partitions wait and payload tail; CTA overlap and marker latency remain',
            tap_scope='ordered physical input copies per group, not sink bytes or cross-owner issue order')
        for gpu in range(4):
            cards[str(gpu)]['stage_entry_to_wait_scope']='see each visit and group; first local gap includes setup'
        layout = {l:(v,v%4) for v in range(16) for l in visit_layers(v)}
        for item in report['layers']:
            layer = item['layer']
            visit,gpu = layout[layer]
            physical = owner_layers(gpu,True)
            slot = physical.index(layer)
            qbase = 10*gpu//4
            qlocal = sum(l%4==3 for l in physical[:slot])
            qsa = layer%4==3
            item.update(visit=visit,gpu=gpu,slot=slot,storage_row=10*gpu+slot,
                        state='qsa' if qsa else 'gdn', state_slot=qlocal if qsa else slot-qlocal,
                        state_index=qbase+qlocal if qsa else 10*gpu-qbase+slot-qlocal)
    return report


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log',type=Path,required=True);ap.add_argument('--requests',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    raw=args.log.read_bytes();result=analyze(parse(raw.decode()),json.loads(args.requests.read_text()))
    result['input_sha256']=hashlib.sha256(raw).hexdigest()
    args.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'widths':result['widths']},sort_keys=True))
