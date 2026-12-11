#!/usr/bin/env python3
"""One bounded eight-dispatch Q8 PMC capture inside an existing exclusive lease.

The packet includes pinned run_ep_window/capture and run_kquant_component
helpers. This wrapper never acquires a lease or changes a service.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

GROUPS = {
    'hbm': ('TCC_EA_RDREQ_32B_sum', 'TCC_EA_RDREQ_sum', 'TCC_EA1_RDREQ_32B_sum', 'TCC_EA1_RDREQ_sum'),
    'sq': ('SQ_WAVES_sum', 'SQ_INSTS_VALU', 'SQ_INSTS_SMEM', 'SQ_INSTS_VMEM_RD'),
    'lds': ('SQ_WAVES_sum', 'SQ_INSTS_LDS', 'SQ_LDS_BANK_CONFLICT', 'SQ_WAIT_INST_LDS'),
}


def need(ok, message):
    if not ok: raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def counter_rows(rows, group, width, R, lds):
    need(rows, 'Counter output is empty')
    expected = set(GROUPS[group]); dispatches = {}; seen = set(); forms = {}
    for row in rows:
        need({'Dispatch_Id', 'Kernel_Name', 'Counter_Name', 'Counter_Value'} <= set(row), 'Unknown SDK counter CSV schema')
        dispatch = row['Dispatch_Id']; kernel = row['Kernel_Name']; name = row['Counter_Name']
        need(dispatch.isdecimal(), 'Unknown SDK dispatch ID')
        need('native_mmvq_wave_' in kernel and ('_lds_kernel' in kernel) == lds and
             re.search(r',\s*' + str(width) + r',\s*' + str(R) + r'\s*>', kernel), 'Counter kernel/template differs')
        # SDK releases may preserve the instance suffix in Counter_Name. The
        # raw rows remain retained; each per-SE value is summed exactly once.
        base = name.split('[', 1)[0]
        need(base in expected and (name == base or re.fullmatch(re.escape(base) + r'\[[0-9:, =A-Za-z_]+\]', name)), 'Unexpected counter name')
        need((dispatch, name) not in seen, 'Duplicate dispatch/counter record')
        seen.add((dispatch, name))
        form = name != base; key = (dispatch, base)
        need(key not in forms or forms[key] == form, 'Mixed aggregate and instance records')
        forms[key] = form
        value = float(row['Counter_Value'])
        need(math.isfinite(value) and value >= 0, 'Nonfinite/negative counter')
        item = dispatches.setdefault(dispatch, {'kernel': kernel, 'values': {}, 'record_counts': {}})
        need(item['kernel'] == kernel, 'Dispatch identity changed')
        item['values'][base] = item['values'].get(base, 0.0) + value
        item['record_counts'][base] = item['record_counts'].get(base, 0) + 1
    need(len(dispatches) == 8 and all(set(x['values']) == expected for x in dispatches.values()),
         'Exactly eight complete target dispatches required; warm/setup capture is not admitted')
    ordered = [dict(dispatch_id=int(k), **v) for k, v in sorted(dispatches.items(), key=lambda kv: int(kv[0]))]
    if group == 'hbm':
        for item in ordered:
            v = item['values']; a, a32 = v['TCC_EA_RDREQ_sum'], v['TCC_EA_RDREQ_32B_sum']
            b, b32 = v['TCC_EA1_RDREQ_sum'], v['TCC_EA1_RDREQ_32B_sum']
            need(a32 <= a and b32 <= b, '32-byte request subset exceeds total')
            item['read_bytes_ea'] = a32 * 32 + (a - a32) * 64
            item['read_bytes_ea1'] = b32 * 32 + (b - b32) * 64
            item['read_bytes_total'] = item['read_bytes_ea'] + item['read_bytes_ea1']
    else:
        need(all(x['values']['SQ_WAVES_sum'] > 0 for x in ordered), 'No waves observed')
    return ordered


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest-sha256', required=True)
    ap.add_argument('--lease-plan', type=Path, required=True); ap.add_argument('--lease-plan-sha256', required=True)
    ap.add_argument('--target-pin', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', type=int, default=0); ap.add_argument('--width', type=int, choices=(5, 8), required=True)
    ap.add_argument('--rows', type=int, choices=(1, 2), required=True); ap.add_argument('--lds', type=int, choices=(0, 1), required=True)
    ap.add_argument('--group', choices=GROUPS, required=True); ap.add_argument('--timeout', type=int, default=120)
    ap.add_argument('--admit-only', action='store_true'); a = ap.parse_args()
    os.umask(0o077); packet = Path(__file__).resolve().parent
    need(sha(packet / 'gate.private.json') == a.manifest_sha256, 'Manifest hash differs')
    m = load(packet / 'gate.private.json'); need(m['schema'] == 'qwen4.q8-pmc.gate.v1', 'Manifest schema differs')
    for name, digest in m['files'].items():
        q = Path(name); need(not q.is_absolute() and '..' not in q.parts and sha(packet / q) == digest, 'Packet helper/source differs')
    from run_ep_window import locks, path_arg, read_target_pin, require_kfd_empty, wait_kfd_empty
    from run_kquant_component import controlled_env, loader_paths, stop_owned
    name, held, binding_sha = locks(a.lease_plan, a.lease_plan_sha256)
    lp = load(a.lease_plan)
    need(lp['base'] == m['lease_base'] and lp['identity'] == m['selected_identity'], 'Fresh selected Q8 research lease required')
    need(30 <= a.timeout <= 180 and (a.rows, a.lds) in ((2, 0), (1, 1)), 'Unbounded or unreviewed PMC case')
    root, out = path_arg(m['task_root']).resolve(strict=True), path_arg(str(a.out)).resolve()
    need(root in out.parents and not out.exists(), 'Fresh task-owned output required')
    for item in m['pins']:
        need(sha(path_arg(item['path'])) == item['sha256'], 'Pinned input/provider changed: ' + item['path'])
    binary, target, capture = [path_arg(m[k]) for k in ('binary', 'target', 'capture')]
    witness = read_target_pin(a.target_pin, target, name, a.lease_plan_sha256, binding_sha)
    need(witness['witness']['sha256'] == m['target_sha256'], 'Actual target hash differs')
    config = load(m['config']); env = controlled_env(config, a.device)
    need(config['env'].get('STRATA_Q4_Q8_POLICY') == '1', 'Selected Q8 policy absent')
    need(not any(k in config['env'] for k in ('STRATA_MMVQ_WAVE', 'STRATA_MMVQ_WAVE_LDS', 'STRATA_MMVQ_MULTI_EXACT',
         'STRATA_Q8_0_PACK', 'STRATA_FUSED_SWIGLU_Q81')), 'Canonical Q8/shared activation control overridden')
    env['LD_LIBRARY_PATH'] = m['rocm_root'] + '/lib'
    providers = loader_paths(binary, env)
    need(set(providers) == set(m['providers']), 'Host loader provider set differs')
    for key, current in providers.items():
        expected = m['providers'][key]
        need(all(current[k] == expected[k] for k in current) and sha(current['resolved_path']) == expected['sha256'], 'Loader provider bytes/path differ: ' + key)
    build = load(m['build_receipt'])
    need(build['status'] == 'CPU_LINK_PASS' and build['probe_commit'] == m['source_commit'] and
         build['elf_sha256'] == sha(binary), 'Pinned component link proof differs')
    receipt = {'status': 'ADMITTED', 'source_commit': m['source_commit'], 'elf_sha256': sha(binary),
               'lease_name': name, 'locks': held, 'lease_plan_sha256': a.lease_plan_sha256, 'lease_binding_sha256': binding_sha,
               'target': witness, 'physical_device': a.device, 'native_logical_device': 0, 'width': a.width, 'rows': a.rows,
               'lds': a.lds, 'group': a.group, 'counters': GROUPS[a.group], 'environment': env, 'providers': m['providers'],
               'scope': 'Actual shared-down weights and canonical input from leading actual captured rows. Eight target graph dispatches, first after eviction read then seven reuses. Counter timing is diagnostic; SQ waves are not occupancy; no TG claim.'}
    if a.admit_only: print(json.dumps(receipt)); return
    out.mkdir(mode=0o700); log = out / 'native.private.log'; process = error = None; start = time.monotonic()
    def interrupted(sig, frame): raise InterruptedError('PMC interrupted by signal ' + str(sig))
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, interrupted)
    try:
        receipt['kfd_before'] = require_kfd_empty()
        need(locks(a.lease_plan, a.lease_plan_sha256) == (name, held, binding_sha), 'Lease changed before launch')
        read_target_pin(a.target_pin, target, name, a.lease_plan_sha256, binding_sha)
        argv = [m['profiler'], '--rocm-root', m['rocm_root'], '--selected-regions', '--kernel-trace', '--marker-trace',
                '--kernel-include-regex', 'native_mmvq_wave(_lds)?_kernel', '--output-format', 'csv',
                '--output-directory', str(out / 'trace'), '--output-file', 'q8-pmc', '--pmc', *GROUPS[a.group], '--',
                str(binary), str(target), str(capture), '0', str(a.width), str(a.rows), str(a.lds)]
        receipt.update(status='RUNNING', argv=argv); save(out / 'receipt.private.json', receipt)
        with log.open('xb') as stream:
            process = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(8, 9), start_new_session=True)
            receipt['owned_pid'] = process.pid; save(out / 'receipt.private.json', receipt)
            receipt['returncode'] = process.wait(timeout=a.timeout)
        need(receipt['returncode'] == 0, 'Native/profiler failed')
        records = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{')]
        identities = [x for x in records if x.get('kind') == 'identity']; closures = [x for x in records if x.get('kind') == 'closure']
        need(len(identities) == len(closures) == 1, 'Missing or duplicate component closure')
        identity, closure = identities[0], closures[0]
        need(all(identity[k] == v for k, v in {'layer': 32, 'capture_T': 8, 'T': a.width, 'K': 512, 'M': 2048,
             'R': a.rows, 'LDS': a.lds, 'device': 0, 'selected_dispatches': 8}.items()), 'Actual component case differs')
        need(closure['status'] == 'PASS' and closure['selected_dispatches'] == 8 and closure['compared_output_words'] == a.width * 2048 and
             closure['clean_tg_claim'] is False, 'Component parity/ROI closure differs')
        live = [x for x in records if x.get('kind') == 'provider']
        need(len(live) == len(m['live_providers']) and {x['key'] for x in live} == set(m['live_providers']), 'Live provider proof missing')
        for x in live:
            expected = m['live_providers'][x['key']]; resolved = str(Path(x['path']).resolve(strict=True))
            need(resolved == expected['resolved_path'] and sha(resolved) == expected['sha256'], 'Live provider changed: ' + x['key'])
        files = list((out / 'trace').rglob('*_counter_collection.csv'))
        need(len(files) == 1 and not files[0].is_symlink(), 'One counter CSV required')
        with files[0].open(newline='') as stream: counters = counter_rows(list(csv.DictReader(stream)), a.group, a.width, a.rows, bool(a.lds))
        receipt.update(status='ACTUAL_Q8_PMC_PASS', identity=identity, closure=closure, live_providers=live,
                       dispatches=counters, counter_csv={'path': str(files[0]), 'sha256': sha(files[0])})
    except BaseException as exc:
        error = exc; receipt.update(status='FAIL', error=repr(exc))
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, signal.SIG_IGN)
        try:
            stop_owned(process); receipt['kfd_after'] = wait_kfd_empty()
            need(locks(a.lease_plan, a.lease_plan_sha256) == (name, held, binding_sha), 'Lease changed during capture')
            read_target_pin(a.target_pin, target, name, a.lease_plan_sha256, binding_sha)
        except BaseException as exc:
            receipt.update(status='FAIL', cleanup_error=repr(exc)); error = error or exc
        receipt['wall_seconds'] = time.monotonic() - start
        if log.exists(): receipt['log_sha256'] = sha(log)
        receipt['trace_files'] = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p != out / 'receipt.private.json'}
        save(out / 'receipt.private.json', receipt)
    print(json.dumps({'status': receipt['status'], 'out': str(out), 'error': repr(error) if error else None}), flush=True)
    if error: raise error


if __name__ == '__main__':
    main()
