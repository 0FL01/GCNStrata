#!/usr/bin/env python3
"""Selective TP component under the current inherited exclusive lease, no service actions."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from run_q8_pmc import need, sha, load, save


def closure(records, owner, width, minimum, head, uncached, repetitions):
    identities = [x for x in records if x.get('kind') == 'identity']
    ends = [x for x in records if x.get('kind') == 'closure']
    need(len(identities) == len(ends) == 1, 'Exactly one identity and closure required')
    identity, end = identities[0], ends[0]
    expected = dict(owner=owner, T=width, minimum_rows=minimum, head=head, uncached_output=uncached, phases=10+head)
    need(all(identity.get(k) == v for k, v in expected.items()), 'Native case differs')
    need(identity.get('words_per_stage', 0) > 0 and 'post-join' in identity.get('device_consumer', ''), 'Device consumer absent')
    need(end == dict(kind='closure', status='PASS', clean_tg_claim=False, host_launches_per_layer=0, graphs_per_candidate_stage=4), 'Native closure differs')
    parity = [x for x in records if x.get('kind') == 'parity']
    need([x.get('input') for x in parity] == [0, 1, 0, 1] and all(x.get('status') == 'PASS' and x.get('compared_words') == 2*identity['words_per_stage'] for x in parity), 'A/B/A and post-timing B incomplete')
    graphs = [x for x in records if x.get('kind') == 'graph']
    coordinates = [(x['mode'], x['logical_rank']) for x in graphs]
    need(len(coordinates) == 9 and set(coordinates) == {(0, 0)} | {(m, r) for m in (1, 2) for r in range(4)}, 'Graph ownership incomplete')
    for g in graphs:
        want = 0 if g['mode'] == 0 else (3*identity['phases'] if g['logical_rank'] == 0 else identity['phases'] if g['mode'] == 1 else 0)
        need(g['physical_device'] == (owner+g['logical_rank']) % 4 and g['memcpy_nodes'] == want and g['nodes'] > want, 'Graph mapping or captured DMA differs')
    timings = [x for x in records if x.get('kind') == 'timing']
    need(len(timings) == 2 and {x['mode'] for x in timings} == {1, 2}, 'Both controls required')
    for x in timings:
        need(x.get('whole_phase') is True and x.get('paired_samples') == 2*repetitions and all(isinstance(x.get(k), (int, float)) and math.isfinite(x[k]) and x[k] > 0 for k in ('local_gpu_ms', 'candidate_gpu_ms', 'local_wall_ms', 'candidate_wall_ms')), 'ABBA timing incomplete')
    return identity, end, timings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--lease-plan', type=Path, required=True); p.add_argument('--lease-plan-sha256', required=True)
    p.add_argument('--target-pin', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--minimum-rows', type=int, choices=(4096, 8192), default=8192)
    p.add_argument('--uncached-output', type=int, choices=(0, 1), required=True)
    p.add_argument('--repetitions', type=int, default=12); p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--admit-only', action='store_true'); a = p.parse_args()
    os.umask(0o077); packet = Path(__file__).resolve().parent
    need(sha(packet/'gate.private.json') == a.manifest_sha256, 'Manifest hash differs')
    m = load(packet/'gate.private.json'); need(m['schema'] == 'qwen4.selective-tp.gate.v1', 'Manifest schema differs')
    for filename, digest in m['files'].items():
        q = Path(filename); need(not q.is_absolute() and '..' not in q.parts and sha(packet/q) == digest, 'Packet source/helper changed')
    from run_ep_window import locks, path_arg, read_target_pin, require_kfd_empty, wait_kfd_empty
    from run_kquant_component import controlled_env, loader_paths, stop_owned
    name, held, binding_sha = locks(a.lease_plan, a.lease_plan_sha256); lp = load(a.lease_plan)
    need(a.lease_plan_sha256 == m['lease_plan_sha256'] and lp['base'] == m['lease_base'] and lp['identity'] == m['selected_identity'], 'Fresh selected lease differs')
    need(2 <= a.repetitions <= 30 and 30 <= a.timeout <= 240, 'Unbounded request')
    root, out = path_arg(m['task_root']).resolve(strict=True), path_arg(str(a.out)).resolve()
    need(root in out.parents and not out.exists(), 'Fresh owned output required')
    for x in m['pins']: need(sha(path_arg(x['path'])) == x['sha256'], 'Input/provider pin differs: '+x['path'])
    binary, target = path_arg(m['binary']), path_arg(m['target'])
    witness = read_target_pin(a.target_pin, target, name, a.lease_plan_sha256, binding_sha)
    need(witness['witness']['sha256'] == m['target_sha256'], 'Target differs')
    config = load(m['config']); need(config['env'].get('STRATA_Q4_Q8_POLICY') == '1', 'Selected Q8 policy absent')
    env = controlled_env(config, 0); env.update(ROCR_VISIBLE_DEVICES='0,1,2,3', HIP_VISIBLE_DEVICES='0,1,2,3', LD_LIBRARY_PATH=m['rocm_root']+'/lib')
    providers = loader_paths(binary, env); need(set(providers) == set(m['providers']), 'Provider set differs')
    for key, value in providers.items():
        expected = m['providers'][key]; need(all(value[k] == expected[k] for k in value) and sha(value['resolved_path']) == expected['sha256'], 'Provider path/bytes differ')
    build = load(m['build_receipt'])
    need(build['status'] == 'CPU_LINK_PASS' and build['probe_commit'] == m['source_commit'] and build['elf_sha256'] == sha(binary), 'Build proof differs')
    need(m['owner'] == 3 and m['width'] == 4 and m['head'] == 1 and len(m['captures_A']) == len(m['captures_B']) == 10, 'Prepared DF fixture differs')
    receipt = dict(status='ADMITTED', source_commit=m['source_commit'], elf_sha256=sha(binary), gate_manifest_sha256=a.manifest_sha256, lease_name=name, locks=held, lease_plan_sha256=a.lease_plan_sha256, lease_binding_sha256=binding_sha, target=witness, environment=env, providers=m['providers'], scope='Actual DF64 T4 MoE hidden rows reused as front/head input. Cached/uncached output explicit. Timing includes pre/post device consumer; no E2E or capacity claim.')
    if a.admit_only: print(json.dumps(receipt)); return
    out.mkdir(mode=0o700); log = out/'native.private.log'; process = error = None; start = time.monotonic()
    def interrupted(sig, frame): raise InterruptedError('Owned TP interrupted by signal '+str(sig))
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, interrupted)
    try:
        receipt['kfd_before'] = require_kfd_empty()
        need(locks(a.lease_plan, a.lease_plan_sha256) == (name, held, binding_sha), 'Lease changed before launch')
        read_target_pin(a.target_pin, target, name, a.lease_plan_sha256, binding_sha)
        argv = [str(binary), str(target), ','.join(m['captures_A']), ','.join(m['captures_B']), str(m['owner']), str(m['width']), str(a.minimum_rows), str(m['head']), str(a.uncached_output), str(a.repetitions)]
        receipt.update(status='RUNNING', argv=argv); save(out/'receipt.private.json', receipt)
        with log.open('xb') as stream:
            process = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(8, 9), start_new_session=True)
            receipt['owned_pid'] = process.pid; save(out/'receipt.private.json', receipt)
            receipt['returncode'] = process.wait(timeout=a.timeout)
        need(receipt['returncode'] == 0, 'Native component failed')
        records = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{')]
        identity, end, timings = closure(records, m['owner'], m['width'], a.minimum_rows, m['head'], a.uncached_output, a.repetitions)
        receipt.update(status='ACTUAL_SELECTIVE_TP_PASS', identity=identity, closure=end, timings=timings)
    except BaseException as exc: error = exc; receipt.update(status='FAIL', error=repr(exc))
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, signal.SIG_IGN)
        try:
            stop_owned(process); receipt['kfd_after'] = wait_kfd_empty()
            need(locks(a.lease_plan, a.lease_plan_sha256) == (name, held, binding_sha), 'Lease changed during component')
            read_target_pin(a.target_pin, target, name, a.lease_plan_sha256, binding_sha)
        except BaseException as exc: error = error or exc; receipt.update(status='FAIL', cleanup_error=repr(exc))
        receipt['wall_seconds'] = time.monotonic()-start
        if log.exists(): receipt['log_sha256'] = sha(log)
        save(out/'receipt.private.json', receipt)
    print(json.dumps({'status': receipt['status'], 'out': str(out), 'error': repr(error) if error else None}), flush=True)
    if error: raise error


if __name__ == '__main__': main()
