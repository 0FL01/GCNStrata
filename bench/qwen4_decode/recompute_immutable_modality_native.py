#!/usr/bin/env python3
"""CPU-only raw reparse of R16/031; receipt timestamps are not log clocks."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import recompute_modality_native as old
from recompute_modality_native import need, load, sha, without_at

SOURCE = 'ec76ae28a1c4bde2ba3110a75cc3fc6e7798358e'
ELF = 'e35a81d0bd6619517e6cdbf6725cf1d68fa58208d894bd38a15698b3bf74a804'
JOB = '031-modality-immutable-native'
JOB_SHA = '4bfcba69038cde8f63e26083d913f5ca986e4273939cd886cbc60d2cc223b98b'
PLAN_SHA = '57b348e929c7a13f17d4079a8069b1986fda75ab3be65533548608f8ff71f470'


def run(campaign):
    jobs = campaign / 'jobs'
    paths = [jobs / (JOB + ext) for ext in ('.json', '.started.json', '.result.json')]
    job, started, terminal = map(load, paths)
    need(sha(paths[0]) == started['job_sha256'] == terminal['job_sha256'] == JOB_SHA and
         terminal['returncode'] == 0 and not terminal['timed_out'] and terminal['cleanup_error'] is None,
         'No clean original worker terminal')
    argv = job['argv']
    packet = Path(argv[2]).parent
    plan_path = Path(argv[argv.index('--plan') + 1]); plan = load(plan_path)
    need(sha(plan_path) == argv[argv.index('--plan-sha256') + 1] == PLAN_SHA and
         plan['execution']['campaign'] == str(campaign), 'Different plan or campaign')
    files = {str(p):sha(p) for p in paths + [plan_path]}
    for path, digest in job['pins'].items():
        need(sha(path) == digest, 'Changed job input: ' + path); files[path] = digest
    sys.path.insert(0, str(packet))
    import run_native as G
    need(Path(G.__file__).resolve() == Path(argv[2]) and sha(G.__file__) == plan['driver_sha256'] and
         sha(G.M.__file__) == plan['witness_sha256'], 'Different driver/strict bank witness')
    _, gate, profile, base, fixture, mounts = G.admit(SimpleNamespace(plan=plan_path, plan_sha256=PLAN_SHA))
    root = campaign / JOB; receipt = root / 'receipt.private.json'; raw = load(receipt); files[str(receipt)] = sha(receipt)
    ident = G.R.runtime_identity(plan)
    need(ident['source_commit'] == SOURCE and ident['elf_sha256'] == ELF and ident == raw['identity'] and
         raw['plan_sha256'] == PLAN_SHA and raw['execution'] == plan['execution'] and
         raw['status'] == 'PASS_IMMUTABLE_MODALITY_OWN_TARGET_TRANSITIONS_AND_CACHE' and
         raw['kfd_after']['status'] == 'OWN_DEVICES_EMPTY' and raw['own_state_qualified'] and
         not any(raw[k] for k in ('fixed32_http_quality_qualified','capacity_qualified','quality_qualified',
                                   'production_qualified','clean_performance_claim','fatal_partial_failure_observed')),
         'Different runtime, native verdict or scope')
    # The strict witness keys its per-generation proofs by integer; JSON journals
    # use strings. Normalize only the finished result, not any event or proof.
    class JournalWitness(G.M.Witness):
        def result(self):
            return json.loads(json.dumps(super().result(), allow_nan=False))
    reader = SimpleNamespace(M=SimpleNamespace(Witness=JournalWitness, ORIGINAL=G.M.ORIGINAL, PHASE=G.M.PHASE),
                             receive_rebind_stop=G.receive_rebind_stop)
    first = None; arms = {}; image_dir = Path(plan['image_fixture']) / 'out'
    need([x['arm'] for x in raw['arms']] == ['own-actual-t1','own-spec8'], 'Wrong arm inventory')
    for arm in raw['arms']:
        name = arm['arm']; actual = name == 'own-actual-t1'; resolved = load(root/name/'resolved.private.json')
        args = gate.state_args(profile['args'], 'reference' if actual else 'candidate')
        env = dict(profile['env'], **gate.STATE_ENV, STRATA_STATE_HASH_GDN_FULL='1')
        if actual:
            for k in gate.MTP_ENV: env.pop(k,None)
            env = gate.kernel_policy.state_reference_environment(env)
        cmd = resolved['command']; owners = [x.split('=',1)[1] for x in cmd if x.startswith('qwen4.qualification.owner=')]
        need(len(owners) == 1 and cmd.count('--name') == 1 and resolved['env'] == env and resolved['args'] == args and
             all(resolved[k] == v for k,v in ident.items()) and cmd == gate.command(cmd[cmd.index('--name')+1],owners[0],
             plan['image'],profile['binary'],args,env,mounts,[(str(image_dir),str(image_dir))]), 'Wrong resolved invocation')
        rows, checks, count, diagnostics = old.parse_arm(root/name, arm, reader, gate, base, fixture, image_dir, files)
        if actual: first = rows
        else:
            for case in old.CASES:
                checks[case] = gate.compare_target(first[case], rows[case], case == 'original/stop-during-rebind')
        saved = dict(arm['checks']); wall = saved.pop('startup_wall_ms'); proof = checks['resident_banks']
        need(without_at(saved) == without_at(checks) and math.isfinite(wall) and
             wall >= proof['host_images']['complete']['startup_ms'] and count == 360, 'Reparsed checks differ')
        arms[name] = dict(requests=len(rows), full_gdn_layer_witnesses=count, generations=len(proof['banks']),
                          layers_per_generation=[len(b) for b in proof['banks']],
                          transition_ms=[x['ms'] for x in diagnostics], captured_startup_wall_ms=wall,
                          peak_rss_mib=max(x['peak_rss_mib'] for x in proof['host_images']['memory']))
    return dict(status='PASS_R16_IMMUTABLE_NATIVE_FROM_RAW', identity=ident, arms=arms,
                captured_stop_order_checked=True, arrival_times_rederived=False,
                capacity_qualified=False, quality_qualified=False, production_qualified=False, files_sha256=files)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('campaign',type=Path); parser.add_argument('out',type=Path)
    args=parser.parse_args(); result=run(args.campaign.resolve())
    with args.out.open('x') as out: print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False),file=out)
    print(result['status'],sha(args.out))
