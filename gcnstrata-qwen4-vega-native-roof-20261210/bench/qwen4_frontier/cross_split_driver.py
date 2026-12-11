#!/usr/bin/env python3
"""Canonical GDN/QSA/MTP qualification under an already admitted outer lease.

Four fresh, matched-history processes establish observer neutrality separately
for both sides before comparing canonical logical state. All output is private
diagnostic evidence; no clean performance or production qualification claim.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


q = module('cross_split_legacy_qualification', ROOT / 'bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py')
c = module('cross_split_canonical_state', Path(__file__).with_name('cross_split_state.py'))
CONTROLS = ('STRATA_MMQ_QWEN4_BUCKET', 'STRATA_QWEN4_MTP_HIDDEN_BATCH', 'STRATA_Q4_QSA_WIDE4')
FULL = 'STRATA_STATE_HASH_GDN_FULL'
ARMS = ('REFERENCE_LEGACY', 'REFERENCE_CANONICAL', 'CANDIDATE_LEGACY', 'CANDIDATE_CANONICAL')
STAGE_CACHE_RE = re.compile(r'^strata generate: layer split: CUDA([1-3]) runs layers ([0-9]+)-([0-9]+), '
                           r'expert cache ([0-9]+) slots \([0-9.]+ GiB\), ([0-9]+) of its ([0-9]+) profiled pairs; slot 0 verified$')
PRIMARY_CACHE_RE = re.compile(r'^strata generate: expert cache ([0-9]+) slots, ')
PRIMARY_FILL_RE = re.compile(r'^strata generate: pre-filled ([0-9]+) of ([0-9]+) slots from the profile in .*; slot 0 verified$')
SCHEMA = 'qwen4.canonical-state-matrix.v1'


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def one_arg(args, key, expected=None):
    q.need(args.count(key) == 1 and args.index(key) + 1 < len(args), 'one explicit argument required: ' + key)
    value = args[args.index(key) + 1]
    if expected is not None:
        q.need(value == expected, 'native configuration changed: ' + key)
    return value


def plan_arms(plan):
    required = {'schema', 'mode', 'cold', 'cap', 'agentops', 'agentops_cap', 'reference_env', 'candidate_env'}
    q.need(set(plan) == required and plan['schema'] == SCHEMA, 'unexpected plan schema or fields')
    q.need(plan['mode'] in ('split', 'same_split'), 'unsupported comparison mode')
    q.need(isinstance(plan['cold'], list) and plan['cold'] in ([256, 32768, 65536], [256, 2048, 32768, 65536]),
           'fixed short/32K/64K cold coverage required, with optional medium2K')
    for key in ('cap', 'agentops_cap'):
        q.need(type(plan[key]) is int and 16 <= plan[key] <= 128, 'bounded deterministic token cap required')
    q.need(isinstance(plan['agentops'], list) and len(plan['agentops']) >= 4 and len(plan['agentops']) <= 24 and
           all(isinstance(x, str) and x for x in plan['agentops']) and len(set(plan['agentops'])) == len(plan['agentops']),
           'explicit unique actual AgentOps requests required')
    for key in ('reference_env', 'candidate_env'):
        q.need(isinstance(plan[key], dict) and set(plan[key]) == set(CONTROLS) and
               all(type(v) is str and v in ('0', '1') for v in plan[key].values()), 'explicit literal runtime controls required')
    if plan['mode'] == 'split':
        q.need(plan['reference_env'] == plan['candidate_env'], 'split experiment cannot change kernel controls')
    else:
        q.need(plan['reference_env'] != plan['candidate_env'], 'same-split experiment needs a declared policy difference')
    return [{'name': name, 'split': c.NEW_SPLIT if plan['mode'] == 'split' and name.startswith('CANDIDATE') else c.OLD_SPLIT,
             'canonical': name.endswith('CANONICAL'),
             'controls': dict(plan['candidate_env'] if name.startswith('CANDIDATE') else plan['reference_env'])}
            for name in ARMS]


def resolve(cfg, arm):
    args = cfg['args']
    q.need(isinstance(args, list) and all(isinstance(v, str) for v in args), 'native argument strings required')
    options = [v for v in args if v.startswith('--')]
    q.need(len(options) == len(set(options)) and all('=' not in v for v in options), 'duplicate or inline native option')
    for key, value in {'--prompt-cache': '0', '--prefill-pipe': '512', '--max-context': '350000',
                       '--kv': 'int8', '--prefill': '4096', '--spec': '4', '--adapt-every': '0',
                       '--pipeline-windows': '0', '--layer-split': c.OLD_SPLIT}.items():
        one_arg(args, key, value)
    q.need('--serve' not in args and '--batch' not in args and '--loop-adapter' not in args,
           'unexpected alternate serving path')
    if '--split-device' in args:
        one_arg(args, '--split-device', '1,2,3')
    one_arg(args, '--mtp')
    q.need('--lookup-chain' not in args, 'lookup-chain counters are outside this contract')
    env = dict(cfg['env'])
    q.clean_environment(env)
    q.need(all(isinstance(k, str) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', k) and
               isinstance(v, (str, int, float)) and '\x00' not in str(v) and '\n' not in str(v)
               for k, v in env.items()), 'invalid native environment')
    q.need(not env.get('STRATA_LOOP_LAB'), 'LOOP is outside canonical scope')
    env = {k: str(v) for k, v in env.items()}
    env.update(arm['controls'])
    env.update(q.STATE_ENV)
    env['ROCR_VISIBLE_DEVICES'] = '0,1,2,3'
    if arm['canonical']:
        env[FULL] = '1'
    result = q.set_args(args, {**q.CACHE_ARGS, '--layer-split': arm['split']})
    return env, result


def bind_inputs(a):
    """CPU-only preflight. All bindings are explicit and checked again before PASS."""
    q.need(q.OWNER == c.OWNER and q.COMMITTED == c.COMMITTED and q.RAW_OWNER == c.RAW_OWNER and q.RAW_STATE == c.RAW_STATE,
           'legacy state contract changed; review the adapter')
    paths = {key: Path(getattr(a, key)).resolve() for key in ('config', 'render_config', 'fixtures', 'agentops', 'plan', 'binary', 'build_receipt')}
    for key, path in paths.items():
        q.need(path.is_file(), 'missing pinned input: ' + key)
        expected = getattr(a, key + '_sha256')
        q.need(re.fullmatch('[0-9a-f]{64}', expected) and q.sha(path) == expected, 'input identity changed: ' + key)
    q.need(re.fullmatch('[0-9a-f]{40}', a.source_commit), 'full runtime source commit required')
    build = json.loads(paths['build_receipt'].read_text())
    q.need(build.get('status') == 'RUNTIME_BUILD_PASS' and build.get('source_commit') == a.source_commit and
           re.fullmatch('[0-9a-f]{40}', build.get('source_tree', '')) and
           re.fullmatch('[0-9a-f]{64}', build.get('source_archive_sha256', '')) and
           type(build.get('verified_source_files')) is int and build['verified_source_files'] > 0,
           'runtime build receipt does not bind the source archive')
    q.need(build.get('elfs', {}).get(a.elf_key) == {'bytes': paths['binary'].stat().st_size, 'sha256': a.binary_sha256},
           'runtime build receipt does not bind this ELF')
    cfg = json.loads(paths['config'].read_text())
    render_cfg = json.loads(paths['render_config'].read_text())
    fixture = json.loads(paths['fixtures'].read_text())
    bundle = json.loads(paths['agentops'].read_text())
    plan = json.loads(paths['plan'].read_text())
    arms = plan_arms(plan)
    # The frozen AgentOps IDs were rendered under a separately bound historical
    # profile. Only native executable/args/env/log may differ; renderer fields
    # must remain exactly identical, including absent fields.
    renderer = lambda value: {k: v for k, v in value.items() if k not in ('exe', 'args', 'env', 'log')}
    q.need(renderer(cfg) == renderer(render_cfg), 'renderer-affecting configuration changed')
    q.need(bundle['manifest']['config_sha256'] == a.render_config_sha256, 'AgentOps render config binding changed')
    q.need(bundle['manifest']['renderer_files'] == {p: q.sha(ROOT / p) for p in q.SOURCE_FILES},
           'AgentOps renderer source changed')
    for n in set(plan['cold']) | {256, 2048, 65536}:
        record = fixture[str(n)]
        q.need(len(record['ids']) == n and c.ids_sha(record['ids']) == record.get('sha256', record.get('input_sha256')),
               'frozen cold token IDs changed')
    cases = {row['id']: row for row in bundle['cases']}
    q.need(len(cases) == len(bundle['cases']), 'duplicate frozen AgentOps identity')
    chosen = []
    for case in plan['agentops']:
        q.need(case in cases, 'unknown AgentOps selection')
        row = cases[case]
        q.need(len(row['ids']) >= 2 and c.ids_sha(row['ids']) == row.get('input_sha256', row.get('sha256')),
               'frozen AgentOps token IDs changed')
        chosen.append(row)
    groups = {}
    for row in chosen:
        groups.setdefault(row['id'].split('/')[0], []).append(row)
    q.need(len(groups) >= 2 and all(len(rows) >= 2 for rows in groups.values()),
           'append and park gates need at least two requests for each of two actual tasks')
    # Keep the frozen bundle's per-task order; no re-tokenization or synthetic filler.
    ordered = [row['id'] for row in bundle['cases'] if row['id'] in plan['agentops']]
    q.need(ordered == plan['agentops'], 'AgentOps request history/order changed')
    resolved = {arm['name']: resolve(cfg, arm) for arm in arms}
    mounts = [Path(v).absolute() for v in a.mount]
    q.need(mounts and len(set(mounts)) == len(mounts) and
           all(p.is_dir() and str(p) != '/' and ':' not in str(p) for p in mounts), 'explicit unique read-only model mounts required')
    out = Path(a.out).absolute()
    q.need(':' not in str(out) and not out.exists(), 'fresh output path required')
    for p in mounts:
        q.need(out != p and not out.is_relative_to(p), 'evidence output must not be inside a model mount')
    tools = {str(p.relative_to(ROOT)): q.sha(p) for p in (Path(__file__), Path(c.__file__), Path(q.__file__))}
    identity = {'schema': SCHEMA, 'source_commit': a.source_commit, 'source_tree': build['source_tree'],
                'elf_sha256': a.binary_sha256, 'elf_key': a.elf_key, 'build_receipt_sha256': a.build_receipt_sha256,
                'inputs': {k: {'path': str(p), 'sha256': getattr(a, k + '_sha256')} for k, p in paths.items()},
                'tools': tools, 'plan': plan, 'arms': arms, 'image': q.IMAGE,
                'model_mounts_read_only': list(map(str, mounts)), 'cache_overrides': q.CACHE_ARGS,
                'per_request_pipe': None, 'clean_performance_claim': False, 'production_promoted': False}
    return {'paths': paths, 'cfg': cfg, 'fixture': fixture, 'chosen': chosen, 'plan': plan,
            'arms': arms, 'resolved': resolved, 'mounts': mounts, 'out': out, 'identity': identity}


def recheck(bound):
    for key, value in bound['identity']['inputs'].items():
        q.need(q.sha(value['path']) == value['sha256'], 'pinned input changed during qualification: ' + key)
    for rel, expected in bound['identity']['tools'].items():
        q.need(q.sha(ROOT / rel) == expected, 'driver source changed during qualification: ' + rel)


class Native(q.Native):
    def ready_declared(self, split, timeout=300):
        until = time.monotonic() + timeout
        ready = False
        primary = primary_filled = None
        caches = {}
        expected = c.owner_map(split)
        while True:
            _, raw = self.take(until)
            line = raw.rstrip('\r\n')
            q.need(not line.startswith(('ERR', 'FATAL')), 'native startup failed: ' + line)
            if line.startswith('INFO '):
                self.info.update(q.fields(line))
            if line.startswith('READY '):
                q.need(not ready and line.split()[1:3] == ['350000', 'stop'], 'READY capacity/STOP binding changed')
                ready = True
            match = STAGE_CACHE_RE.fullmatch(line)
            if match:
                owner, lo, hi, slots, filled, pairs = map(int, match.groups())
                wanted = expected[owner]
                lb, le = map(int, wanted['layers'].split(':'))
                q.need(owner not in caches and (lo, hi) == (lb, le - 1) and slots == filled == pairs == (le - lb) * 256,
                       'actual stage expert coverage differs from declared full-resident partition')
                caches[owner] = {'owner': owner, 'layers': wanted['layers'], 'slots': slots, 'filled_pairs': filled}
            primary_match = PRIMARY_CACHE_RE.match(line)
            if primary_match:
                q.need(primary is None and primary_match[1] == '2560', 'primary cache allocation changed')
                primary = 2560
            fill_match = PRIMARY_FILL_RE.fullmatch(line)
            if fill_match:
                q.need(primary_filled is None and fill_match.groups() == ('2560', '2560'), 'primary expert prefill incomplete')
                primary_filled = 2560
            if ready and primary == primary_filled == 2560 and set(caches) == {1, 2, 3}:
                break
        for key, value in {'context': '350000', 'kv': 'int8', 'expert_slots': '10240', 'prefill_stages': '4',
                           'prefill_cap': '4096', 'prefill_pipe': '512', 'expert_slots_primary': '2560',
                           'spec': '4', 'lookup': '0', 'kv_resident': '0'}.items():
            q.need(self.info.get(key) == value, 'resolved INFO differs: ' + key)
        q.need(float(self.info.get('pcie_frac', -1)) == 0, 'PCIe offload policy changed')
        return {'primary_slots': primary, 'primary_filled_pairs': primary_filled, 'stages': [caches[i] for i in (1, 2, 3)]}

    def declared_request(self, ids, cap, ckpt, case, arm, timeout=420, stop=None):
        started = time.monotonic_ns()
        self.send(q.native_request_line(ids, cap, ckpt, None))
        until = time.monotonic() + timeout
        row = c.receive(lambda: self.take(until), self.send, ids, cap, case, arm['split'], arm['canonical'], stop, started)
        # The original map gate remains additional evidence on original-map
        # arms. The new map has its own strict declared validator; nothing in
        # qualify.py is replaced, disabled, monkeypatched or passed state=False.
        if arm['split'] == c.OLD_SPLIT:
            q.check_states(row, True)
        return row


def workload(native, bound, arm, armout, reference_inputs=None):
    plan, fixture, chosen = bound['plan'], bound['fixture'], bound['chosen']
    rows, inputs, checks = [], {}, {}
    def gen(case, ids, cap=32, ckpt=0, stop=None, cold=False):
        digest = c.ids_sha(ids)
        if reference_inputs is not None:
            q.need(reference_inputs.get(case) == digest, 'derived input/history differs before GEN: ' + case)
        q.need(case not in inputs, 'duplicate workload case')
        inputs[case] = digest
        with (armout / 'inputs.private.jsonl').open('a') as stream:
            stream.write(json.dumps({'case': case, 'ids': ids, 'input_sha256': digest}, separators=(',', ':')) + '\n')
        row = native.declared_request(ids, cap, ckpt, case, arm, stop=stop)
        q.need(not cold or row['reused'] == 0, 'cold/reset request reused state: ' + case)
        rows.append(row)
        with (armout / 'requests.private.jsonl').open('a') as stream:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
        print(json.dumps({'arm': arm['name'], 'case': case, 'generated': row['generated'],
                          'finish': row['finish'], 'scope': 'DIAGNOSTIC_STATE_ONLY'}), flush=True)
        return row
    for n in plan['cold']:
        gen('cold/' + str(n), fixture[str(n)]['ids'], cap=plan['cap'], cold=True)
    seen = set()
    for record in chosen:
        task = record['id'].split('/')[0]
        row = gen('agentops/' + record['id'], record['ids'], cap=plan['agentops_cap'], ckpt=1)
        q.need(task not in seen or row['reused'] > 0, 'actual AgentOps append did not reuse')
        seen.add(task)
    base = chosen[0]['ids']
    other = next(row['ids'] for row in chosen if row['id'].split('/')[0] != chosen[0]['id'].split('/')[0])
    seed = gen('park/seed', base, ckpt=1)
    append_ids = base + seed['tokens']
    append = gen('park/live-append', append_ids, ckpt=1)
    q.need(append['reused'] == len(append_ids) - 1 and append['read_n'] == 1, 'live continuation not reused')
    checks['disk_refusals'] = [native.refusal(op, '/evidence/unsupported-save.s2s') for op in ('SAVE', 'RESTORE')]
    q.need(not (armout / 'unsupported-save.s2s').exists(), 'refused SAVE created a file')
    detour = gen('park/detour', other, cap=16, ckpt=1)
    remount_ids = append_ids + append['tokens']
    remount = gen('park/remount', remount_ids, cap=16, ckpt=1)
    q.need(remount['reused'] == len(remount_ids) - 1 and remount['read_n'] == 1, 'park restore lost prefix')
    q.need(any('conversation cache: parked ' in x for x in detour['events']), 'park operation not observed')
    q.need(any('conversation cache: restored ' in x for x in remount['events']), 'restore operation not observed')
    checks['park_restore'] = c.snapshot_readbacks(remount, arm['split'])
    reset_ids = fixture['256']['ids']
    reset = gen('reset/control', reset_ids, cap=64, cold=True)
    follow_ids = reset_ids + reset['tokens']
    follow = gen('follow/control', follow_ids, cap=32, cold=True)
    decode_ids = fixture['2048']['ids']
    decode_control = gen('stop/decode-control', decode_ids, cap=64, cold=True)
    stopped = gen('stop/decode', decode_ids, cap=4096, stop='decode', cold=True)
    n = min(len(decode_control['tokens']), len(stopped['tokens']))
    q.need(stopped['tokens'][:n] == decode_control['tokens'][:n], 'STOP changed control output prefix')
    for phase in ('decode', 'prefill'):
        if phase == 'prefill':
            gen('stop/prefill', fixture['65536']['ids'], cap=64, stop='prefill', cold=True)
        after = gen('reset/after-' + phase, reset_ids, cap=64, cold=True)
        after_follow = gen('follow/after-' + phase, follow_ids, cap=32, cold=True)
        checks['reset_after_' + phase] = c.compare_reset_recovery(reset, after)
        checks['follow_after_' + phase] = c.compare_reset_recovery(follow, after_follow)
    accepted, offered = sum(r['accept'] for r in rows), sum(r['offered'] for r in rows)
    q.need(0 < accepted < offered, 'accepted/rejected MTP trajectory coverage missing')
    checks['mtp_coverage'] = {'accepted': accepted, 'offered': offered}
    return rows, inputs, checks


def matrix_comparisons(results, arms):
    q.need(tuple(results) == ARMS, 'complete ordered four-arm matrix required')
    q.need(tuple(arm['name'] for arm in arms) == ARMS, 'declared matrix order differs')
    for wanted in arms:
        actual = results[wanted['name']]
        q.need(actual['arm'] == wanted and actual['status'] == 'ARM_COMPLETE_PROCESS_EXIT_ZERO' and
               type(actual['process_exit']) is int and actual['process_exit'] == 0, 'unclosed or misbound matrix arm')
        q.need(len({row['case'] for row in actual['rows']}) == len(actual['rows']), 'duplicate matrix request')
        q.need(all(row['declared_split'] == wanted['split'] and row['canonical_enabled'] is wanted['canonical']
                   for row in actual['rows']), 'row state scope differs from its declared arm')
    records = {name: {row['case']: row for row in arm['rows']} for name, arm in results.items()}
    coverage = list(records[ARMS[0]])
    q.need(all(list(rows) == coverage for rows in records.values()), 'matched request history differs')
    comparisons = {}
    for label, left, right, canonical in (
        ('reference_observer_neutrality', ARMS[0], ARMS[1], False),
        ('candidate_observer_neutrality', ARMS[2], ARMS[3], False),
        ('canonical_logical_state', ARMS[1], ARMS[3], True)):
        comparisons[label] = c.compare_histories(results[left]['rows'], results[right]['rows'], canonical)
        deterministic = [entry for entry in comparisons[label] if entry['case'] not in c.STOP_CASES]
        q.need(deterministic and all(entry['logical_state_compared'] for entry in deterministic),
               'incomplete deterministic logical coverage')
        q.need('stop/decode' in coverage, 'complete lifecycle history missing')
        before_stop = comparisons[label][:coverage.index('stop/decode')]
        q.need(len(before_stop) >= 14 and all(entry['raw_mtp_compared'] and entry['raw_history'] == 'matched'
                                            for entry in before_stop),
               'incomplete strict pre-STOP raw MTP history coverage')
        q.need(all(next(x for x in comparisons[label] if x['case'] == 'cold/' + str(n))['logical_state_compared']
                   for n in (32768, 65536)), 'long cold exact state missing')
    return comparisons


def run(a):
    bound = bind_inputs(a)
    name = os.environ.get('QWEN4_LAB_NAME')
    q.need(name and re.fullmatch(r'qwen4-prefill-frontier-[0-9]+', name), 'admitted outer lease name required')
    out = bound['out']
    out.mkdir(mode=0o700)
    dump(out / 'identity.private.json', bound['identity'])
    results, reference_inputs = {}, None
    try:
        for arm in bound['arms']:
            recheck(bound)
            armout = out / arm['name']; armout.mkdir(mode=0o700)
            env, args = bound['resolved'][arm['name']]
            owner = uuid.uuid4().hex
            cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
                   '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
                   '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri', '--group-add=video',
                   '--ipc=host', '--ulimit', 'memlock=-1:-1', '-v', str(bound['paths']['binary']) + ':/qualified-strata:ro',
                   '-v', str(armout) + ':/evidence:rw']
            for mount in bound['mounts']:
                cmd += ['-v', str(mount) + ':' + str(mount) + ':ro']
            for key, value in sorted(env.items()):
                cmd += ['-e', key + '=' + value]
            cmd += ['--entrypoint', '/qualified-strata', q.IMAGE, '--serve', *args]
            dump(armout / 'resolved.private.json', {'arm': arm, 'env': env, 'args': args, 'command': cmd,
                'source_commit': a.source_commit, 'elf_sha256': a.binary_sha256, 'identity_sha256': q.sha(out / 'identity.private.json')})
            native = Native(cmd, name, owner, armout / 'native.private.log', 3600)
            ok = False
            try:
                cache = native.ready_declared(arm['split'])
                rows, inputs, checks = workload(native, bound, arm, armout, reference_inputs)
                if arm['name'].endswith('CANONICAL'):
                    old = results[arm['name'].replace('CANONICAL', 'LEGACY')]['rows']
                    q.need(len(old) == len(rows), 'observer neutrality coverage differs')
                    c.compare_histories(old, rows)
                if arm['name'] == ARMS[-1]:
                    c.compare_histories(results['REFERENCE_CANONICAL']['rows'], rows, require_canonical=True)
                ok = True
            finally:
                native.close(ok)  # Shared owned-container cleanup and zero-exit gate remain intact.
            recheck(bound)
            if reference_inputs is None:
                reference_inputs = inputs
            q.need(inputs == reference_inputs, 'matched input sequence differs')
            completed = {'arm': arm, 'status': 'ARM_COMPLETE_PROCESS_EXIT_ZERO', 'process_exit': native.p.returncode,
                         'info': native.info, 'cache': cache, 'rows': rows, 'checks': checks,
                         'artifacts': {f: q.sha(armout / f) for f in
                            ('native.private.log', 'inputs.private.jsonl', 'requests.private.jsonl', 'resolved.private.json')}}
            dump(armout / 'completed.private.json', completed)
            results[arm['name']] = completed
        comparisons = matrix_comparisons(results, bound['arms'])
        recheck(bound)
        summary = {'status': 'CANONICAL_LOGICAL_STATE_PASS', 'schema': SCHEMA,
                   'identity_sha256': q.sha(out / 'identity.private.json'),
                   'completed': {name: q.sha(out / name / 'completed.private.json') for name in results},
                   'comparisons': comparisons, 'clean_performance_claim': False, 'production_promoted': False,
                   'canonical_qsa_per_layer_claim': False, 'complete_physical_state_claim': False, 'runtime_dispatch_claim': False,
                   'qsa_logical_sets': c.qsa_sets(c.OLD_SPLIT), 'final_logical_case': 'follow/after-prefill'}
        dump(out / 'summary.private.json', summary)
        print('CANONICAL_LOGICAL_STATE_PASS', flush=True)
    except BaseException as error:
        dump(out / 'failure.private.json', {'status': 'FAILED', 'completed_arms': list(results),
             'reason': str(error), 'clean_performance_claim': False, 'production_promoted': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run'))
    for key in ('config', 'render-config', 'fixtures', 'agentops', 'plan', 'binary', 'build-receipt'):
        parser.add_argument('--' + key, required=True)
        parser.add_argument('--' + key + '-sha256', required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--elf-key', required=True)
    parser.add_argument('--mount', action='append', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'check':
        value = bind_inputs(args)
        print(json.dumps({'status': 'CPU_PREFLIGHT_PASS_NOT_DEVICE_QUALIFIED', 'source_commit': args.source_commit,
                          'elf_sha256': args.binary_sha256, 'arms': value['arms'], 'mode': value['plan']['mode']}))
    else:
        run(args)


if __name__ == '__main__':
    main()
