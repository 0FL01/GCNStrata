#!/usr/bin/env python3
"""Own-target state gates at real cache-enabled AgentOps prefill boundaries.

This diagnostic consumes existing binaries and a separately pinned serving
policy. It never builds, chooses a deployment, stops production, or acquires a
lease. Execution requires the two exclusive locks inherited from the sole
campaign worker. The frozen cold qualification files remain independent.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import sys
import uuid

SCHEMA = 'qwen4.warm-cache-native-state.v1'
DIRECT_SCHEMA = 'qwen4.warm-cache-native-state.v2'
POLICY = {'--prompt-cache': 6, '--prompt-cache-every': 16384,
          '--conversation-cache-mib': 0}
TURN = 248045
VOCAB = 248320


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(row):
    path = Path(row['path'])
    need(path.is_absolute() and path.resolve() == path and path.is_file(), 'Canonical pinned file required')
    need(re.fullmatch('[0-9a-f]{64}', row['sha256']) and sha(path) == row['sha256'],
         'Pinned input changed: ' + str(path))
    return path


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def patched_cache_config(cold):
    """The approved serving transition; no numerical or other runtime changes."""
    warm = copy.deepcopy(cold)
    args = list(warm['args'])
    need(args.count('--prompt-cache') == 1 and args[args.index('--prompt-cache') + 1] == '0',
         'Expected explicitly cold source profile')
    for key, value in POLICY.items():
        need(args.count(key) <= 1, 'Duplicate cache setting: ' + key)
        if key in args:
            args[args.index(key) + 1] = str(value)
        else:
            args.extend((key, str(value)))
    need('--prompt-cache-root' not in args, 'Use the native root default of 2048')
    warm['args'] = args
    # This is deployment metadata, not a native arithmetic control.
    warm['cache_profile'] = 'production'
    return warm


def token_ids(row):
    raw = pin(row).read_bytes()
    need(len(raw) % 4 == 0, 'Token fixture is not little-endian uint32')
    ids = list(struct.unpack('<' + str(len(raw) // 4) + 'I', raw))
    need(len(ids) == row['tokens'] and all(0 <= x < VOCAB for x in ids), 'Token fixture shape/range changed')
    return ids


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def last_turn(ids):
    return max(i for i, value in enumerate(ids) if value == TURN)


def edited_tail(ids):
    # A single ordinary token inside the actual first long tool result, before
    # its latest turn checkpoint. A periodic checkpoint must remain compatible.
    at = len(ids) - 2048
    while ids[at] >= 248000:
        at -= 1
    need(32768 < at < last_turn(ids) and at > 16384, 'Long tool-tail edit position unavailable')
    result = list(ids)
    result[at] = (result[at] + 1) % 248000
    need(lcp(ids, result) == at, 'Controlled tool-tail edit is not exact')
    return result, at


def direct_policy(plan):
    path = Path(__file__).resolve().parents[1] / 'qwen4_frontier/native_text_policy.py'
    pin({'path': str(path), 'sha256': plan['support_files'].get(str(path), '')})
    spec = importlib.util.spec_from_file_location('warm_native_text_contract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numerical_implementation(Q, plan, env):
    """Every declared new target must execute its complete resident-bank gate."""
    if plan['schema'] == DIRECT_SCHEMA:
        policy = direct_policy(plan)
        expected = policy.profile(env, plan['profile']['numerical_profile'])['implementation']
        if expected is not None:
            need(Q.numerical_policy.resolved_implementation(env) == expected,
                 'Numerical bank dispatcher differs from the declared warm target')
        return expected
    return Q.numerical_policy.resolved_implementation(env) if plan['profile']['numerical_profile'] == 'qsa-output' else None


def runtime_witness(Q, log, implementation):
    # Expert-bank profiles have no additional dense/router consumer observer.
    # Their full payload readback and own target state remain mandatory.
    N = Q.numerical_policy
    if implementation in (N.QSA_OUTPUT_IMPL, N.GDN_QKV_IMPL, N.PHASE_ROUTER_IMPL, 'router-f32', *N.BODY_IMPLEMENTATIONS.values()):
        return N.runtime_witness(log, implementation)
    return None


def support(plan):
    need(plan['schema'] in (SCHEMA, DIRECT_SCHEMA) and plan['production_actions'] is False, 'Warm state plan schema/scope')
    need(plan['cache_policy'] == dict(POLICY, native_prompt_cache_root_default=2048,
                                      parking_enabled=False), 'Warm serving policy differs')
    for path, digest in plan['support_files'].items():
        pin({'path': path, 'sha256': digest})
    source = pin(plan['support_driver'])
    need(plan['support_files'].get(str(source)) == plan['support_driver']['sha256'], 'Support driver outside closure')
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location('warm_state_frozen_support', source)
    Q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Q)
    need(plan['image'] == Q.q.IMAGE, 'Qualified runtime image differs')
    for row in plan['dependencies']:
        pin(row)
    warm = json.loads(pin(plan['profile']['warm_config']).read_text())
    p = plan['profile']
    need(re.fullmatch('[0-9a-f]{40}', p['source_commit']), 'Full source commit required')
    binary = pin(p['binary'])
    if plan['schema'] == DIRECT_SCHEMA:
        need('cold_config' not in p, 'Direct production qualification does not synthesize a cold profile')
        args, env = direct_policy(plan).serving_config(warm, p['numerical_profile'])
    else:
        cold = json.loads(pin(p['cold_config']).read_text())
        need(warm == patched_cache_config(cold), 'Warm config changed beyond explicit cache policy')
        args, env = Q.c.resolve(cold, 8, 0, 'dflash2', 'clean', [])
        args = Q.q.set_args(args, POLICY)
    need(args == warm['args'], 'Actual native arguments differ from pinned warm config')
    need(env == dict(warm['env'], ROCR_VISIBLE_DEVICES='0,1,2,3'), 'Actual native environment differs from warm config')
    for key in ('STRATA_DFLASH2_RECORD', 'STRATA_DFLASH2_REPLAY', 'STRATA_STATE_HASH', 'STRATA_TRACE'):
        need(key not in env, 'Warm source configuration contains a diagnostic control')
    inputs = [token_ids(row) for row in plan['inputs']]
    need(len(inputs) >= 7 and 40000 <= len(inputs[0]) <= 80000, 'Actual long OpenCode input series required')
    need(all(lcp(a, b) == len(a) < len(b) for a, b in zip(inputs, inputs[1:])), 'Captured tool inputs are not append-only')
    edited_tail(inputs[0])
    mounts = [str(Path(x).resolve(strict=True)) for x in plan['mounts']]
    need(all(Path(x).is_dir() for x in mounts), 'Explicit model mount missing')
    return Q, str(binary), args, env, inputs, mounts


def compare_state(Q, a, b):
    """Same own target/frontier, independent of how much prefill was reused."""
    for key in ('input_sha256', 'tokens', 'finish', 'prompt', 'generated'):
        need(a[key] == b[key], a['case'] + ': own-target mismatch in ' + key)
    need(Q.q.committed(a) == Q.q.committed(b), a['case'] + ': own committed state differs')
    need(Q.full_gdn_state.compare(a, b), a['case'] + ': full recurrent state missing')
    return {'output_ids_equal': True, 'committed_state_equal': True,
            'full_gdn_state_equal': True, 'raw_drafter_state_equality_claim': False}


def run(a):
    plan_path = pin({'path': a.plan, 'sha256': a.plan_sha256})
    plan = json.loads(plan_path.read_text())
    Q, binary, args, env, inputs, mounts = support(plan)
    Q.q.clean_environment(os.environ)
    need('STRATA_SPEC_DEPTH' not in os.environ, 'Remove ambient depth observer')
    if a.check_only:
        print(json.dumps({'status': 'WARM_STATE_CPU_ADMISSION_PASS', 'plan_sha256': a.plan_sha256,
                          'input_tokens': [len(x) for x in inputs], 'gpu_execution': False}, sort_keys=True))
        return
    Q.inherited_locks(plan['locks'])
    name = os.environ.get('QWEN4_LAB_NAME', '')
    need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Sole admitted campaign lease required')
    out = Path(a.out).absolute()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = {'schema': plan['schema'], 'plan_sha256': a.plan_sha256, 'plan': plan,
                'driver_sha256': sha(__file__), 'clean_performance_claim': False,
                'own_target_equality_required': True, 'old_target_equality_claim': False,
                'quality_qualified': False, 'http_qualified': False,
                'reset_mechanism': 'QUIT and a fresh native process with the same pinned profile',
                'checkpoint_zero_is_reset': False}
    dump(out / 'identity.private.json', identity)
    summary = {'status': 'RUNNING', 'identity': identity, 'arms': []}
    dump(out / 'summary.private.json', summary)
    references, candidate_rows = {}, {}
    edited, edit_at = edited_tail(inputs[0])

    class ObservedNative(Q.FullGdnNative):
        def request(self, ids, cap, ckpt, pipe, case, state_mode, timeout=240, stop=None):
            started = Q.q.time.monotonic_ns()
            self.send(Q.q.native_request_line(ids, cap, ckpt, pipe))
            until = Q.q.time.monotonic() + timeout
            observer, trace = Q.full_gdn_state.Observer(), []
            def take():
                item = self.take(until)
                observer.feed(item[1])
                if any(mark in item[1] for mark in ('strata trace:', 'strata DFlash2:', 'PP4_SNAPSHOT_VERIFY')):
                    trace.append(item[1].rstrip('\r\n'))
                return item
            row = observer.finish(Q.q.receive(take, self.send, ids, cap, case, state_mode, stop, started))
            row['native_trace'] = trace
            row['input_turn_positions'] = [i for i, token in enumerate(ids) if token == TURN]
            return row

    try:
        for arm in ('t1', 'dflash', 'fresh-replay', 'forced-reject'):
            armout = out / arm
            armout.mkdir(mode=0o700)
            resolved_args, resolved_env, extra = list(args), dict(env), []
            resolved_env.update(Q.STATE_ENV, STRATA_STATE_HASH_GDN_FULL='1', STRATA_TRACE='1')
            if arm == 't1':
                resolved_args = Q.q.set_args(Q.remove_args(resolved_args, ('--mtp', '--mtp-window')), {'--spec': 2})
                for key in Q.MTP_ENV:
                    resolved_env.pop(key, None)
                resolved_env = Q.kernel_policy.state_reference_environment(resolved_env)
            elif arm == 'forced-reject':
                resolved_env = Q.kernel_policy.forced_reject_environment(resolved_env)
                base = references['actual/tool-0']
                append_ids = inputs[0] + base['tokens']
                payload = Q.rejection_payload(inputs[0], base['tokens'])
                payload += Q.rejection_payload(append_ids, references['own/live-append']['tokens'])
                replay = armout / 'forced-reject.bin'
                replay.write_bytes(payload)
                resolved_env.update(STRATA_DFLASH2_T='8', STRATA_DFLASH2_REPLAY='/forced-reject.bin')
                extra.append((str(replay), '/forced-reject.bin'))
            owner = uuid.uuid4().hex
            cmd = Q.command(name, owner, plan['image'], binary, resolved_args, resolved_env, mounts, extra)
            dump(armout / 'resolved.private.json', {'args': resolved_args, 'env': resolved_env,
                  'cmd': cmd, 'profile': plan['profile'], 'cache_policy_unchanged': True,
                  'proposal_replay_bypasses_drafter_ask': arm == 'forced-reject'})
            native, complete, rows, checks = None, False, {}, {}
            try:
                native = ObservedNative(cmd, name, owner, armout / 'native.private.log', a.arm_timeout)
                startup_deadline = min(native.end, Q.q.time.monotonic() + a.startup_timeout)
                native.ready(a.startup_timeout)
                need(native.info.get('spec') == ('2' if arm == 't1' else '8'), 'Actual verifier width differs')
                dot = numerical_implementation(Q, plan, resolved_env)
                if dot is not None:
                    checks['numerical_resident_banks'] = Q.numerical_bank_startup(
                        native, armout / 'native.private.log', dot, startup_deadline)
                dump(armout / 'info.private.json', native.info)

                def gen(case, ids, cap=64, stop=None):
                    row = native.request(ids, cap, 1, None, case, True, a.request_timeout, stop)
                    rows[case] = row
                    with (armout / 'requests.private.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, sort_keys=True) + '\n')
                    if arm == 't1':
                        need(row['accept'] == row['offered'] == 0, 'Actual T1 reference offered draft tokens')
                    elif case in references:
                        if stop:
                            checks[case] = Q.compare_target(references[case], row, cancelled=True)
                        elif case.startswith('recover/'):
                            checks[case] = compare_state(Q, references[case], row)
                        else:
                            checks[case] = Q.compare_target(references[case], row)
                    if arm == 'fresh-replay' and case in candidate_rows and not stop:
                        checks['fresh-replay/' + case] = compare_state(Q, candidate_rows[case], row)
                    print(json.dumps({'arm': arm, 'case': case, 'reused': row['reused'], 'read': row['read_n'],
                                      'generated': row['generated'], 'pp_ms': row['pp_ms'], 'tg_ms': row['tg_ms']}, sort_keys=True), flush=True)
                    return row

                seed = gen('actual/tool-0', inputs[0])
                need(seed['reused'] == 0, 'Fresh process did not start cold')
                own_ids = inputs[0] + seed['tokens']
                live = gen('own/live-append', own_ids)
                need(live['reused'] == len(own_ids) - 1 and live['read_n'] == 1,
                     'Own live append did not reuse the complete committed prefix')
                if arm == 'forced-reject':
                    for row in (seed, live):
                        need(row['accept'] == 0 and row['offered'] == 7 * (row['generated'] - 1),
                             'Forced B8 rejection coverage missing at cold or warm boundary')
                    checks['forced_rollback'] = {'cold_rejected_windows': seed['generated'] - 1,
                        'warm_rejected_windows': live['generated'] - 1, 'payload_sha256': sha(replay),
                        'drafter_ask_arithmetic_tested': False}
                else:
                    for index, ids in enumerate(inputs[1:6], 1):
                        row = gen('actual/tool-' + str(index), ids)
                        stable = last_turn(inputs[index - 1])
                        need(row['reused'] >= stable, 'Actual appended tool turn lost its stable checkpoint')
                    fallback = gen('periodic/edited-tool-tail', edited)
                    need(16384 <= fallback['reused'] <= edit_at and
                         fallback['reused'] not in fallback['input_turn_positions'],
                         'Edited tool tail did not select a compatible periodic checkpoint')
                    checks['periodic_fallback'] = {'edit_at': edit_at, 'input_lcp': edit_at,
                        'selected_checkpoint_inferred_from_resume': fallback['reused'],
                        'direct_checkpoint_decision_observer': None,
                        'outside_all_turn_boundaries': True, 'forced_reuse': False}
                    appended_edit = edited + fallback['tokens']
                    edited_live = gen('own/edited-live-append', appended_edit)
                    need(edited_live['reused'] == len(appended_edit) - 1 and edited_live['read_n'] == 1,
                         'Edited conversation cannot continue from its own target state')
                    cancelled = gen('stop/decode', edited, cap=4096, stop='decode')
                    count = min(len(cancelled['tokens']), len(fallback['tokens']))
                    need(cancelled['tokens'][:count] == fallback['tokens'][:count], 'STOP changed own output prefix')
                    recovery = gen('recover/decode', edited)
                    checks['own_recover_decode'] = compare_state(Q, fallback, recovery)
                    gen('stop/prefill', inputs[-1], stop='prefill')
                    recovery = gen('recover/prefill', edited)
                    checks['own_recover_prefill'] = compare_state(Q, fallback, recovery)
                    if arm != 't1':
                        accepted = sum(row['accept'] for row in rows.values())
                        offered = sum(row['offered'] for row in rows.values())
                        need(0 < accepted < offered, 'Real DFlash2 accepted and rejected proposals not covered')
                        checks['real_draft_coverage'] = {'accepted': accepted, 'offered': offered}
                if dot is not None:
                    witness = runtime_witness(Q, (armout / 'native.private.log').read_text(), dot)
                    if witness is not None:
                        checks['numerical_runtime_witness'] = witness
                complete = True
            finally:
                dump(armout / 'result.private.json', {'complete': complete, 'rows': rows, 'checks': checks})
                if native is not None:
                    native.close(complete)
            if arm == 't1':
                references = rows
            elif arm == 'dflash':
                candidate_rows = rows
            need(sha(binary) == plan['profile']['binary']['sha256'], 'Existing ELF changed during warm gate')
            summary['arms'].append({'arm': arm, 'rows': rows, 'checks': checks})
            dump(out / 'summary.private.json', summary)
        summary.update(status='WARM_OWN_TARGET_STATE_AND_ROLLBACK_PASS', production_selected=False,
            live_task_quality_qualified=False, clean_performance_claim=False, drafter_hot_taps_restored=False,
            hot_scope='Target state exact at actual warm prefill boundaries; DFlash2 resets and rebuilds available taps',
            fresh_process_reset_replay_equal=True, parking_tested=False)
    except Exception as error:
        summary.update(status='FAIL', error=repr(error))
        raise
    finally:
        dump(out / 'summary.private.json', summary)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--startup-timeout', type=float, default=240)
    parser.add_argument('--request-timeout', type=float, default=300)
    parser.add_argument('--arm-timeout', type=float, default=420)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
