#!/usr/bin/env python3
"""Owner-leased target-state, STOP, hot-cache and long-context speculative gates.

The plan pins both actual profiles, ELF files and input fixtures. State mode
adds declared cache/observer controls and a fixed-B8 all-reject replay; it is
diagnostic. Performance/capacity modes retain the supplied clean configurations.
"""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import uuid
import candidate_driver as c
import full_gdn_state

p, q, HERE = c.p, c.q, Path(__file__).resolve().parent
policy = c.module('qualification_spec_policy', HERE.parent / 'qwen4_frontier' / 'agentops_spec_policy.py')
kernel_policy = c.module('qualification_kernel_policy', HERE.parent / 'qwen4_frontier' / 'agentops_kernel_policy.py')
mtp_weight_policy = c.module('qualification_mtp_weight_policy', HERE.parent / 'qwen4_frontier' / 'agentops_mtp_weight_policy.py')
numerical_policy = c.module('qualification_numerical_policy', HERE.parent / 'qwen4_frontier' / 'agentops_numerical_policy.py')
MTP_ENV = {'STRATA_QWEN4_MTP_PREFILL_PIPE', 'STRATA_QWEN4_MTP_PREFILL8',
           'STRATA_MTP_STAGE0', 'STRATA_QWEN4_MTP_HIDDEN_BATCH'}
STATE_ENV = {k: v for k, v in q.STATE_ENV.items() if k != 'STRATA_SNAPSHOT_VERIFY'}
BASE_CHECKPOINT = 1


class FullGdnNative(q.Native):
    """Explicit observer adapter; q.Native and q.receive remain unchanged."""
    def request(self, ids, cap, ckpt, pipe, case, state_mode, timeout=240, stop=None):
        q.need(state_mode, 'Full GDN observer requires state mode')
        started = q.time.monotonic_ns()
        self.send(q.native_request_line(ids, cap, ckpt, pipe))
        until = q.time.monotonic() + timeout
        observer = full_gdn_state.Observer()
        def take():
            item = self.take(until)
            observer.feed(item[1])
            return item
        return observer.finish(q.receive(take, self.send, ids, cap, case, state_mode, stop, started))


def remove_args(args, names):
    result = list(args)
    for name in names:
        q.need(result.count(name) <= 1, 'Duplicate option: ' + name)
        if name in result:
            at = result.index(name)
            q.need(at + 1 < len(result), 'Missing option value: ' + name)
            del result[at:at + 2]
    return result


def state_args(args, arm):
    # The native observer intentionally emits owner state only when prompt
    # cache capacity is positive. A fresh process makes forced rejection cold;
    # its checkpoint request must still match the reference prefill geometry.
    q.need(arm in ('reference', 'candidate', 'forced-reject'), 'Unknown state arm')
    args = q.set_args(args, q.CACHE_ARGS)
    if arm == 'reference':
        args = q.set_args(remove_args(args, ('--mtp', '--mtp-window')), {'--spec': 2})
    q.need(int(args[args.index('--prompt-cache') + 1]) > 0, 'State observer requires positive prompt cache capacity')
    return args


def compare_target(a, b, cancelled=False):
    q.need(a['input_sha256'] == b['input_sha256'], 'Target comparison input differs')
    if cancelled:
        count = min(len(a['tokens']), len(b['tokens']))
        q.need(a['finish'] == b['finish'] == 'cancel' and a['tokens'][:count] == b['tokens'][:count], 'STOP output prefix differs')
        same_frontier = a['generated'] == b['generated'] and a['read_n'] == b['read_n']
        if same_frontier:
            q.need(q.committed(a) == q.committed(b), 'STOP target state differs at equal frontier')
            full_gdn_state.compare(a, b)
        return {'common_tokens': count, 'equal_frontier': same_frontier,
                'committed_state_equal': same_frontier and bool(a['states']),
                'full_gdn_state_equal': same_frontier and bool(a.get('full_gdn_state', {}).get('layers'))}
    for key in ('tokens', 'finish', 'prompt', 'reused', 'read_n'):
        q.need(a[key] == b[key], a['case'] + ': target/work mismatch in ' + key)
    if a['states'] and b['states']:
        q.need([int(x[0]) for x in a.get('progress', [])] == [int(x[0]) for x in b.get('progress', [])],
               a['case'] + ': prefill boundaries differ before state comparison')
    q.need(q.committed(a) == q.committed(b), a['case'] + ': committed target state differs')
    full_equal = full_gdn_state.compare(a, b)
    return {'case': a['case'], 'output_ids_equal': True, 'committed_state_equal': bool(a['states']),
            'full_gdn_state_equal': full_equal,
            'draft_counters_observed': {'reference': [a['accept'], a['offered']], 'candidate': [b['accept'], b['offered']]},
            'raw_drafter_and_spare_state_equality_claim': False}


def rejection_payload(ids, tokens, width=8):
    q.need(width == 8 and len(tokens) >= 2 and len(ids) + len(tokens) + width < 350000,
           'Forced-reject fixture must remain inside context')
    result = bytearray()
    for j, anchor in enumerate(tokens[:-1]):
        wrong = (tokens[j + 1] + 1) % 248320
        result.extend(struct.pack('<3q7i', len(ids) + j, anchor, width, wrong, 0, 0, 0, 0, 0, 0))
    return bytes(result)


def checked_profile(row):
    q.need(re.fullmatch('[0-9a-f]{40}', row['source_commit']), 'Full profile source commit required')
    binary = p.pinned(row['binary'], row['elf_sha256'], 'Profile ELF')
    config = p.pinned(row['config'], row['config_sha256'], 'Profile configuration')
    cfg = json.loads(Path(config).read_text())
    args, env = c.resolve(cfg, row['spec'], 0, row['drafter'], 'clean', [])
    q.need(not {'STRATA_DFLASH2_RECORD', 'STRATA_DFLASH2_REPLAY'} & set(env), 'Clean profile contains proposal recording/replay')
    return dict(row, binary=binary, args=args, env=env)


def numerical_bank_startup(native, path, dot, startup_deadline):
    # READY is on stdout; bank receipts are on independently pumped stderr.
    # Do not mistake stream delivery order for a missing bank. The existing
    # startup/arm budget still applies and no first request is sent yet.
    until = min(native.end, startup_deadline, q.time.monotonic() + 10)
    log = Path(path).read_text()
    while not numerical_policy.bank_log_ready(log, dot):
        _, line = native.take(until)
        q.need(not line.startswith(('ERR', 'FATAL')), 'Native numerical startup error: ' + line.strip())
        # The pump writes each complete line before putting it on q.
        log = Path(path).read_text()
    return numerical_policy.bank_witness(log, dot)


def inherited_locks(rows):
    q.need(len(rows) == 2 and {row['fd'] for row in rows} == {8, 9}, 'Both installed lock descriptors required')
    for row in rows:
        path = Path(row['path'])
        q.need(path.is_absolute() and '..' not in path.parts, 'Absolute installed lock path required')
        fd, installed = os.fstat(row['fd']), path.stat()
        q.need((fd.st_dev, fd.st_ino) == (installed.st_dev, installed.st_ino), 'Inherited installed lock inode differs')
        info = Path('/proc/self/fdinfo/' + str(row['fd'])).read_text()
        q.need(re.search(r'^lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+', info, re.M), 'Installed exclusive flock not held')


def command(name, owner, image, binary, args, env, mounts, extra):
    cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
           '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
           '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri',
           '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1', '-v', binary + ':/qualified-strata:ro']
    for source, target in [(x, x) for x in mounts] + extra:
        q.need(not any(ch in source + target for ch in ':,\r\n\x00'), 'Unsafe readonly bind')
        cmd += ['-v', source + ':' + target + ':ro']
    for key, value in sorted(env.items()):
        q.need(re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', key) and '\x00' not in str(value), 'Invalid native environment')
        cmd += ['-e', key + '=' + str(value)]
    return cmd + ['--entrypoint', '/qualified-strata', image, '--serve', *args]


def run(a):
    q.clean_environment(os.environ)
    q.need(not a.gdn_full or a.mode == 'state', 'Full GDN observer is diagnostic state mode only')
    q.need('STRATA_SPEC_DEPTH' not in os.environ, 'Remove ambient depth observer')
    plan_path = p.pinned(a.plan, a.plan_sha256, 'Qualification plan')
    plan = json.loads(Path(plan_path).read_text())
    kernel = plan.get('schema') == kernel_policy.NATIVE_SCHEMA
    mtp_weights = plan.get('schema') == mtp_weight_policy.NATIVE_SCHEMA
    numerical = plan.get('schema') == numerical_policy.NATIVE_SCHEMA
    phase_router = numerical and plan['numerical_transition']['kind'] == numerical_policy.PHASE_ROUTER_PROFILE
    q.need(a.mode != 'decode' or phase_router, 'Clean full28 decode mode is scoped to the Phase/router ablation')
    if phase_router:
        q.need(a.mode != 'state' or a.gdn_full, 'Phase/router state requires the full canonical GDN observer')
    qsa_output = numerical and plan.get('numerical_transition', {}).get('kind') == numerical_policy.QSA_OUTPUT_PROFILE
    if qsa_output:
        import qsa_output_recipe
        qsa_output_recipe.verify(plan,a.mode,a.gdn_full)
    else:
        q.need('qsa_output_recipe' not in plan, 'Selective dense recipe requires its exact numerical identity')
    q.need(kernel or mtp_weights or numerical or plan.get('schema') == 'qwen4.decode.spec-qualification.v1', 'Qualification plan schema')
    q.need(kernel or 'kernel_transition' not in plan, 'Kernel transition requires its separate qualification schema')
    q.need(numerical or 'numerical_transition' not in plan, 'Numerical transition requires its separate qualification schema')
    q.need(plan['image'] == q.IMAGE, 'Qualified runtime image differs')
    name = os.environ.get('QWEN4_LAB_NAME', '')
    if not a.check_only:
        q.need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Current admitted lease required')
    corpus_ref, fixture_ref = plan['corpus'], plan['fixtures']
    corpus = json.loads(Path(p.pinned(corpus_ref['path'], corpus_ref['sha256'], 'Corpus')).read_text())
    c.validate_corpus(corpus, corpus_ref['render_config_sha256'])
    fixtures = json.loads(Path(p.pinned(fixture_ref['path'], fixture_ref['sha256'], 'Canonical fixtures')).read_text())
    for key in ('256', '2048', '65536', '349000'):
        row = fixtures[key]
        q.need(len(row['ids']) == int(key) and q.ids_sha(row['ids']) == row.get('input_sha256', row.get('sha256')), 'Canonical fixture identity: ' + key)
    base_index, other_index = plan['base_index'], plan['other_index']
    selected = {x['corpus_index']: x for x in p.corpus_rows(corpus, 64, [base_index, other_index])}
    base, other = selected[base_index], selected[other_index]
    if a.mode == 'decode':
        decode_rows = p.corpus_rows(corpus, 0, [])
        q.need(len(decode_rows) == 28 and sum(row['effective_cap'] for row in decode_rows) == 12993,
               'Clean decode requires all 28 actual inputs and their frozen observed budgets')
    q.need(base_index != other_index and base['task_id'] != other['task_id'] and base['effective_cap'] == 64,
           'Two independent actual tasks and a 64-token base required')
    profiles = {key: checked_profile(plan[key]) for key in ('reference', 'candidate')}
    configs = {key: json.loads(Path(profiles[key]['config']).read_text()) for key in ('reference', 'candidate')}
    if numerical:
        numerical_policy.native_transition(plan, profiles, configs)
        for artifact in policy.artifact_closure(plan['policy']):
            p.pinned(artifact['path'], artifact['sha256'], 'DFlash2 dependency')
    elif mtp_weights:
        mtp_weight_policy.native_transition(plan, profiles, configs)
    elif kernel:
        kernel_policy.native_transition(plan, profiles, configs)
        for artifact in policy.artifact_closure(plan['policy']):
            p.pinned(artifact['path'], artifact['sha256'], 'DFlash2 dependency')
    else:
        q.need(profiles['reference']['drafter'] == 'mtp' and profiles['candidate']['drafter'] == 'dflash2', 'Expected MTP to DFlash2 transition')
        policy.config_transition(configs['reference'], configs['candidate'], plan['policy'])
        p.pinned(plan['policy']['drafter']['path'], plan['policy']['drafter']['sha256'], 'DFlash2 pack')
    mounts = [str(Path(x).resolve(strict=True)) for x in plan['mounts']]
    q.need(all(Path(x).is_dir() for x in mounts), 'Explicit model mounts required')
    if a.check_only:
        print(json.dumps({'status': 'CPU_ADMISSION_PASS', 'plan_sha256': a.plan_sha256,
                          'policy': plan['numerical_transition']['kind'] if numerical else mtp_weight_policy.PROFILE if mtp_weights else plan['kernel_transition']['kind'] if kernel else policy.PROFILE,
                          'gpu_execution': False}, sort_keys=True))
        return
    inherited_locks(plan['locks'])
    out = Path(a.out).absolute()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = {'plan': plan, 'plan_sha256': a.plan_sha256, 'mode': a.mode,
                'driver_sha256': q.sha(__file__), 'reader_sha256': q.sha(p.QUALIFY),
                'state_fields': q.COMMITTED, 'owner_fields': q.OWNER,
                'http_replay': False, 'ttcr_measured': False, 'clean_performance_claim': a.mode != 'state',
                'state_reference': {'verifier_capacity': 2, 'actual_window_width': 1, 'drafter': 'none'}}
    identity['full_gdn_observer'] = ({'protocol': full_gdn_state.PROTOCOL,
        'reader_sha256': q.sha(full_gdn_state.__file__), 'rows': 30, 'owners': 4,
        'recurrent_and_conv_bytes': 65863680, 'same_frontier_only': True} if a.gdn_full else None)
    if mtp_weights:
        identity['mtp_weight_transition'] = {'kind': mtp_weight_policy.PROFILE, 'forced_reject_fixture': False}
    if numerical:
        identity['numerical_target'] = {'transition': plan['numerical_transition'],
            'policy_reader_sha256': q.sha(numerical_policy.__file__),
            'state_reference_profile': 'candidate', 'old_target_equality_required': False,
            'own_target_state_equality_required': True, 'live_task_quality_qualified': False}
        identity['state_reference'].update(source_commit=profiles['candidate']['source_commit'],
            elf_sha256=profiles['candidate']['elf_sha256'], config_sha256=profiles['candidate']['config_sha256'])
    q.dump(out / 'identity.private.json', identity)
    summary = {'status': 'RUNNING', 'identity': identity, 'arms': []}
    q.dump(out / 'summary.private.json', summary)
    reference = {}
    phase_expert_banks = None
    arm_names = ['reference', 'candidate'] + (['forced-reject'] if a.mode == 'state' and not mtp_weights else [])
    try:
        for arm in arm_names:
            profile_key = (numerical_policy.execution_profile_key(arm, a.mode) if numerical else
                           'reference' if arm == 'reference' else 'candidate')
            profile = profiles[profile_key]
            args, env, extra = list(profile['args']), dict(profile['env']), []
            state = a.mode == 'state'
            if state:
                args = state_args(args, arm)
                env.update(STATE_ENV)
                if a.gdn_full:
                    env['STRATA_STATE_HASH_GDN_FULL'] = '1'
                if arm == 'reference':
                    # Native --serve admits capacity >=2. Without either
                    # drafter the generator nevertheless executes actual T1.
                    for key in MTP_ENV:
                        env.pop(key, None)
                    if kernel or numerical:
                        env = kernel_policy.state_reference_environment(env)
                elif arm == 'forced-reject':
                    if kernel or numerical:
                        env = kernel_policy.forced_reject_environment(env)
                    payload = out / 'forced-reject.bin'
                    payload.write_bytes(rejection_payload(base['ids'], reference['actual/base']['tokens']))
                    env.update(STRATA_DFLASH2_T='8', STRATA_DFLASH2_REPLAY='/forced-reject.bin')
                    extra.append((str(payload), '/forced-reject.bin'))
            armout = out / arm
            armout.mkdir(mode=0o700)
            owner = uuid.uuid4().hex
            cmd = command(name, owner, plan['image'], profile['binary'], args, env, mounts, extra)
            q.dump(armout / 'resolved.private.json', {'source': profile['source_commit'], 'elf_sha256': profile['elf_sha256'],
                   'config_sha256': profile['config_sha256'], 'args': args, 'env': env, 'cmd': cmd,
                   'diagnostic_policy_overrides': state, 'proposal_replay_bypasses_drafter_ask': arm == 'forced-reject',
                   'width_cost_policy_bypassed_for_forced_replay': arm == 'forced-reject' and
                       profile['env'].get('STRATA_DFLASH2_COST_BY_WIDTH') == '1'})
            native, complete, rows, checks = None, False, {}, {}
            try:
                native_class = FullGdnNative if a.gdn_full else q.Native
                native = native_class(cmd, name, owner, armout / 'native.private.log', a.arm_timeout)
                startup_deadline = min(native.end, q.time.monotonic() + a.startup_timeout)
                native.ready(a.startup_timeout)
                expected_spec = 2 if state and arm == 'reference' else profile['spec']
                q.need(native.info.get('spec') == str(expected_spec), 'Resolved speculative width differs')
                if numerical and (profile_key == 'candidate' or phase_router or qsa_output):
                    implementation = numerical_policy.resolved_implementation(env)
                    banks = numerical_bank_startup(native, armout / 'native.private.log', implementation, startup_deadline)
                    checks['numerical_resident_banks'] = banks
                    if phase_router:
                        expert_banks = banks['experts'] if profile_key == 'candidate' else banks
                        if phase_expert_banks is None:
                            phase_expert_banks = expert_banks
                        q.need(expert_banks == phase_expert_banks, 'Phase expert payloads changed across arms')
                    if qsa_output and arm != 'reference':
                        old = summary['arms'][0]['checks']['numerical_resident_banks']
                        q.need(banks['experts'] == (old['experts'] if state else old),
                               'Selective dense changes the original Phase expert payload')
                        if state:
                            q.need(banks['dense'] == old['dense'], 'Selective dense changed banks across own-target arms')
                q.dump(armout / 'info.private.json', native.info)
                def gen(case, ids, cap=64, ckpt=0, stop=None, cold=False):
                    if case in reference:
                        q.need(q.ids_sha(ids) == reference[case]['input_sha256'], 'Derived input diverged: ' + case)
                    row = native.request(ids, cap, ckpt, None, case, state, a.request_timeout, stop)
                    if state and arm == 'reference':
                        q.need(row['accept'] == row['offered'] == 0, 'No-drafter actual-T1 reference offered speculative tokens')
                    if cold:
                        q.need(row['reused'] == 0, 'Expected cold request: ' + case)
                    rows[case] = row
                    with (armout / 'requests.private.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, sort_keys=True) + '\n')
                    if case in reference:
                        checks[case] = (numerical_policy.compare_work(reference[case], row, cap)
                            if numerical and not state else compare_target(reference[case], row, bool(stop)))
                    print(json.dumps({'arm': arm, 'case': case, 'generated': row['generated'], 'reused': row['reused'],
                                      'tg_ms': row['tg_ms'], 'pp_ms': row['pp_ms']}, sort_keys=True), flush=True)
                    return row
                if a.mode == 'performance':
                    gen('warmup/256', fixtures['256']['ids'], cap=16, cold=True)
                    for repeat in range(2):
                        gen('pp64k/' + str(repeat), fixtures['65536']['ids'], cap=32, cold=True)
                elif a.mode == 'capacity':
                    row = gen('capacity/349000', fixtures['349000']['ids'], cap=16, cold=True)
                    if phase_router:
                        q.need(row['prompt'] == row['read_n'] == 349000 and row['generated'] == 16,
                               'Phase/router capacity requires actual fresh 349000+16 work')
                elif a.mode == 'decode':
                    for row in decode_rows:
                        gen(row['case'], row['ids'], cap=row['effective_cap'], cold=True)
                elif arm == 'forced-reject':
                    forced = gen('actual/base', base['ids'], cap=64, ckpt=BASE_CHECKPOINT, cold=True)
                    q.need(forced['accept'] == 0 and forced['offered'] == 7 * (forced['generated'] - 1), 'Forced all-reject B8 coverage missing')
                    checks['forced_rejection'] = {'rejected_B8_windows': forced['generated'] - 1,
                        'payload_sha256': q.sha(payload), 'drafter_ask_arithmetic_tested': False}
                else:
                    seed = gen('actual/base', base['ids'], ckpt=BASE_CHECKPOINT, cold=True)
                    append_ids = base['ids'] + seed['tokens']
                    append = gen('hot/live-append', append_ids, ckpt=1)
                    q.need(append['reused'] == len(append_ids) - 1 and append['read_n'] == 1, 'Hot append did not reuse committed prefix')
                    checks['unsupported_disk_state'] = [native.refusal(op, '/tmp/qualified-refused.s2s') for op in ('SAVE', 'RESTORE')]
                    detour = gen('hot/detour', other['ids'], cap=16, ckpt=1)
                    remount_ids = append_ids + append['tokens']
                    remount = gen('hot/remount', remount_ids, cap=32, ckpt=1)
                    q.need(remount['reused'] == len(remount_ids) - 1 and remount['read_n'] == 1, 'Park restore lost committed prefix')
                    q.need(any('conversation cache: parked ' in x for x in detour['events']) and
                           any('conversation cache: restored ' in x for x in remount['events']), 'Park/restore was not observed')
                    readbacks = [q.fields(x) for x in remount['events'] if 'PP4_SNAPSHOT_VERIFY ' in x]
                    q.need({x.get('layers') for x in readbacks if x.get('readback') == 'ok'} ==
                           {'0:10', '10:20', '20:30', '30:40'}, 'Four-owner restored target readback missing')
                    checks['park_target_readbacks'] = readbacks
                    reset_ids = fixtures['256']['ids']
                    reset = gen('reset/control', reset_ids, cap=32, cold=True)
                    control = gen('stop/decode-control', fixtures['2048']['ids'], cap=64, cold=True)
                    cancelled = gen('stop/decode', fixtures['2048']['ids'], cap=4096, stop='decode', cold=True)
                    count = min(len(control['tokens']), len(cancelled['tokens']))
                    q.need(control['tokens'][:count] == cancelled['tokens'][:count], 'STOP differs from own clean prefix')
                    for phase in ('decode', 'prefill'):
                        if phase == 'prefill':
                            gen('stop/prefill', fixtures['65536']['ids'], cap=32, stop='prefill', cold=True)
                        reset_after = gen('reset/after-' + phase, reset_ids, cap=32, cold=True)
                        checks['own_reset_after_' + phase] = compare_target(reset, reset_after)
                    if arm == 'candidate':
                        accepted = sum(x['accept'] for x in rows.values())
                        offered = sum(x['offered'] for x in rows.values())
                        q.need(0 < accepted < offered, 'Real accepted/rejected drafter coverage missing')
                        checks['real_draft_coverage'] = {'drafter': profile['drafter'], 'accepted': accepted, 'offered': offered}
                if phase_router:
                    log = (armout / 'native.private.log').read_text()
                    if not state:
                        owners = [gpu for gpu in range(4) if
                                  f'strata micro-pipeline: GPU{gpu} layers{gpu * 10}..{gpu * 10 + 10}, up to4 groups/window' in log]
                        q.need(owners == list(range(4)), 'Clean Phase pair must execute all four MICRO4 owners')
                        checks['micro4_owners'] = owners
                    if profile_key == 'reference':
                        q.need(not re.search(r'^QWEN4_(?:PHASE_ROUTER|ROUTER)_(?:PROFILE|ACTIVE) ', log, re.M),
                               'FP32 routing was active in the plain Phase control')
                    else:
                        checks['numerical_runtime_witness'] = numerical_policy.runtime_witness(
                            log, numerical_policy.PHASE_ROUTER_IMPL)
                elif numerical and profile_key == 'candidate' and implementation in (
                        'router-f32', numerical_policy.QSA_OUTPUT_IMPL, *numerical_policy.BODY_IMPLEMENTATIONS.values()):
                    checks['numerical_runtime_witness'] = numerical_policy.runtime_witness(
                        (armout / 'native.private.log').read_text(), implementation)
                if qsa_output and profile_key == 'reference':
                    q.need(not any(line.startswith(('DENSE_W4_', 'QWEN4_ROUTER_PROFILE ', 'NATIVE_COMPOSITION_PROFILE '))
                                   for line in (armout / 'native.private.log').read_text().splitlines()),
                           'Phase control unexpectedly changed dense/HC/router policy')
                complete = True
            finally:
                q.dump(armout / 'result.private.json', {'complete': complete, 'rows': rows, 'checks': checks})
                if native is not None:
                    native.close(complete)
            if arm == 'reference':
                reference = rows
            q.need(q.sha(profile['binary']) == profile['elf_sha256'], 'Native ELF changed during gate')
            if phase_router:
                q.need(q.sha(profile['config']) == profile['config_sha256'], 'Phase/router config changed during gate')
            summary['arms'].append({'arm': arm, 'rows': rows, 'checks': checks})
            q.dump(out / 'summary.private.json', summary)
        if qsa_output:
            qsa_output_recipe.verify(plan,a.mode,a.gdn_full)
        summary.update(status='TARGET_STATE_AND_ROLLBACK_PASS' if a.mode == 'state' else 'CLEAN_' + a.mode.upper() + '_PASS',
                       production_selected=False, drafter_hot_taps_restored=False,
                       hot_scope='Target checkpoint/continuation exactness; DFlash context resets and rebuilds only available taps')
        if mtp_weights:
            summary.update(forced_reject_tested=False, drafter_hot_taps_restored=None,
                           hot_scope='Target checkpoint/continuation exactness; raw MTP drafter state is not compared')
        if a.mode == 'decode':
            summary['phase_router_decode_screen'] = numerical_policy.phase_router_decode_screen(summary['arms'])
        if phase_router and a.mode == 'performance':
            screen = numerical_policy.phase_router_prefill_screen(summary['arms'])
            summary['phase_router_prefill_screen'] = screen
            q.need(screen['within_bound'], 'Phase/router actual 64K prefill exceeded the prospective +5% bound')
        if numerical:
            summary.update(status='NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS' if a.mode == 'state' else
                           'NUMERICAL_' + a.mode.upper() + '_EXECUTED',
                           old_target_equality_claim=False, live_task_quality_qualified=False,
                           promotion_qualified=False)
    except Exception as e:
        summary.update(status='FAIL', error=repr(e))
        raise
    finally:
        q.dump(out / 'summary.private.json', summary)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--mode', choices=('state', 'decode', 'performance', 'capacity'), required=True)
    parser.add_argument('--check-only', action='store_true', help='Pin/validate inputs only; no Docker or GPU execution')
    parser.add_argument('--gdn-full', action='store_true', help='Require all 30 full canonical recurrent/conv state witnesses; state mode only')
    parser.add_argument('--startup-timeout', type=float, default=300)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--arm-timeout', type=float, default=1800)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
