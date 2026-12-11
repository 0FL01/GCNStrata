#!/usr/bin/env python3
"""Owner-leased odd-width, partial-commit and accepted-EOS state qualification.

This supplements qualify_spec; it is diagnostic and makes no speed claim.
Only proposals are replayed. A fresh same-ELF T1 target supplies each oracle,
also checked against the pinned historical real AgentOps outputs.
"""
import argparse
import json
import os
from pathlib import Path
import re
import time
import uuid
import campaign_resources
import full_gdn_state
import micro_odd_fixtures as fixture
import qualify_spec as s

q, p, c = s.q, s.p, s.c


def load_pin(path, digest, what):
    return json.loads(Path(p.pinned(path, digest, what)).read_text())


def admit(a):
    tools_path = Path(a.tools_manifest).resolve()
    tools = load_pin(tools_path, a.tools_manifest_sha256, 'Qualification tools manifest')
    for relative, digest in tools['files'].items():
        path = Path(relative)
        q.need(not path.is_absolute() and '..' not in path.parts, 'Relative tool manifest path required')
        p.pinned(tools_path.parent / path, digest, 'Qualification tool: ' + relative)
    relative_self = Path(__file__).resolve().relative_to(tools_path.parent).as_posix()
    q.need(tools['files'].get(relative_self) == q.sha(__file__), 'Qualifier absent from pinned tools')
    plan = load_pin(a.plan, a.plan_sha256, 'Micro odd/EOS plan')
    q.need(plan.get('schema') == s.kernel_policy.NATIVE_SCHEMA, 'Kernel qualification plan required')
    q.need(plan['kernel_transition'] == {
        'kind': 'qwen4-dflash2-micro-pipeline4-kernel-v1',
        'environment_delta': {'STRATA_Q4_MICROPIPE': '4'}}, 'Explicit micro group-cap4 profile required')
    profiles = {key: s.checked_profile(plan[key]) for key in ('reference', 'candidate')}
    configs = {key: json.loads(Path(profiles[key]['config']).read_text()) for key in profiles}
    s.kernel_policy.native_transition(plan, profiles, configs)
    for key in ('binary', 'elf_sha256', 'source_commit'):
        q.need(profiles['reference'][key] == profiles['candidate'][key], 'Same-ELF target oracle required: ' + key)
    for item in s.policy.artifact_closure(plan['policy']):
        p.pinned(item['path'], item['sha256'], 'DFlash dependency')
    q.need(plan['image'] == q.IMAGE, 'Pinned native image required')
    cr = plan['corpus']
    corpus = load_pin(cr['path'], cr['sha256'], 'Real AgentOps corpus')
    c.validate_corpus(corpus, cr['render_config_sha256'])
    base_index = plan['base_index']
    q.need(base_index != 0, 'Independent base and short EOS task required')
    selected = {r['corpus_index']: r for r in p.corpus_rows(corpus, 96, [base_index, 0])}
    fr = plan['fixtures']
    fixtures = load_pin(fr['path'], fr['sha256'], 'Canonical reset fixture')
    reset = fixtures['256']
    q.need(len(reset['ids']) == 256 and q.ids_sha(reset['ids']) == reset.get('input_sha256', reset.get('sha256')),
           'Reset fixture identity differs')
    historical_path = Path(p.pinned(a.historical_requests, a.historical_requests_sha256, 'Historical target IDs'))
    historical = {r['corpus_index']: r for r in map(json.loads, historical_path.read_text().splitlines())}
    for index in (base_index, 0):
        q.need(q.ids_sha(selected[index]['ids']) == historical[index]['input_sha256'], 'Historical input differs')
    q.need(len(historical[base_index]['tokens']) >= 64 and historical[0]['finish'] == 'stop' and
           8 <= len(historical[0]['tokens']) < 96, 'Pinned target does not cover base64 and accepted EOS')
    widths = [int(x) for x in a.widths.split(',')]
    q.need(widths and len(widths) == len(set(widths)) and all(w in fixture.GROUP_ROWS for w in widths),
           'Distinct widths2..8 required')
    return plan, profiles, selected, reset['ids'], historical, widths


def width_frames(text):
    return [list(map(int, x.split())) for x in re.findall(
        r'^strata dflash2: widths .* noninitial_counts ([0-9 ]+) noninitial_mean_ms ', text, re.M)]


def run(a):
    q.clean_environment(os.environ)
    plan, profiles, selected, reset_ids, historical, widths = admit(a)
    if a.check_only:
        print(json.dumps({'status': 'CPU_ADMISSION_PASS', 'widths': widths, 'gpu_execution': False}))
        return
    base = Path(a.lease_plan).resolve().parent
    lease = campaign_resources.validate_lease(base, a.lease_plan, a.lease_plan_sha256)
    s.inherited_locks(plan['locks'])
    q.need(os.environ.get('ROCR_VISIBLE_DEVICES') == '0,1,2,3', 'Exclusive four-GPU worker mask required')
    q.need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()), 'Exclusive gate requires empty KFD')
    out = Path(a.out).absolute()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = {'schema': 'qwen4.micro-odd-eos-qualification.v1', 'plan_sha256': a.plan_sha256,
                'source_commit': profiles['candidate']['source_commit'], 'elf_sha256': profiles['candidate']['elf_sha256'],
                'driver_sha256': q.sha(__file__), 'fixture_builder_sha256': q.sha(fixture.__file__),
                'full_gdn_reader_sha256': q.sha(full_gdn_state.__file__), 'native_reader_sha256': q.sha(p.QUALIFY),
                'historical_requests_sha256': a.historical_requests_sha256, 'lease': lease,
                'tools_manifest_sha256': a.tools_manifest_sha256,
                'widths': widths, 'expected_group_rows': {str(w): fixture.GROUP_ROWS[w] for w in widths},
                'expected_schedule': 'G=min(requested_cap4,max(1,T//2)); contiguous balanced groups',
                'full_gdn_protocol': full_gdn_state.PROTOCOL, 'full_gdn_rows': 30,
                'full_gdn_bytes_per_request': 65863680, 'owners': 4,
                'target_predictions_live': True, 'proposal_generation_latency_claim': False,
                'clean_performance_claim': False, 'full_context_capacity_claim': False}
    q.dump(out / 'identity.private.json', identity)
    summary = {'status': 'RUNNING', 'identity': identity, 'arms': {}}
    reference, reference_ids = {}, {}
    base_ids, eos_ids = selected[plan['base_index']]['ids'], selected[0]['ids']
    case_order = ['actual/base', 'hot/append', 'reset/control', 'eos/real-agentops-short', 'reset/after-eos']
    try:
        for width in [None, *widths]:
            arm = 'reference' if width is None else 'width' + str(width)
            profile = profiles['reference' if width is None else 'candidate']
            args = s.state_args(profile['args'], 'reference' if width is None else 'candidate')
            env = dict(profile['env']); env.update(s.STATE_ENV); env['STRATA_STATE_HASH_GDN_FULL'] = '1'
            armout = out / arm; armout.mkdir(mode=0o700)
            extra, expected, payload_hash = [], {}, None
            if width is None:
                env = s.kernel_policy.state_reference_environment(env)
                q.need(env.get('STRATA_Q4_MICROPIPE', '0') == '0', 'T1 reference unexpectedly enables micro')
            else:
                env = s.kernel_policy.forced_reject_environment(env)
                blob = bytearray()
                for case in case_order:
                    raw, expected[case] = fixture.payload(reference_ids[case], reference[case]['tokens'], width,
                                                         case == 'eos/real-agentops-short')
                    blob.extend(raw)
                payload = armout / 'proposals.bin'; payload.write_bytes(blob); payload_hash = q.sha(payload)
                env.update(STRATA_DFLASH2_T=str(width), STRATA_DFLASH2_REPLAY='/micro-proposals.bin')
                extra.append((str(payload), '/micro-proposals.bin'))
            name, owner = os.environ['QWEN4_LAB_NAME'], uuid.uuid4().hex
            cmd = s.command(name, owner, plan['image'], profile['binary'], args, env, plan['mounts'], extra)
            q.dump(armout / 'resolved.private.json', {'args': args, 'env': env, 'cmd': cmd,
                   'payload_sha256': payload_hash, 'expected': expected, 'diagnostic_policy_overrides': True})
            native, complete, rows, checks = None, False, {}, {}
            try:
                native = s.FullGdnNative(cmd, name, owner, armout / 'native.private.log', a.arm_timeout)
                native.ready(a.startup_timeout)
                q.need(native.info.get('spec') == ('2' if width is None else '8'), 'Verifier capacity differs')
                def gen(case, ids, cap, ckpt, cold):
                    row = native.request(ids, cap, ckpt, None, case, True, a.request_timeout)
                    q.need(len(row['states']) == 4 and len(row['full_gdn_state']['layers']) == 30,
                           'Complete owner/full GDN witness missing')
                    if cold: q.need(row['reused'] == 0, 'Cold request reused state: ' + case)
                    if width is None:
                        q.need(row['accept'] == row['offered'] == 0, 'Reference did not execute actual T1')
                        reference[case], reference_ids[case] = row, list(ids)
                    else:
                        checks[case] = s.compare_target(reference[case], row)
                        q.need(checks[case]['full_gdn_state_equal'], 'Full GDN state comparison missing')
                        ex = expected[case]
                        q.need((row['accept'], row['offered']) == (ex['accepted'], ex['offered']),
                               'Forced accepted-prefix/EOS counters differ: ' + case)
                    rows[case] = row
                    with (armout / 'requests.private.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
                    print(json.dumps({'arm': arm, 'case': case, 'generated': row['generated'],
                                      'accept': row['accept'], 'offered': row['offered'], 'full_gdn_rows': 30}), flush=True)
                    return row
                seed = gen('actual/base', base_ids, 64, 1, True)
                q.need(seed['tokens'] == historical[plan['base_index']]['tokens'][:64] and seed['finish'] == 'length',
                       'Fresh base T1 differs from historical selected target')
                append_ids = base_ids + seed['tokens']
                app = gen('hot/append', append_ids, 16, 1, False)
                q.need(app['reused'] == len(append_ids) - 1 and app['read_n'] == 1, 'Hot append lost committed prefix')
                reset = gen('reset/control', reset_ids, 32, 0, True)
                eos = gen('eos/real-agentops-short', eos_ids, 96, 0, True)
                q.need(eos['tokens'] == historical[0]['tokens'] and eos['finish'] == 'stop',
                       'Real EOS target differs from historical selected target')
                after = gen('reset/after-eos', reset_ids, 32, 0, True)
                checks['own_reset_after_eos'] = s.compare_target(reset, after)
                q.need(checks['own_reset_after_eos']['full_gdn_state_equal'], 'EOS reset lost canonical GDN state')
                if width is not None:
                    q.need(q.sha(payload) == payload_hash, 'Proposal fixture changed')
                    q.need({r['kept_rows'] for r in expected['actual/base']['records']} == set(range(1, width + 1)),
                           'Missing accepted-prefix length coverage')
                    log = (armout / 'native.private.log').read_text()
                    observed = width_frames(log)
                    q.need(len(observed) == len(case_order), 'Actual window counter frames missing')
                    for case, counts in zip(case_order, observed):
                        want = [0] * 8; want[width - 1] = expected[case]['windows']
                        q.need(counts == want, 'Actual verifier widths differ from fixture: ' + case)
                    captures = re.findall(r'strata micro-pipeline capture: GPU(\d+) T(\d+) groups(\d+) min2rows=1', log)
                    q.need({int(g) for g, t, n in captures if int(t) == width} == {0, 1, 2, 3},
                           'Expected width capture absent on an owner')
                    q.need(all(int(n) == min(4, max(1, int(t) // 2)) for g, t, n in captures),
                           'Captured group schedule differs from declared min2rows policy')
                    checks['executed_width_counts'] = dict(zip(case_order, observed))
                    checks['capture_group_markers'] = captures
                    checks['capture_markers_alone_are_execution_proof'] = False
                    checks['proposal_fixture'] = {'sha256': payload_hash, 'expected': expected}
                complete = True
            finally:
                q.dump(armout / 'result.private.json', {'complete': complete, 'rows': rows, 'checks': checks})
                if native: native.close(complete)
            p.pinned(profile['binary'], profile['elf_sha256'], 'Runtime after arm')
            p.pinned(profile['config'], profile['config_sha256'], 'Configuration after arm')
            summary['arms'][arm] = {'checks': checks, 'result_sha256': q.sha(armout / 'result.private.json'),
                                    'requests_sha256': q.sha(armout / 'requests.private.jsonl'),
                                    'native_log_sha256': q.sha(armout / 'native.private.log')}
        p.pinned(a.plan, a.plan_sha256, 'Plan after gate')
        p.pinned(a.tools_manifest, a.tools_manifest_sha256, 'Tools manifest after gate')
        q.need(campaign_resources.validate_lease(base, a.lease_plan, a.lease_plan_sha256) == lease,
               'Owner lease changed during gate')
        summary['status'] = 'PASS_MICRO_ODD_PREFIX_EOS_FULL_CANONICAL_STATE'
    except BaseException as e:
        summary.update(status='FAIL', error=str(e)); raise
    finally:
        until = time.monotonic() + 45
        while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic() < until: time.sleep(.1)
        summary['kfd_after'] = 'EMPTY' if not list(Path('/sys/class/kfd/kfd/proc').iterdir()) else 'HOLDERS_REMAIN'
        q.dump(out / 'summary.private.json', summary)
    q.need(summary['kfd_after'] == 'EMPTY', 'KFD did not drain')
    print(json.dumps({'status': summary['status'], 'arms': list(summary['arms']),
                      'summary_sha256': q.sha(out / 'summary.private.json')}), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    for name in ('plan', 'plan-sha256', 'lease-plan', 'lease-plan-sha256',
                 'historical-requests', 'historical-requests-sha256', 'tools-manifest',
                 'tools-manifest-sha256', 'out'):
        a.add_argument('--' + name, required=True)
    a.add_argument('--widths', default='2,3,5,6,7,8')
    a.add_argument('--arm-timeout', type=int, default=420)
    a.add_argument('--startup-timeout', type=int, default=180)
    a.add_argument('--request-timeout', type=int, default=180)
    a.add_argument('--check-only', action='store_true')
    run(a.parse_args())
