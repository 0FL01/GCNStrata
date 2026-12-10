#!/usr/bin/env python3
"""CPU-only raw reparse for original-dense body arithmetic against restored e12.

Replays ordered native tokens/DONE, all30 GDN states and bank/router witnesses.
State, actual349K capacity and clean64K cost must retain their original passing
jobs and receipts. No component or phase quality is inherited; no GPU or
service action is performed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

PROFILE = 'qwen4-native-body-original-dense-v1'
DELTA = {'STRATA_Q4_NATIVE_COMPOSITION':'dense-q8','STRATA_Q4_W4A4':'g16-g32pp',
         'STRATA_Q4_HC_DOT2':'2','STRATA_Q4_DENSE_W4':'0','STRATA_Q4_ROUTER_F32':'1'}

REFERENCE = {'kind':'qwen4-restored-e12-reference-v1','identity':{
    'source_commit':'e12e899feb9d40353267c149f2876946aa184e56',
    'elf_sha256':'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
    'config_sha256':'860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a'}}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def need(value, message):
    if not value: raise RuntimeError(message)


class LogReplay:
    def __init__(self, path):
        self.lines = Path(path).read_text().splitlines(True)
        ready = [i for i, line in enumerate(self.lines) if line.startswith('READY ')]
        need(len(ready) == 1, 'Exactly one actual native READY required')
        self.position = ready[0] + 1; self.sent = []
    def take(self, _until=None):
        need(self.position < len(self.lines), 'Incomplete raw request log')
        line = self.lines[self.position]; self.position += 1
        return self.position, line
    def send(self, value): self.sent.append(value)


def observer_descriptor(gate, identity, state):
    expected = ({'protocol': gate.full_gdn_state.PROTOCOL, 'reader_sha256': sha(gate.full_gdn_state.__file__),
                 'rows': 30, 'owners': 4, 'recurrent_and_conv_bytes': 65863680, 'same_frontier_only': True} if state else None)
    need(identity.get('full_gdn_observer') == expected, 'Typed full-GDN descriptor differs')
    return expected


def parse_arm(gate, arm_dir, stored, ids_for_case, state, files, profile=PROFILE):
    path = arm_dir / 'native.private.log'; files[str(path)] = sha(path)
    journal_path = arm_dir / 'requests.private.jsonl'; files[str(journal_path)] = sha(journal_path)
    journal = [json.loads(line) for line in journal_path.read_text().splitlines()]
    need({row['case'] for row in journal} == set(stored['rows']) and len(journal) == len(stored['rows']), 'Request journal inventory differs')
    replay = LogReplay(path); parsed = {}; raw_gdn_rows = 0
    for row in journal:
        case = row['case']; need(row == stored['rows'][case], 'Journal/summary raw row differs')
        ids = ids_for_case(case, parsed); need(gate.q.ids_sha(ids) == row['input_sha256'], 'Derived request input differs')
        stop = 'decode' if case == 'stop/decode' else 'prefill' if case == 'stop/prefill' else None
        observer = gate.full_gdn_state.Observer() if state else None
        def take():
            item = replay.take()
            if observer is not None: observer.feed(item[1])
            return item
        rebuilt = gate.q.receive(take, replay.send, ids, row['cap'], case, state, stop, started=1)
        if observer is not None:
            rebuilt = observer.finish(rebuilt); raw_gdn_rows += len(rebuilt['full_gdn_state']['layers'])
        omitted = {'wall_ms', 'first_ms', 'drain_ms'}
        need({k:v for k,v in rebuilt.items() if k not in omitted} == {k:v for k,v in row.items() if k not in omitted},
             'Reparsed raw tokens, DONE, work, state or events differ: ' + case)
        parsed[case] = rebuilt
        if state and case == 'hot/live-append':
            refusals = [gate.q.Native.refusal(replay, command, '/tmp/qualified-refused.s2s') for command in ('SAVE', 'RESTORE')]
            need(refusals == stored['checks']['unsupported_disk_state'], 'Raw disk-state refusals differ')
    need(sum(line.startswith('DONE ') for line in replay.lines) == len(journal), 'Unassigned native DONE')
    need(not any(line.startswith(('T ', 'DONE ', 'strata serve: STATE_HASH')) for line in replay.lines[replay.position:]),
         'Unassigned raw tokens/state after completed journal')
    info = {}
    for line in replay.lines:
        if line.startswith('INFO '): info.update(gate.q.fields(line))
    for key, value in {'context':'350000', 'kv':'int8', 'expert_slots':'10240', 'prefill_stages':'4'}.items():
        need(info.get(key) == value, 'Actual native INFO contract differs: ' + key)
    banks = stored['checks'].get('numerical_resident_banks')
    if banks is not None:
        implementation = 'native-original-dense'
        need(profile == PROFILE, 'Exact original-dense arithmetic required')
        rebuilt_banks = json.loads(json.dumps(gate.numerical_policy.bank_witness(path.read_text(), implementation)))
        need(rebuilt_banks == banks, 'Full raw resident-bank witness differs')
        gate.numerical_policy.require_bank_summary(rebuilt_banks, PROFILE)
        need(gate.numerical_policy.runtime_witness(path.read_text(), implementation) ==
             stored['checks']['numerical_runtime_witness'], 'Both raw router consumers must match the recorded arm')
    return parsed, raw_gdn_rows


def run(a):
    need(sha(a.screen) == a.screen_sha256, 'Pinned short screen changed')
    screen = load(a.screen)
    for path, digest in screen['pins'].items(): need(sha(path) == digest, 'Pinned runtime/tools input changed: ' + path)
    sys.path.insert(0, str(Path(screen['tools']) / 'bench/qwen4_decode'))
    import qualify_spec as gate
    qplan = load(screen['qualification']); fixtures = load(qplan['fixtures']['path']); corpus = load(qplan['corpus']['path'])
    profile = PROFILE
    expected_declaration = {'kind': profile, 'environment_delta': DELTA, 'reference_context': REFERENCE}
    need(qplan['numerical_transition'] == expected_declaration and
         gate.numerical_policy.reference_context(qplan['numerical_transition']) == REFERENCE and
         {k:qplan['reference'][k] for k in REFERENCE['identity']} == REFERENCE['identity'] == screen['selected_identity'],
         'Exact original-dense target and actual e12 reference context are required')
    base = gate.p.corpus_rows(corpus, 64, [qplan['base_index']])[0]['ids']
    other = gate.p.corpus_rows(corpus, 64, [qplan['other_index']])[0]['ids']
    files = {str(Path(a.screen)): a.screen_sha256, str(Path(__file__)): sha(__file__), **screen['pins']}
    results = {}
    for mode, directory, terminal_path in [('state', a.state_dir, a.state_job_result), ('capacity', a.capacity_dir, a.capacity_job_result), ('prefill', a.cost_dir, a.cost_job_result)]:
        root = Path(directory); wrapper_path = root / 'receipt.private.json'; summary_path = root / 'native/summary.private.json'
        wrapper, summary, terminal = load(wrapper_path), load(summary_path), load(terminal_path)
        for path in (wrapper_path, summary_path, Path(terminal_path)): files[str(path)] = sha(path)
        need(not terminal['timed_out'] and terminal['cleanup_error'] is None and
             wrapper['native_returncode'] == 0 and wrapper['kfd_after'] == 'EMPTY' and wrapper['native_summary_sha256'] == sha(summary_path),
             'Native completion or owned cleanup differs')
        wrapper_status = {'state':'PASS_ORIGINAL_DENSE_OWN_TARGET_STATE_AND_ROLLBACK',
                          'capacity':'PASS_ORIGINAL_DENSE_350K_CAPACITY','prefill':'PASS_PREFILL_COST_MEASUREMENT'}[mode]
        need(terminal['returncode'] == 0 and wrapper['status'] == wrapper_status and 'error' not in wrapper,
             'Original-dense requires original passing wrappers and terminal jobs')
        if mode != 'prefill':
            need(wrapper.get('mode') == mode and
                 (wrapper.get('own_target_state_qualified') is True if mode == 'state' else wrapper.get('capacity_qualified') is True),
                 'Exact state/capacity scope required')
        terminal_path = Path(terminal_path)
        need(terminal_path.name.endswith('.result.json'), 'Terminal filename contract')
        job_path = terminal_path.with_name(terminal_path.name[:-len('.result.json')] + '.json')
        job = load(job_path); files[str(job_path)] = sha(job_path)
        need(terminal['job_sha256'] == sha(job_path), 'Original worker job binding differs')
        argv = job['argv']; need(argv.count('--plan') == argv.count('--plan-sha256') == 1, 'Pinned wrapper plan arguments required')
        driver_plan = Path(argv[argv.index('--plan') + 1]); driver_digest = argv[argv.index('--plan-sha256') + 1]
        need(sha(driver_plan) == driver_digest == wrapper['plan_sha256'], 'Wrapper/worker plan binding differs')
        for path, digest in job['pins'].items():
            need(sha(path) == digest, 'Original job pin changed: ' + path); files[path] = digest
        files[str(driver_plan)] = driver_digest
        need(sha(argv[2]) == job['script_sha256'], 'Original wrapper entry point differs')
        descriptor_plan = load(driver_plan)
        for path, digest in descriptor_plan['pins'].items():
            need(sha(path) == digest, 'Wrapper prerequisite pin changed: ' + path); files[path] = digest
        need(summary['identity']['plan_sha256'] == descriptor_plan['qualification_sha256'] ==
             sha(descriptor_plan['qualification']), 'Original native qualification plan binding differs')
        state = mode == 'state'; native_mode = 'performance' if mode == 'prefill' else mode
        expected = {'state':'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS',
                    'capacity':'NUMERICAL_CAPACITY_EXECUTED','prefill':'NUMERICAL_PERFORMANCE_EXECUTED'}[mode]
        need(summary['status'] == expected and summary['identity']['mode'] == native_mode, 'Native hardware qualification did not pass')
        need(summary['identity']['driver_sha256'] == sha(gate.__file__) and
             summary['identity']['reader_sha256'] == sha(gate.q.__file__), 'Pinned native reader/driver identity differs')
        descriptor = observer_descriptor(gate, summary['identity'], state)
        plan = summary['identity']['plan']; need(plan['numerical_transition'] == qplan['numerical_transition'], 'Native target declaration differs')
        need(plan['candidate'] == qplan['candidate'] and
             all(plan[k] == qplan[k] for k in ('policy','corpus','fixtures','locks','mounts')) and
             plan['reference']['config_sha256'] == qplan['reference']['config_sha256'] and plan['reference']['source_commit'] == 'e12e899feb9d40353267c149f2876946aa184e56' and
             plan['reference']['elf_sha256'] == 'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2', 'Actual source/ELF binding differs')
        expected_arms = ['reference','candidate','forced-reject'] if state else ['reference','candidate']
        need([arm['arm'] for arm in summary['arms']] == expected_arms, 'Native arm inventory differs')
        parsed, rows = {}, 0
        for arm in summary['arms']:
            expected_cases = ({'actual/base':64} if arm['arm']=='forced-reject' else
                {'actual/base':64,'hot/live-append':64,'hot/detour':16,'hot/remount':32,'reset/control':32,
                 'stop/decode-control':64,'stop/decode':4096,'reset/after-decode':32,'stop/prefill':32,'reset/after-prefill':32}) if state else ({'capacity/349000':16} if mode == 'capacity' else {'warmup/256':16,'pp64k/0':32,'pp64k/1':32})
            need({case:row['cap'] for case,row in arm['rows'].items()} == expected_cases, 'Frozen case and budget inventory differs')
            def input_ids(case, prior):
                if case == 'actual/base': return base
                if case == 'hot/live-append': return base + prior['actual/base']['tokens']
                if case == 'hot/remount': return base + prior['actual/base']['tokens'] + prior['hot/live-append']['tokens']
                if case == 'hot/detour': return other
                if case.startswith('reset/'): return fixtures['256']['ids']
                if case in ('stop/decode','stop/decode-control'): return fixtures['2048']['ids']
                if case == 'stop/prefill': return fixtures['65536']['ids']
                if case == 'capacity/349000': return fixtures['349000']['ids']
                if case == 'warmup/256': return fixtures['256']['ids']
                if case in ('pp64k/0','pp64k/1'): return fixtures['65536']['ids']
                raise RuntimeError('Unrecognized frozen case: ' + case)
            if state or arm['arm'] == 'candidate':
                gate.numerical_policy.require_bank_summary(arm['checks']['numerical_resident_banks'], PROFILE)
            found, count = parse_arm(gate, root / 'native' / arm['arm'], arm, input_ids, state, files, profile)
            parsed[arm['arm']] = found; rows += count
            if state:
                need(arm['checks']['numerical_resident_banks']['math_identity'] == profile, 'State arm did not execute own original-dense arithmetic')
                if arm['arm'] == 'reference': need(all(row['accept'] == row['offered'] == 0 for row in found.values()), 'Actual T1 reference offered drafts')
        checks = {}
        if state:
            for case, row in parsed['candidate'].items(): checks[case] = gate.compare_target(parsed['reference'][case], row, case in ('stop/decode','stop/prefill'))
            forced = parsed['forced-reject']['actual/base']; checks['forced-reject'] = gate.compare_target(parsed['reference']['actual/base'], forced)
            need(forced['accept'] == 0 and forced['offered'] == 7 * (forced['generated'] - 1), 'Forced rejection coverage differs')
            payload = root / 'native/forced-reject.bin'; files[str(payload)] = sha(payload)
            need(payload.read_bytes() == gate.rejection_payload(base, parsed['reference']['actual/base']['tokens']), 'Forced rejection replay payload differs')
            for label in ('reference','candidate'):
                r = parsed[label]
                for kind in ('decode','prefill'): checks[label + '/reset-after-' + kind] = gate.compare_target(r['reset/control'], r['reset/after-' + kind])
                for case in ('hot/live-append','hot/remount'): need(r[case]['read_n'] == 1 and r[case]['reused'] == r[case]['prompt'] - 1, 'Hot prefix reuse missing')
                need(any('conversation cache: parked ' in x for x in r['hot/detour']['events']) and
                     any('conversation cache: restored ' in x for x in r['hot/remount']['events']), 'Park/restore missing')
                readbacks = [gate.q.fields(x) for x in r['hot/remount']['events'] if 'PP4_SNAPSHOT_VERIFY ' in x]
                need({x.get('layers') for x in readbacks if x.get('readback') == 'ok'} == {'0:10','10:20','20:30','30:40'}, 'All owner snapshot readbacks required')
            accepted = sum(row['accept'] for row in parsed['candidate'].values()); offered = sum(row['offered'] for row in parsed['candidate'].values())
            need(0 < accepted < offered, 'Real accepted/rejected coverage missing')
            checks['draft_coverage'] = {'accepted': accepted, 'offered': offered, 'forced_reject_windows': forced['generated'] - 1}
        elif mode == 'capacity':
            for label in expected_arms:
                row = parsed[label]['capacity/349000']; need(row['prompt'] == row['read_n'] == 349000 and row['reused'] == 0 and row['cap'] == row['generated'] == 16, 'Actual 350K capacity work missing')
            checks['matched_capacity_work'] = gate.numerical_policy.compare_work(parsed['reference']['capacity/349000'], parsed['candidate']['capacity/349000'], 16)
        else:
            totals = {}
            for case in ('warmup/256','pp64k/0','pp64k/1'):
                checks[case] = gate.numerical_policy.compare_work(parsed['reference'][case], parsed['candidate'][case], 16 if case == 'warmup/256' else 32)
            for label in expected_arms:
                rows64 = [parsed[label]['pp64k/'+str(i)] for i in range(2)]
                need(all(r['prompt'] == r['read_n'] == 65536 and r['reused'] == 0 and r['cap'] == 32 and
                         math.isfinite(r['pp_ms']) and r['pp_ms'] > 0 for r in rows64), 'Actual cold64K work missing')
                totals[label] = sum(r['pp_ms'] for r in rows64)
            ratio = totals['candidate'] / totals['reference']; decision = wrapper['decision']
            need(decision['status'] == 'PASS_EARLY_PREFILL_COST' and decision['maximum_ratio'] == 1.05 and
                 decision['rows_per_arm'] == 2 and decision['input_tokens_per_row'] == 65536 and decision['generation_cap'] == 32 and
                 decision['pooled_pp_ms'] == totals and decision['ratio_candidate_over_selected'] == ratio <= 1.05,
                 'Raw64K timing does not reproduce the prospective cost gate')
            checks['actual64k_cost'] = decision
        results[mode] = {'hardware_status': expected, 'original_wrapper_status': wrapper['status'], 'original_job_returncode': terminal['returncode'],
                         'typed_observer': descriptor, 'raw_gdn_layer_witnesses': rows, 'arms': len(parsed),
                         'requests': sum(len(value) for value in parsed.values()), 'checks': checks,
                         'native_summary_sha256': sha(summary_path), 'original_receipts_unchanged': True}
    result = {'schema':'qwen4.original-dense-e12-recompute.v1','status':'PASS_STATE_350K_AND_ACTUAL64K_FROM_RAW',
              'numerical_target':PROFILE,'reference_context':REFERENCE,'hardware':results,'files_sha256':files,
              'gpu_execution':False,'service_actions':False,'original_passing_receipts_unchanged':True,
              'quality_qualified':False,'production_qualified':False,'component_quality_inherited':False,
              'old_target_equality_claim':False}
    out = Path(a.out)
    with out.open('x') as stream: json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'out': str(out), 'sha256': sha(out), 'files': len(files),
                      'state_requests': results['state']['requests'], 'raw_gdn_layer_witnesses': results['state']['raw_gdn_layer_witnesses']}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen','screen-sha256','state-dir','state-job-result','capacity-dir','capacity-job-result','cost-dir','cost-job-result','out'):
        parser.add_argument('--' + name, required=True)
    run(parser.parse_args())
