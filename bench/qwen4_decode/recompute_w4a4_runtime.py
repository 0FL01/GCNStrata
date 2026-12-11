#!/usr/bin/env python3
"""CPU-only closure for immutable W4A4 own-state and capacity evidence.

The original job/result receipts are retained. The complete native reader is
replayed over the original ordered log bytes, including every token, DONE,
owner state and all30 GDN states. No inference or service action is performed.
The default per32 mode requires the original R11 typed-descriptor wrapper
failure. Explicit G16 mode instead requires the R12 wrappers and jobs to pass;
neither mode substitutes another numerical identity or receipt contract. Phase
v3 additionally rechecks the immutable closed prerequisite and fresh execution
plan using the source-pinned CPU-only v2 admission driver.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

W4A4_PROFILE = 'qwen4-expert-affine-w4a4-midpoint-v1'
G16_PROFILE = 'qwen4-expert-affine-w4a4-g16-midpoint-v2'
PHASE_PROFILE = 'qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3'
PROFILES = {W4A4_PROFILE: ('1', 'w4a4'), G16_PROFILE: ('g16', 'w4a4-g16'),
            PHASE_PROFILE: ('g16-g32pp', 'w4a4-phase')}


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


def parse_arm(gate, arm_dir, stored, ids_for_case, state, files, profile=W4A4_PROFILE):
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
        implementation = PROFILES[profile][1]
        rebuilt_banks = json.loads(json.dumps(gate.numerical_policy.bank_witness(path.read_text(), implementation)))
        need(rebuilt_banks == banks, 'Full raw resident-bank witness differs')
    return parsed, raw_gdn_rows


def check_state(gate, parsed, root, base, files):
    checks = {}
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
    return checks


def phase_prerequisite(wrapper, terminal, terminal_path, files):
    result_path = Path(terminal_path)
    need(result_path.name.endswith('.result.json'), 'Original terminal result path required')
    job_path = result_path.with_name(result_path.name[:-len('.result.json')] + '.json')
    job = load(job_path)
    need(sha(job_path) == terminal['job_sha256'], 'Phase submitted job changed')
    argv = job['argv']
    need(len(argv) == 9 and argv[:2] == ['python3', '-B'] and
         argv[3::2] == ['--plan', '--plan-sha256', '--name'] and argv[8] == terminal['job'],
         'Explicit original cross-campaign driver invocation required')
    need(sha(argv[2]) == job['script_sha256'] ==
         '8ee44deac84c332ec3ec770b9cb22ce3cab0edf69e3db078ee0c12de6eb94577',
         'Reviewed v2 admission driver changed')
    need(sha(argv[4]) == argv[6] == wrapper['plan_sha256'], 'Phase execution plan differs')
    execution_plan = load(argv[4])
    need(execution_plan['schema'] == 'qwen4.w4a4-native-gate.v2' and
         execution_plan['execution'] == wrapper['execution'] and execution_plan['mode'] == wrapper['mode'], 'Phase execution owner/mode differs')
    for path, digest in execution_plan['pins'].items():
        need(sha(path) == digest, 'Pinned execution prerequisite changed: ' + path)
        files[path] = digest
    for path in (job_path, Path(argv[2]), Path(argv[4])): files[str(path)] = sha(path)
    checked = subprocess.run(argv + ['--check-only'], capture_output=True, text=True, timeout=180)
    need(checked.returncode == 0, 'Frozen cross-campaign CPU admission failed: ' + checked.stderr[-2000:])
    admission = json.loads(checked.stdout)
    need(admission['status'] == 'CPU_W4A4_NATIVE_GATE_ADMISSION_PASS' and admission['gpu_execution'] is False,
         'Unexpected phase CPU admission result')
    return {'execution': wrapper['execution'], 'plan_sha256': argv[6], 'job_sha256': terminal['job_sha256'],
            'parent_closure_sha256': wrapper['parent_closure_sha256'], 'cpu_admission': admission}


def run(a):
    need(sha(a.screen) == a.screen_sha256, 'Pinned short screen changed')
    screen = load(a.screen)
    for path, digest in screen['pins'].items(): need(sha(path) == digest, 'Pinned runtime/tools input changed: ' + path)
    sys.path.insert(0, str(Path(screen['tools']) / 'bench/qwen4_decode'))
    import qualify_spec as gate
    qplan = load(screen['qualification']); fixtures = load(qplan['fixtures']['path']); corpus = load(qplan['corpus']['path'])
    profile = a.profile
    need(qplan['numerical_transition']['kind'] == profile and
         qplan['numerical_transition']['environment_delta'] == {'STRATA_Q4_W4A4': PROFILES[profile][0]},
         'Explicit recompute profile differs from the frozen numerical target')
    base = gate.p.corpus_rows(corpus, 64, [qplan['base_index']])[0]['ids']
    other = gate.p.corpus_rows(corpus, 64, [qplan['other_index']])[0]['ids']
    files = {str(Path(a.screen)): a.screen_sha256, str(Path(__file__)): sha(__file__)}
    results = {}; provenance = {}
    for mode, directory, terminal_path in [('state', a.state_dir, a.state_job_result), ('capacity', a.capacity_dir, a.capacity_job_result)]:
        root = Path(directory); wrapper_path = root / 'receipt.private.json'; summary_path = root / 'native/summary.private.json'
        wrapper, summary, terminal = load(wrapper_path), load(summary_path), load(terminal_path)
        for path in (wrapper_path, summary_path, Path(terminal_path)): files[str(path)] = sha(path)
        need(not terminal['timed_out'] and terminal['cleanup_error'] is None and
             wrapper['native_returncode'] == 0 and wrapper['kfd_after'] == 'EMPTY' and wrapper['native_summary_sha256'] == sha(summary_path),
             'Native completion or owned cleanup differs')
        if profile != W4A4_PROFILE:
            wrapper_status = 'PASS_W4A4_OWN_TARGET_STATE_AND_ROLLBACK' if mode == 'state' else 'PASS_W4A4_350K_CAPACITY'
            need(terminal['returncode'] == 0 and wrapper['status'] == wrapper_status and 'error' not in wrapper and
                 wrapper.get('mode') == mode and
                 (wrapper.get('own_target_state_qualified') is True if mode == 'state' else wrapper.get('capacity_qualified') is True),
                 'This numerical profile requires its original passing native wrapper and terminal job')
        else:
            need(terminal['returncode'] == 1 and wrapper['status'] == 'FAIL_W4A4_NATIVE_GATE' and
                 wrapper['error'] == "RuntimeError('Observer scope differs')",
                 'Original wrapper failure was not solely the typed descriptor assertion')
        if profile == PHASE_PROFILE:
            provenance[mode] = phase_prerequisite(wrapper, terminal, terminal_path, files)
            need(provenance[mode]['execution'] == provenance['state']['execution'], 'State/capacity execution context differs')
        state = mode == 'state'; expected = 'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS' if state else 'NUMERICAL_CAPACITY_EXECUTED'
        need(summary['status'] == expected and summary['identity']['mode'] == mode, 'Native hardware qualification did not pass')
        descriptor = observer_descriptor(gate, summary['identity'], state)
        plan = summary['identity']['plan']; need(plan['numerical_transition'] == qplan['numerical_transition'], 'Native target declaration differs')
        need(plan['candidate'] == qplan['candidate'] and plan['reference']['source_commit'] == 'e12e899feb9d40353267c149f2876946aa184e56' and
             plan['reference']['elf_sha256'] == 'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2', 'Actual source/ELF binding differs')
        expected_arms = ['reference','candidate','forced-reject'] if state else ['reference','candidate']
        need([arm['arm'] for arm in summary['arms']] == expected_arms, 'Native arm inventory differs')
        parsed, rows = {}, 0
        for arm in summary['arms']:
            expected_cases = ({'actual/base':64} if arm['arm']=='forced-reject' else
                {'actual/base':64,'hot/live-append':64,'hot/detour':16,'hot/remount':32,'reset/control':32,
                 'stop/decode-control':64,'stop/decode':4096,'reset/after-decode':32,'stop/prefill':32,'reset/after-prefill':32}) if state else {'capacity/349000':16}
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
                raise RuntimeError('Unrecognized frozen case: ' + case)
            found, count = parse_arm(gate, root / 'native' / arm['arm'], arm, input_ids, state, files, profile)
            parsed[arm['arm']] = found; rows += count
            if state:
                need(arm['checks']['numerical_resident_banks']['math_identity'] == profile, 'State arm did not execute own W4A4 target')
                if arm['arm'] == 'reference': need(all(row['accept'] == row['offered'] == 0 for row in found.values()), 'Actual T1 reference offered drafts')
        checks = {}
        if state:
            checks = check_state(gate, parsed, root, base, files)
        else:
            for label in expected_arms:
                row = parsed[label]['capacity/349000']; need(row['prompt'] == row['read_n'] == 349000 and row['reused'] == 0 and row['cap'] == 16, 'Actual 350K capacity work missing')
            checks['matched_capacity_work'] = gate.numerical_policy.compare_work(parsed['reference']['capacity/349000'], parsed['candidate']['capacity/349000'], 16)
        results[mode] = {'hardware_status': expected, 'original_wrapper_status': wrapper['status'], 'original_job_returncode': terminal['returncode'],
                         'typed_observer': descriptor, 'raw_gdn_layer_witnesses': rows, 'arms': len(parsed),
                         'requests': sum(len(value) for value in parsed.values()), 'checks': checks,
                         'native_summary_sha256': sha(summary_path), 'original_receipts_unchanged': True}
    result = {'schema': 'qwen4.w4a4-runtime-recompute.v1', 'status': 'PASS_STATE_AND_350K_FROM_RAW', 'hardware': results,
              'files_sha256': files, 'gpu_execution': False, 'service_actions': False, 'original_wrapper_failures_retained': profile == W4A4_PROFILE,
              'quality_qualified': False, 'prefill_regression_resolved': False, 'production_qualified': False}
    if profile != W4A4_PROFILE:
        result.update(numerical_target=profile, original_passing_receipts_unchanged=True,
                      historical_per32_failed_receipts_untouched=True)
    if profile == PHASE_PROFILE: result['closed_prerequisite_and_execution'] = provenance
    out = Path(a.out)
    with out.open('x') as stream: json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'out': str(out), 'sha256': sha(out), 'files': len(files),
                      'state_requests': results['state']['requests'], 'raw_gdn_layer_witnesses': results['state']['raw_gdn_layer_witnesses']}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen','screen-sha256','state-dir','state-job-result','capacity-dir','capacity-job-result','out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--profile', choices=tuple(PROFILES), default=W4A4_PROFILE)
    run(parser.parse_args())
