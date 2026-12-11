#!/usr/bin/env python3
"""CPU-only reparse of the frozen image-original first native gate.

Raw whole-line logs reproduce tokens, DONE work, all30 GDN state, resident
banks, cache events and transition milliseconds. Arrival-clock fields cannot
be reconstructed from a plain log: their originally recorded ordering is
checked separately and is explicitly not presented as a new measurement.
No native process, GPU operation or service action is started by this reader.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

DRIVER = '1e79c9e4102beb0227151b06d560fa6569798fd12b5a24eb0d8109baac0c7229'
WITNESS = '9d7eb828265916a25a742c4782a11788f07717fe5cdfbea8d42b36c2a24e56f5'
SOURCE = 'c574f6f73562b55a31fa149c462a8dc1e9a32de2'
ELF = 'c73097319321bf675578ddde01c1134a722553e389db7ebba1cb7e24a831836d'
CASES = ('phase/base', 'original/image', 'original/append', 'original/image-free-prefix',
    'original/remount', 'original/hash-base', 'original/hash-append', 'original/hash-changed',
    'phase/unrelated', 'phase/after-invalid-truncated', 'phase/after-invalid-nonfinite',
    'original/stop-during-rebind', 'phase/after-stop')


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def without_at(value):
    if isinstance(value, dict):
        return {k: without_at(v) for k, v in value.items() if k != 'at'}
    if isinstance(value, list):
        return [without_at(v) for v in value]
    return value


class LogReplay:
    """Line ordinal clock is only a parser input, never a hardware timestamp."""
    def __init__(self, path, gate, witness_module):
        self.lines = Path(path).read_text().splitlines(True)
        need(sum(line.startswith('READY ') for line in self.lines) == 1, 'Exactly one native READY required')
        self.position, self.sent, self.info = 0, [], {}
        self.witness = witness_module.Witness()
        self.stop_generation, self.stop_trigger = None, {}
        gate.q.Native.ready(self)
        while not self.witness.complete:
            _, line = self.take()
            need(not line.startswith(('ERR', 'FATAL')), 'Startup failure in raw log')
        need(len(self.witness.complete) == 1 and not self.witness.requests, 'Initial raw bank scope differs')

    def take(self, _until=None):
        need(self.position < len(self.lines), 'Incomplete native raw log')
        line = self.lines[self.position]
        self.position += 1
        at = self.position * 1000000
        event = self.witness.feed(line, at)
        if (event and event['kind'] == 'bank' and event['generation'] == self.stop_generation and
                event['layer'] == 0 and not self.stop_trigger):
            self.send('STOP')
            self.stop_trigger.update(generation=event['generation'], layer=0,
                bank_record_ns=at, sent_ns=at)
        return at, line

    def send(self, text):
        self.sent.append(text)

    def invalid(self, expected):
        before = [len(self.witness.requests), len(self.witness.complete), len(self.witness.transitions)]
        while True:
            _, line = self.take()
            need(not line.startswith(('T ', 'PP ', 'RESUME ', 'DONE ', 'FATAL', 'SERR')),
                 'Invalid payload entered inference in raw log')
            need(before == [len(self.witness.requests), len(self.witness.complete), len(self.witness.transitions)],
                 'Invalid payload changed the raw numerical/cache domain')
            if line.startswith('ERR '):
                need(line.strip() == expected, 'Raw invalid-payload refusal differs')
                return before


def input_ids(case, base, fixture, prior):
    ids = fixture['ids']
    if case.startswith('phase/'):
        return base['ids']
    if case in ('original/image', 'original/hash-base', 'original/stop-during-rebind'):
        return ids
    if case == 'original/append':
        return ids + prior['original/image']['tokens']
    if case == 'original/image-free-prefix':
        return ids[:16] + base['ids'][-32:]
    if case == 'original/remount':
        return ids + prior['original/image']['tokens'] + prior['original/append']['tokens']
    if case == 'original/hash-append':
        return ids + prior['original/hash-base']['tokens']
    if case == 'original/hash-changed':
        return ids + prior['original/hash-base']['tokens'] + prior['original/hash-append']['tokens']
    raise RuntimeError('Unknown frozen case')


def parse_arm(root, stored, G, gate, base, fixture, image_dir, files):
    q, M = gate.q, G.M
    for name in ('native.private.log', 'requests.private.jsonl', 'result.private.json',
                 'info.private.json', 'resolved.private.json'):
        path = root / name
        files[str(path)] = sha(path)
    arm_result = load(root / 'result.private.json')
    need(arm_result['complete'] is True and arm_result['rows'] == stored['rows'] and
         arm_result['checks'] == stored['checks'], 'Arm/wrapper recorded results differ')
    journal = [json.loads(line) for line in (root / 'requests.private.jsonl').read_text().splitlines()]
    need(tuple(row['case'] for row in journal) == CASES and set(stored['rows']) == set(CASES),
         'Exact ordered13-request inventory required')
    replay = LogReplay(root / 'native.private.log', gate, M)
    need(replay.info == load(root / 'info.private.json') and
         replay.info.get('spec') == ('2' if stored['arm'] == 'own-actual-t1' else '8'), 'Raw actual verifier identity differs')
    rows, invalid, checks, diagnostics = {}, {}, {}, []
    gdn_count = 0
    for saved in journal:
        case = saved['case']
        need(saved == stored['rows'][case] and saved['cap'] == 32, 'Journal/summary/cap differs')
        if case.startswith('phase/after-invalid-'):
            kind = case.removeprefix('phase/after-invalid-')
            error = {'truncated': 'ERR short embeddings file',
                     'nonfinite': 'ERR the image embeddings contain non-finite values'}[kind]
            counts = replay.invalid(error)
            old = stored['checks']['invalid_images'][kind]
            need(old['counts'] == counts and old['error'] == error and
                 old['image_sha256'] == sha(image_dir / ('image-' + kind + '.sve')), 'Recorded invalid refusal differs')
            invalid[kind] = dict(old)
        ids = input_ids(case, base, fixture, rows)
        need(q.ids_sha(ids) == saved['input_sha256'], 'Derived input tokens differ: ' + case)
        nrequests, ntransitions = len(replay.witness.requests), len(replay.witness.transitions)
        observer = gate.full_gdn_state.Observer()
        def take():
            item = replay.take()
            observer.feed(item[1])
            return item
        stopped = case == 'original/stop-during-rebind'
        replay.stop_generation, replay.stop_trigger = (3 if stopped else None), {}
        if stopped:
            rebuilt = G.receive_rebind_stop(q, take, replay.send, ids, 32, case, 1, replay.stop_trigger)
        else:
            rebuilt = q.receive(take, replay.send, ids, 32, case, True, None, 1)
        rebuilt = observer.finish(rebuilt)
        gdn_count += len(rebuilt['full_gdn_state']['layers'])
        need(len(replay.witness.requests) == nrequests + 1, 'Raw request-policy event inventory differs')
        event = replay.witness.requests[-1]
        transitions = replay.witness.transitions[ntransitions:]
        image = case.startswith('original/') and case != 'original/image-free-prefix'
        supplied = case in ('original/image', 'original/append', 'original/remount', 'original/stop-during-rebind')
        pin = 16 if image and not stopped else None
        modality = {'request': event, 'transitions': transitions,
            'image_identity': 'supplied-key' if supplied else 'embedding-bytes' if image else None,
            'diagnostic_pin': pin}
        need(without_at(modality) == without_at(saved['modality']), 'Raw policy/bank/identity scope differs: ' + case)
        captured = stored['checks']['resident_banks']
        need(saved['modality']['request'] == captured['requests'][nrequests] and
             saved['modality']['transitions'] == captured['transitions'][ntransitions:len(replay.witness.transitions)],
             'Recorded arrival metadata differs between journal and whole-arm witness')
        leaf = M.ORIGINAL if case.startswith('original/') else M.PHASE
        generation = (3 if stopped else 1) if leaf == M.ORIGINAL else (0 if case == 'phase/base' else 4 if case == 'phase/after-stop' else 2)
        need(event['leaf'] == leaf and event['generation'] == generation and event['images'] == int(image),
             'Wrong raw numerical leaf/generation/image signal')
        omit = {'wall_ms', 'first_ms', 'drain_ms', 'modality'}
        if stopped:
            omit.add('stop')
            need(saved['stop']['trigger'] == 'resident-rebind' and saved['stop']['generation'] == 3 and
                 saved['stop']['layer'] == 0 and rebuilt['stop']['generation'] == 3 and replay.sent[-1] == 'STOP',
                 'Observed STOP trigger scope differs')
            witness = stored['checks']['resident_banks']
            footer, transition, request = witness['complete'][3], saved['modality']['transitions'][0], saved['modality']['request']
            need(0 < saved['stop']['bank_record_ns'] <= saved['stop']['sent_ns'] < footer['at'] < transition['at'] < request['at'],
                 'Original captured STOP/whole-bank/graph-publication ordering differs')
        need({k: v for k, v in rebuilt.items() if k not in omit} ==
             {k: v for k, v in saved.items() if k not in omit}, 'Raw tokens/DONE/state/work/events differ: ' + case)
        need(len(transitions) <= 1, 'More than one transition per request')
        for transition in transitions:
            need(rebuilt['pp_ms'] + 0.2 >= transition['ms'] and math.isfinite(saved['wall_ms']) and
                 saved['wall_ms'] + 0.2 >= transition['ms'], 'Bank transition omitted from recorded request cost')
            diagnostics.append({'case': case, **without_at(transition), 'request_pp_ms': rebuilt['pp_ms'],
                'captured_request_wall_ms': saved['wall_ms']})
        if case.startswith('phase/') or stopped or case == 'original/image':
            need(rebuilt['reused'] == 0, 'Expected full prompt rebuild')
        if stored['arm'] == 'own-actual-t1':
            need(rebuilt['accept'] == rebuilt['offered'] == 0, 'Actual T1 offered draft work')
        rebuilt['modality'] = modality
        rows[case] = rebuilt
    for name in ('original/append', 'original/remount', 'original/hash-append'):
        need(rows[name]['read_n'] == 1 and rows[name]['reused'] == rows[name]['n'] - 1, 'Committed hot prefix reuse missing')
    sticky, remount = rows['original/image-free-prefix'], rows['original/remount']
    need(sticky['modality']['request']['compatible_prefix'] == 1 and sticky['reused'] >= 16 and
         any('conversation cache: parked ' in x for x in sticky['events']) and
         any('conversation cache: restored ' in x for x in remount['events']), 'Sticky or parked image path missing')
    readbacks = [q.fields(x) for x in remount['events'] if 'PP4_SNAPSHOT_VERIFY ' in x]
    need({x.get('layers') for x in readbacks if x.get('readback') == 'ok'} ==
         {'0:10', '10:20', '20:30', '30:40'}, 'All4 parked-state owner readbacks missing')
    changed = rows['original/hash-changed']
    need(changed['reused'] <= fixture['image_span']['start'] and changed['read_n'] > 49, 'Changed embeddings reused image state')
    checks['parked_image_readbacks'] = readbacks
    checks['phase_return_exact'] = gate.compare_target(rows['phase/base'], rows['phase/unrelated'])
    for kind in ('truncated', 'nonfinite'):
        checks['unchanged_after_invalid_' + kind] = gate.compare_target(rows['phase/base'], rows['phase/after-invalid-' + kind])
    checks['invalid_images'] = invalid
    checks['phase_reset_after_stop_exact'] = gate.compare_target(rows['phase/base'], rows['phase/after-stop'])
    checks['unsupported_disk_state'] = [q.Native.refusal(replay, command, '/tmp/modality-refused.s2s') for command in ('SAVE', 'RESTORE')]
    witness = replay.witness.result()
    need(len(witness['banks']) == 5 and len(witness['transitions']) == 4 and len(witness['requests']) == 13 and
         without_at(witness) == without_at(stored['checks']['resident_banks']), 'Whole raw resident witness differs')
    checks['resident_banks'] = witness
    if stored['arm'] == 'own-spec8':
        accepted, offered = sum(x['accept'] for x in rows.values()), sum(x['offered'] for x in rows.values())
        need(0 < accepted < offered, 'Actual acceptance/rejection coverage missing')
        checks['real_draft_coverage'] = {'accepted': accepted, 'offered': offered}
    need(sum(line.startswith('DONE ') for line in replay.lines) == 13 and
         sum(line.startswith('ERR ') for line in replay.lines) == 2 and
         not any(line.startswith(('T ', 'DONE ', 'ERR ', 'FATAL', 'QWEN4_MODALITY_', 'strata serve: STATE_HASH'))
                 for line in replay.lines[replay.position:]), 'Unassigned raw request/state/policy/error')
    return rows, checks, gdn_count, diagnostics


def run(a):
    plan_path, terminal_path = Path(a.plan), Path(a.job_result)
    need(sha(plan_path) == a.plan_sha256 and terminal_path.name.endswith('.result.json'), 'Pinned plan/terminal path differs')
    terminal = load(terminal_path)
    job_path = terminal_path.with_name(terminal_path.name[:-len('.result.json')] + '.json')
    started_path = terminal_path.with_name(terminal_path.name[:-len('.result.json')] + '.started.json')
    job, started, plan = load(job_path), load(started_path), load(plan_path)
    need(terminal['returncode'] == 0 and terminal['timed_out'] is False and terminal['cleanup_error'] is None and
         terminal['job_sha256'] == started['job_sha256'] == sha(job_path), 'Original worker terminal/binding is not passing')
    need(job['resources'] == {'gpus': [0, 1, 2, 3], 'exclusive': True} and
         started['resources'] == {'gpus': [0, 1, 2, 3], 'exclusive': True, 'labels': []}, 'Exclusive actual resource scope differs')
    argv = job['argv']
    need(argv.count('--plan') == argv.count('--plan-sha256') == 1 and
         argv[argv.index('--plan') + 1] == str(plan_path) and
         argv[argv.index('--plan-sha256') + 1] == a.plan_sha256 and
         job['script_sha256'] == sha(argv[2]) == plan['driver_sha256'] == DRIVER and
         plan['witness_sha256'] == WITNESS, 'Original driver/plan/witness binding differs')
    files = {str(plan_path): a.plan_sha256, str(job_path): sha(job_path), str(started_path): sha(started_path),
        str(terminal_path): sha(terminal_path), str(Path(__file__).resolve()): sha(__file__)}
    for pins in (plan['pins'], job['pins']):
        for path, digest in pins.items():
            need(sha(path) == digest, 'Original prerequisite changed: ' + path)
            files[path] = digest
    sys.path.insert(0, str(Path(argv[2]).parent))
    spec = importlib.util.spec_from_file_location('frozen_modality_native_gate', argv[2])
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    need(sha(G.M.__file__) == WITNESS and G.SOURCE == SOURCE and G.ELF == ELF, 'Frozen mathematical runtime identity differs')
    admitted, gate, profile, base, fixture, mounts = G.admit(a)
    need(admitted == plan, 'CPU admission read a different plan')
    root = Path(a.raw_dir)
    receipt_path = root / 'receipt.private.json'
    receipt = load(receipt_path)
    files[str(receipt_path)] = sha(receipt_path)
    need(receipt['status'] == 'PASS_MODALITY_OWN_TARGET_TRANSITIONS_AND_CACHE' and
         receipt['plan_sha256'] == a.plan_sha256 and receipt['execution'] == plan['execution'] and
         receipt['kfd_after']['status'] == 'OWN_DEVICES_EMPTY' and 'error' not in receipt and 'closure_error' not in receipt,
         'Original native gate or owned cleanup did not pass')
    need(receipt['own_state_qualified'] is True and receipt['fixed32_http_quality_qualified'] is False and
         receipt['capacity_qualified'] is False and receipt['quality_qualified'] is False and
         receipt['production_qualified'] is False and receipt['clean_performance_claim'] is False and
         receipt['fatal_partial_failure_observed'] is False, 'Original first-gate scope was widened')
    need([arm['arm'] for arm in receipt['arms']] == ['own-actual-t1', 'own-spec8'], 'Own arm inventory differs')
    parsed, results, total_gdn = {}, {}, 0
    for arm in receipt['arms']:
        label = arm['arm']
        resolved = load(root / label / 'resolved.private.json')
        expected_args = gate.state_args(profile['args'], 'reference' if label == 'own-actual-t1' else 'candidate')
        expected_env = dict(profile['env'], **gate.STATE_ENV, STRATA_STATE_HASH_GDN_FULL='1')
        if label == 'own-actual-t1':
            for key in gate.MTP_ENV:
                expected_env.pop(key, None)
            expected_env = gate.kernel_policy.state_reference_environment(expected_env)
        need(resolved['args'] == expected_args and resolved['env'] == expected_env and
             resolved['source_commit'] == SOURCE and resolved['elf_sha256'] == ELF and
             resolved['config_sha256'] == G.CONFIG, 'Actual resolved own-arm configuration differs')
        command = resolved['command']
        owners = [x.removeprefix('qwen4.qualification.owner=') for x in command if x.startswith('qwen4.qualification.owner=')]
        need(command.count('--name') == 1 and len(owners) == 1, 'Actual owned command identity is ambiguous')
        image_dir = Path(plan['image_fixture']) / 'out'
        need(command == gate.command(command[command.index('--name') + 1], owners[0], plan['image'], profile['binary'],
             expected_args, expected_env, mounts, [(str(image_dir), str(image_dir))]), 'Actual owned native command differs')
        rows, checks, gdn_count, diagnostics = parse_arm(root / label, arm, G, gate, base, fixture, image_dir, files)
        if label == 'own-spec8':
            for case in CASES:
                checks[case] = gate.compare_target(parsed['own-actual-t1'][case], rows[case], case == 'original/stop-during-rebind')
            need(checks['resident_banks']['banks'] == receipt['arms'][0]['checks']['resident_banks']['banks'],
                 'Own arms have different resident payloads')
        need(without_at(checks) == without_at(arm['checks']), 'Recomputed own-state/cache checks differ')
        parsed[label] = rows
        total_gdn += gdn_count
        results[label] = {'requests': len(rows), 'raw_full_gdn_layer_witnesses': gdn_count,
            'bank_generations': len(checks['resident_banks']['banks']), 'whole_bank_transitions': len(diagnostics),
            'bank_layer_records': sum(len(x) for x in checks['resident_banks']['banks']),
            'verified_payload_bytes_across_generations': sum(x['verified_bytes'] for x in checks['resident_banks']['complete']),
            'checks': without_at(checks), 'transition_cost_diagnostic': diagnostics}
    result = {'schema': 'qwen4.modality-native-recompute.v1', 'status': 'PASS_MODALITY_NATIVE_FROM_RAW',
        'source_commit': SOURCE, 'elf_sha256': ELF, 'policy_identity': G.M.POLICY,
        'hardware_receipt_sha256': sha(receipt_path), 'hardware': results,
        'raw_requests': sum(x['requests'] for x in results.values()), 'raw_full_gdn_layer_witnesses': total_gdn,
        'clock_scope': {'raw_transition_ms_and_DONE_ms_reparsed': True,
            'plain_log_replay_clock': 'Line ordinals for parser control only; not a hardware measurement',
            'original_STOP_arrival_order_checked': True, 'arrival_timestamps_rederived_from_plain_log': False,
            'captured_request_wall_ms_rederived_from_plain_log': False},
        'quality_qualified': False, 'capacity_qualified': False, 'production_qualified': False,
        'clean_performance_claim': False, 'fatal_partial_failure_observed': False,
        'gpu_execution': False, 'service_actions': False, 'original_receipts_unchanged': True,
        'files_sha256': files}
    with Path(a.out).open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'out': a.out, 'sha256': sha(a.out),
        'files': len(files), 'requests': result['raw_requests'], 'gdn': total_gdn}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'plan-sha256', 'raw-dir', 'job-result', 'out'):
        parser.add_argument('--' + name, required=True)
    run(parser.parse_args())
