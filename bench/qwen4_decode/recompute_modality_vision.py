#!/usr/bin/env python3
"""CPU raw closure of the distinct image-original fixed32 HTTP pair."""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def raw_observation(directory, root, row, observed, protocol):
    transport = load(directory / 'probe-transport.stdout.private.log')
    transport_receipt = load(directory / 'probe-transport.private.json')
    need(transport['exit_code'] in (0, 1)
         and transport['exit_code'] == transport_receipt['exit_code'], 'Probe infrastructure failed')
    need(set(transport['files']) == set(transport_receipt['files_sha256']), 'Transport inventory differs')
    for filename, item in transport['files'].items():
        need(Path(filename).name == filename, 'Invalid transport filename')
        raw = base64.b64decode(item['base64'], validate=True)
        need(hashlib.sha256(raw).hexdigest() == item['sha256'] ==
             transport_receipt['files_sha256'][filename] == sha(directory / filename),
             'Transport/raw mismatch: ' + filename)
    response = load(directory / 'response.private.json')
    parsed = protocol.parse_sse(io.BytesIO((directory / 'response.sse').read_bytes()), lambda: 0.0)
    for key in ('message', 'finish_reason', 'usage', 'timings', 'model'):
        need(parsed[key] == response[key], 'Raw SSE/parsed response differs: ' + key)
    wire = (directory / 'request-body.json').read_bytes()
    expected_wire = protocol.encoded(observed.fixed_request(response['model'], (root / 'red224.png').read_bytes()))
    need(wire == expected_wire and response['request_sha256'] == hashlib.sha256(wire).hexdigest(),
         'Original request bytes differ')
    health = load(directory / 'health.private.json')
    need(all(health.get(k) is True for k in ('loaded', 'api_key', 'images')), 'Vision health differs')
    before, after = (load(directory / ('metrics-' + suffix + '.private.json')) for suffix in ('before', 'after'))
    need(before['totals']['requests'] == 0, 'Fresh-process history differs')
    observation = protocol.observe_turn(response, before, after)
    need(observation == load(directory / 'observation.private.json')
         and observation['reused_tokens'] == 0, 'Raw accounting differs')
    color = bool(observed.color_predicate(response))
    streaming = all((observation['history'].get(k) or 0) == 0 for k in ('ram_blobs', 'file_blobs', 'file_mb'))
    verdict = load(directory / 'result.private.json')
    status = 'PASS' if color and streaming else 'FAIL'
    need(verdict == row['verdict'] and verdict['max_tokens'] == 32
         and verdict['status'] == status and transport['exit_code'] == (0 if status == 'PASS' else 1)
         and verdict['original_color_predicate_passed'] == color and verdict['no_expert_streaming'] == streaming
         and verdict['observation'] == observation and verdict['finish_reason'] == response['finish_reason']
         and verdict['response_sha256'] == sha(directory / 'response.private.json')
         and verdict['raw_sse_sha256'] == sha(directory / 'response.sse')
         and verdict['request_wire_sha256'] == sha(directory / 'request-body.json'), 'Recomputed verdict differs')
    return wire, observation, verdict, status, response


def recompute(plan_path, plan_sha, run, job_path, job_sha):
    plan_path, run, job_path = map(lambda p: Path(p).resolve(), (plan_path, run, job_path))
    need(sha(plan_path) == plan_sha and sha(job_path) == job_sha, 'Plan/job pin differs')
    plan, job = load(plan_path), load(job_path)
    immutable = plan['schema'] == 'qwen4.modality-immutable-fixed32-plan.v1'
    if immutable:
        need((plan_sha, job_sha) == ('54188ba8f112278f78535387bb4ba7647aa7c4112120bcff5b6e44fd22c7de88',
                                    'e279173e42e8d92357c7b8e327df86055eb4ee28b3d6a2444ad508d29b1027a8'),
             'Only the frozen R16 immutable pair is supported')
    need((immutable or plan['schema'] == 'qwen4.modality-paired-red224-plan.v1') and plan['max_tokens'] == 32
         and plan['pair_order'] == ['e12', 'modality'] and plan['production_promotion'] is False,
         'Only the original fixed32 diagnostic is supported')
    need(plan['history'] == 'fresh-process-no-preceding-inference', 'History scope differs')
    need(run.name == job_path.stem and run.parent == job_path.parent.parent,
         'Run/job location differs')
    need(job['resources'] == {'gpus': [0, 1, 2, 3], 'exclusive': True}
         and job['timeout_seconds'] == plan['job_timeout_seconds'], 'Job resources differ')
    need(job['argv'][job['argv'].index('--plan') + 1] == str(plan_path)
         and job['argv'][job['argv'].index('--plan-sha256') + 1] == plan_sha,
         'Job does not bind this plan')
    inventory = {str(plan_path): plan_sha, str(job_path): job_sha,
                 str(Path(__file__).resolve()): sha(__file__)}
    for source in (plan['pins'], job['pins']):
        for path, expected in source.items():
            need(sha(path) == expected, 'Input pin differs: ' + path)
            need(path not in inventory or inventory[path] == expected, 'Conflicting pin: ' + path)
            inventory[path] = expected
    result_path = job_path.with_suffix('.result.json')
    started_path = job_path.with_suffix('.started.json')
    result, started = load(result_path), load(started_path)
    need(result['job_sha256'] == started['job_sha256'] == job_sha
         and result['returncode'] == 0 and result['timed_out'] is False
         and result['cleanup_error'] is None and result['stop_reason'] is None,
         'Worker did not complete with clean ownership')
    need(result['resources'] == started['resources'] ==
         {'gpus': [0, 1, 2, 3], 'exclusive': True, 'labels': []}, 'Normalized resources differ')
    files = sorted(p for p in run.rglob('*') if p.is_file()) + [result_path, started_path]
    need(not any(p.is_symlink() for p in files), 'Raw evidence must be regular files')
    for p in files:
        inventory[str(p)] = sha(p)
    root = plan_path.parent
    for name in ('vision_observed_probe.py', 'modality_bank_witness.py', 'run_paired.py'):
        need(str(root / name) in inventory, 'Unpinned reader dependency: ' + name)
    sys.path.insert(0, str(root))
    observed = module('fixed32_observed', root / 'vision_observed_probe.py')
    protocol = observed.load_protocol(root)
    driver = module('modality_fixed32_driver', root / 'run_paired.py')
    admitted, _, _ = driver.admission(argparse.Namespace(plan=str(plan_path), plan_sha256=plan_sha, name=run.name, check_only=True,
        lease_plan=str(run.parent / 'lease-plan.private.json'), lease_plan_sha256=plan['lease_plan_sha256'],
        binding_sha256=plan['binding_sha256']))
    need(admitted == run.parent, 'Frozen driver campaign admission differs')
    receipt = load(run / 'receipt.private.json')
    need(receipt['schema'] == 'qwen4.modality-paired-red224-result.v1'
         and receipt['status'] == 'COMPLETE_MODALITY_PAIRED_FIXED32_DIAGNOSTIC'
         and receipt['plan_sha256'] == plan_sha and receipt['history'] == plan['history']
         and receipt['production_promotion'] is False, 'Result scope differs')
    need(receipt['selected_identity'] == plan['selected_identity']
         and receipt['candidate_identity'] == plan['candidate_identity'] and receipt['policy_identity'] == plan['policy_identity'], 'Runtime identity differs')
    need(receipt['kfd_after']['status'] == 'OWN_DEVICES_EMPTY'
         and receipt['kfd_after']['physical_devices'] == [0, 1, 2, 3]
         and receipt['kfd_after']['other_owned_holders'] == [], 'Owned KFD closure differs')
    arms = []
    wires = []
    for index, name in enumerate(plan['pair_order']):
        directory = run / name
        row = load(directory / 'arm.private.json')
        need(row == receipt['arms'][index] and row['arm'] == name
             and row['status'] == 'COMPLETE' and row['owned_cleanup'] is True
             and row['production_selected'] is False, 'Arm or cleanup differs')
        expected_identity = plan['selected_identity' if name == 'e12' else 'candidate_identity']
        need(row['identity'] == expected_identity, 'Arm identity differs')
        need(load(directory / 'binding-before.private.json') == load(directory / 'binding-after.private.json'),
             'Process/config binding changed during request')
        wire, observation, verdict, status, response = raw_observation(directory, root, row, observed, protocol)
        wires.append(wire)
        transition_cost = None
        if name == 'modality':
            for label, after_request in [('startup', False), ('after', True)]:
                logname = 'modality-bank-' + label + '.private.log'
                bankname = 'modality-banks-' + label + '.private.json'
                banks = driver.bank_scope((directory / logname).read_text(), plan, after_request)
                # JSON serializes the strict witness's integer generation keys as strings.
                if immutable:
                    banks = json.loads(json.dumps(banks, allow_nan=False))
                need(banks == load(directory / bankname), 'Raw modality whole-bank witness differs')
            transition = banks['transitions'][0]
            need(observation['prefill_ms'] + .2 >= transition['ms'] and
                 observation['http_s'] * 1000 + .2 >= transition['ms'],
                 'Full rebind cost is absent from HTTP request accounting')
            transition_cost = {'transition_ms': transition['ms'], 'request_prefill_ms': observation['prefill_ms'],
                'http_s': observation['http_s'], 'request_includes_whole_transition': True}
            need(transition_cost == row['transition_cost'], 'Recorded transition cost differs')
        arms.append({'arm': name, 'identity': expected_identity, 'status': status,
                     'finish_reason': response['finish_reason'], 'content': response['message'].get('content'),
                     'response_sha256': sha(directory / 'response.private.json'), 'sse_sha256': sha(directory / 'response.sse'),
                     'request_sha256': sha(directory / 'request-body.json'), 'observation': observation,
                     'transition_cost': transition_cost,
                     'owned_cleanup': True})
    need(wires[0] == wires[1] and hashlib.sha256(wires[0]).hexdigest() == plan['request_wire_sha256'] and
         arms[0]['observation']['fresh_tokens'] == arms[1]['observation']['fresh_tokens'] == 91,
         'Paired request work differs')
    need(receipt['decision']['e12'] == arms[0]['status'] and receipt['decision']['modality'] == arms[1]['status']
         and receipt['decision']['original_phase_failure_retained'] is True and
         receipt['decision']['quality_inherited'] is False and receipt['decision']['production_qualified'] is False,
         'Pair decision differs')
    for path, expected in inventory.items():
        need(sha(path) == expected, 'Evidence changed during reparse: ' + path)
    return {'schema': 'qwen4.modality-fixed32-raw-closure.v1', 'status': 'RAW_RECOMPUTATION_PASS',
            'recompute_source_sha256': sha(__file__),
            'plan_sha256': plan_sha, 'job_sha256': job_sha, 'receipt_sha256': sha(run / 'receipt.private.json'),
            'decision': receipt['decision'], 'arms': arms, 'history': plan['history'], 'max_tokens': 32,
            'input_and_raw_files_sha256': inventory, 'rehashed_files': len(inventory),
            'timing_scope': 'Native timings and work reparse exactly; HTTP arrival timestamps are retained measurements, not reconstructed from SSE.',
            'production_qualification': False, 'original_phase_failure_retained': True,
            'capacity_qualified': False, 'real_agentops_quality_qualified': False, 'quality_inherited': False,
            'diagnostic_limit': 'Visible output trajectory within32 tokens; no conclusion about later color recognition.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--job-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    need(not a.out.exists() and not a.out.resolve().is_relative_to(a.run.resolve()), 'Output must be fresh and outside immutable run')
    result = recompute(a.plan, a.plan_sha256, a.run, a.job, a.job_sha256)
    with a.out.open('x') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'decision': result['decision'], 'rehashed_files': result['rehashed_files'],
                      'output_sha256': sha(a.out)}, sort_keys=True))


if __name__ == '__main__':
    main()
