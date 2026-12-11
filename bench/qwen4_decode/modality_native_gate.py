#!/usr/bin/env python3
"""Lease-owned image-original own-target/cache/transition gate; no quality inheritance.

The ordinary requests use the frozen whole-line native and full30-GDN readers.
The separate rebind-STOP reader retains their token/state/DONE accounting, but
uses a real bank-progress record as its trigger. It never manufactures PP lines
or changes an existing reader's cancellation contract.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
import uuid
import modality_bank_witness as M

SOURCE = 'c574f6f73562b55a31fa149c462a8dc1e9a32de2'
ELF = 'c73097319321bf675578ddde01c1134a722553e389db7ebba1cb7e24a831836d'
CONFIG = '71cd4cde6712954e5164fa44a2d8265795def5cfd893df67b13fc9abe302bc6d'
SELECTED = {'source_commit': 'e12e899feb9d40353267c149f2876946aa184e56',
    'elf_sha256': 'ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
    'config_sha256': '860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a'}
BENCH = '5a3a7cdc2edf3412e794d474408bdaf3dcfd2472'
REQUEST = 'f37edd2df2baac300e0e79f954470e3490853bcbd9312312e3ddf7cec70015c7'
FIXTURE = 'd0cbeebc8a4563d48e8114b68edf464f11d8b70c57d4e250e7a9d814dc45f772'


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def close_resources(resources, campaign, execution, owner):
    after = None
    try:
        # The pinned helper waits internally and raises on retained holders;
        # it does not expose a busy-status polling protocol.
        after = resources.campaign_kfd([0, 1, 2, 3], timeout=20)
        need(after['status'] == 'OWN_DEVICES_EMPTY', 'Modality gate left GPU holders')
        need(resources.validate_lease(campaign, campaign / 'lease-plan.private.json', execution['lease_plan_sha256']) == owner,
             'Campaign owner changed during modality gate')
        return {'kfd_after': after}
    except Exception as error:
        return {'status': 'FAIL_MODALITY_NATIVE_CLOSURE', 'kfd_after': after, 'closure_error': repr(error)}


def receive_rebind_stop(q, take, send, ids, cap, case, started, trigger):
    """Same native accounting, with only an observed in-progress bank STOP admitted."""
    row = {'case': case, 'n': len(ids), 'cap': cap, 'input_sha256': q.ids_sha(ids),
           'tokens': [], 'states': [], 'progress': [], 'events': [], 'stop': None}
    pending = first = done_at = None
    while True:
        at, line = take()
        line = line.rstrip('\r\n')
        if line.startswith(('ERR', 'FATAL', 'SERR')):
            raise RuntimeError(case + ': ' + line)
        if 'strata serve: STATE_HASH_OWNER ' in line:
            need('stderr_summary' not in row and pending is None, 'Unpaired/late owner state')
            pending = q.fields(line)
        elif 'strata serve: STATE_HASH ' in line:
            need('stderr_summary' not in row and pending is not None, 'Unpaired/late state')
            row['states'].append({'owner': pending, 'state': q.fields(line)})
            pending = None
        elif line.startswith('T '):
            need(done_at is None, 'Token after DONE')
            row['tokens'].append(int(line.split()[1]))
            first = first or at
        elif line.startswith('PP '):
            row['progress'].append(line.split()[1:])
        elif line.startswith('RESUME '):
            row['resume'] = int(line.split()[1])
        elif line.startswith('DONE '):
            need(done_at is None, 'Duplicate DONE')
            fields = line.split()
            need(len(fields) >= 16, 'Short native DONE')
            row.update(generated=int(fields[1]), prompt=int(fields[2]), pp_ms=float(fields[3]),
                tg_ms=float(fields[4]), finish=fields[5], accept=int(fields[6]), offered=int(fields[7]),
                reused=int(fields[8]), read_n=int(fields[14]), done=line, tail=q.fields(line))
            done_at = at
        elif q.SUMMARY_RE.match(line):
            need('stderr_summary' not in row and pending is None, 'Duplicate summary or unpaired owner')
            row['stderr_summary'] = line
        if any(text in line for text in ('conversation cache:', 'PP4_SNAPSHOT_VERIFY ', 'SNAPSHOT_VERIFY ')):
            row['events'].append(line)
        if done_at is not None and 'stderr_summary' in row:
            row['drain_ms'] = (at - started) / 1e6
            break
    need(pending is None and row['generated'] == len(row['tokens']) and row['prompt'] == len(ids),
         'Native rebind-STOP token accounting')
    need(row.get('resume', row['reused']) == row['reused'] and 0 <= row['accept'] <= row['offered'] and
         int(row['tail'].get('experts_streamed', -1)) == 0, 'Rebind-STOP reuse/draft/residency accounting')
    need(trigger is not None and set(trigger) == {'generation', 'layer', 'bank_record_ns', 'sent_ns'} and
         trigger['layer'] == 0 and trigger['bank_record_ns'] <= trigger['sent_ns'] <= done_at,
         'STOP was not sent from real first-owner rebind progress')
    need(row['finish'] == 'cancel' and row['generated'] == 0 and
         0 <= row['read_n'] < len(ids) - row['reused'], 'STOP missed the rebind/prefill boundary')
    need(all(math.isfinite(row[k]) and row[k] >= 0 for k in ('pp_ms', 'tg_ms')), 'Invalid STOP time')
    row.update(stop={'trigger': 'resident-rebind', **trigger}, output_sha256=q.ids_sha(row['tokens']),
        wall_ms=(done_at - started) / 1e6, first_ms=(first - started) / 1e6 if first else None,
        pp_tps=1000 * row['read_n'] / row['pp_ms'] if row['pp_ms'] else 0,
        tg_tps=1000 * row['generated'] / row['tg_ms'] if row['tg_ms'] else 0)
    q.check_states(row, True)
    return row


def native_class(gate):
    q = gate.q

    class Native(q.Native):
        def __init__(self, *args):
            super().__init__(*args)
            self.witness = M.Witness()
            self.stop_generation = None
            self.stop_trigger = None

        def take(self, until):
            at, line = super().take(until)
            event = self.witness.feed(line, at)
            if (event and event['kind'] == 'bank' and self.stop_generation == event['generation'] and
                    event['layer'] == 0 and self.stop_trigger is None):
                self.send('STOP')
                self.stop_trigger = {'generation': event['generation'], 'layer': event['layer'],
                    'bank_record_ns': at, 'sent_ns': time.monotonic_ns()}
            return at, line

        def ready(self, timeout=300):
            until = min(self.end, time.monotonic() + timeout)
            super().ready(timeout)
            while not self.witness.complete:
                _, line = self.take(until)
                need(not line.startswith(('ERR', 'FATAL')), 'Modality startup failed: ' + line.strip())
            need(len(self.witness.complete) == 1 and not self.witness.requests, 'Initial bank scope differs')

        def request(self, ids, cap, case, image=None, keys=None, pin=None, ckpt=1,
                    stop_generation=None, timeout=300):
            nrequests = len(self.witness.requests)
            ntransitions = len(self.witness.transitions)
            observer = gate.full_gdn_state.Observer()
            self.stop_generation, self.stop_trigger = stop_generation, None
            started = time.monotonic_ns()
            line = q.native_request_line(ids, cap, ckpt, None)
            if image is not None:
                line = line.replace('GEN ', 'GENI ', 1)
                head, _, tokens = line.rpartition(' ')
                if keys is not None:
                    need(len(keys) == 1 and re.fullmatch(r'[0-9a-f]{16}', keys[0]), 'Exact image key required')
                    head += ' img_keys=' + ','.join(keys)
                if pin is not None:
                    need(pin == 16, 'Only the admitted diagnostic prefix pin is allowed')
                    head += ' pin=' + str(pin)
                line = head + ' ' + image + ' ' + tokens
            self.send(line)
            until = time.monotonic() + timeout
            def take():
                item = self.take(until)
                observer.feed(item[1])
                return item
            if stop_generation is None:
                row = q.receive(take, self.send, ids, cap, case, True, None, started)
            else:
                # The trigger is assigned asynchronously by take(); pass its
                # final dictionary only when accounting reaches DONE+summary.
                class Trigger(dict):
                    pass
                observed = Trigger()
                def stopped_take():
                    result = take()
                    if self.stop_trigger is not None:
                        observed.update(self.stop_trigger)
                    return result
                row = receive_rebind_stop(q, stopped_take, self.send, ids, cap, case, started, observed)
            row = observer.finish(row)
            need(len(self.witness.requests) == nrequests + 1, 'Exactly one policy event per completed request required')
            policy = self.witness.requests[-1]
            need(policy['images'] == int(image is not None), 'Image signal/policy witness mismatch')
            transitions = self.witness.transitions[ntransitions:]
            need(len(transitions) <= 1, 'Multiple transitions in one request')
            if transitions:
                transition = transitions[0]
                need(transition['generation'] == policy['generation'] and
                     row['pp_ms'] + 0.2 >= transition['ms'] and row['wall_ms'] + 0.2 >= transition['ms'],
                     'Whole bank transition is absent from request prefill/wall cost')
            if stop_generation is not None:
                need(len(transitions) == 1 and policy['generation'] == stop_generation and self.stop_trigger is not None,
                     'STOP did not test a complete fresh bank transition')
                footer = self.witness.complete[stop_generation]
                need(self.stop_trigger['sent_ns'] < footer['at'] < transitions[0]['at'] < policy['at'],
                     'STOP was not delivered before complete bank/graph publication')
            row['modality'] = {'request': policy, 'transitions': transitions,
                'image_identity': 'supplied-key' if keys is not None else 'embedding-bytes' if image else None,
                'diagnostic_pin': pin}
            self.stop_generation = None
            return row

        def invalid_image(self, image, ids, expected):
            before = (len(self.witness.requests), len(self.witness.complete), len(self.witness.transitions))
            self.send('GENI 32 temperature=0 top_k=1 top_p=1 seed=1234 ckpt=1 ' + image + ' ' + ','.join(map(str, ids)))
            until = time.monotonic() + 30
            while True:
                _, line = self.take(until)
                need(not line.startswith(('T ', 'PP ', 'RESUME ', 'DONE ', 'FATAL', 'SERR')),
                     'Invalid image entered an inference request')
                need(before == (len(self.witness.requests), len(self.witness.complete), len(self.witness.transitions)),
                     'Invalid image changed the numerical/cache domain')
                if line.startswith('ERR '):
                    need(line.strip() == expected, 'Image rejection reason differs')
                    return {'error': line.strip(), 'counts': before, 'image_sha256': sha(image)}
    return Native


def fixture_admission(plan, q, base):
    root = Path(plan['image_fixture'])
    receipt, fixture = load(root / 'out/receipt.private.json'), load(root / 'out/fixture.private.json')
    need(sha(root / 'out/receipt.private.json') == FIXTURE, 'Exact CPU fixture result required')
    need(receipt['status'] == 'PASS_ACTUAL_CPU_IMAGE_FIXTURE' and receipt['encoder_cpu'] is True and
         receipt['gpu_devices_exposed'] is False and receipt['target_model_execution'] is False and
         receipt['service_actions'] is False and receipt['encoder_shutdown'] is True,
         'Actual CPU image fixture provenance is incomplete')
    for name, digest in receipt['files_sha256'].items():
        need(sha(root / 'out' / name) == digest, 'CPU image output changed: ' + name)
    need(fixture['request_sha256'] == receipt['request_sha256'] == REQUEST and
         fixture['selected_config_sha256'] == receipt['selected_config_sha256'] == SELECTED['config_sha256'] and
         fixture['max_tokens'] == 32 and fixture['image_keys'] == ['bca744cb09ea5011'] and
         len(fixture['ids']) == 91 and q.ids_sha(fixture['ids']) == fixture['input_ids_sha256'] and
         fixture['image_span'] == {'start': 34, 'tokens': 49, 'nx': 7, 'ny': 7, 'width': 2048},
         'Original fixed32 request/image geometry changed')
    need(fixture['checkpoint_root'] == 16 and base['ids'][:16] != fixture['ids'][:16],
         'Diagnostic pinned prefix must precede the image and differ from the unrelated actual text')
    raw = (root / 'out/image.sve').read_bytes()
    need(len(raw) == 20 + 49 * 2048 * 4 and struct.unpack('<5i', raw[:20]) == (0x31455653, 49, 7, 7, 2048),
         'Image payload header/extent differs')
    values = struct.unpack('<' + str(49 * 2048) + 'f', raw[20:])
    need(all(math.isfinite(x) for x in values) and values[0] != 0, 'Actual finite CPU embeddings required')
    derived = bytearray(raw)
    derived[20:24] = struct.pack('<f', -values[0])
    need((root / 'out/image-derived.sve').read_bytes() == derived and
         (root / 'out/image-truncated.sve').read_bytes() == raw[:-4] and
         (root / 'out/image-nonfinite.sve').read_bytes() == raw[:20] + struct.pack('<I', 0x7fc00000) + raw[24:],
         'Derived cache/invalid-payload fixtures differ from their exact declared operations')
    need(fixture['derived_finite_fixture']['actual_image_quality_claim'] is False,
         'Derived embeddings cannot stand in for the real image quality fixture')
    return fixture


def admit(a):
    need(sha(a.plan) == a.plan_sha256, 'Modality plan changed')
    plan = load(a.plan)
    need(plan['schema'] == 'qwen4.modality-native-gate.v1' and plan['driver_sha256'] == sha(__file__) and
         plan['witness_sha256'] == sha(M.__file__) and plan['tools_source_commit'] == BENCH,
         'Frozen modality/reader source identity differs')
    for path, digest in plan['pins'].items():
        need(sha(path) == digest, 'Pinned modality input changed: ' + path)
    tools = Path(plan['tools'])
    sys.path.insert(0, str(tools / 'bench/qwen4_decode'))
    import qualify_spec as gate
    q = gate.q
    q.clean_environment(os.environ)
    need('STRATA_SPEC_DEPTH' not in os.environ, 'Ambient depth observer not admitted')
    need(plan['image'] == q.IMAGE and plan['policy_identity'] == M.POLICY and plan['cap'] == 32 and
         plan['base_index'] == 2 and plan['selected_identity'] == SELECTED and
         plan['candidate']['source_commit'] == SOURCE and plan['candidate']['elf_sha256'] == ELF and
         plan['candidate']['config_sha256'] == CONFIG, 'Closed candidate/first-gate scope differs')
    profile = gate.checked_profile(plan['candidate'])
    selected = load(plan['selected_config'])
    need(sha(plan['selected_config']) == SELECTED['config_sha256'], 'Selected configuration changed')
    candidate = load(profile['config'])
    expected = json.loads(json.dumps(selected))
    need('STRATA_Q4_W4A4' not in expected['env'], 'Reference already carries an expert numerical profile')
    expected['env']['STRATA_Q4_W4A4'] = M.CONTROL
    need(candidate == expected, 'Modality must change exactly one explicit numerical control')
    need(profile['drafter'] == 'dflash2' and profile['spec'] == 8, 'Expected adaptive DFlash2 profile')
    for artifact in gate.policy.artifact_closure(plan['policy']):
        gate.p.pinned(artifact['path'], artifact['sha256'], 'DFlash2 artifact')
    corpus = load(gate.p.pinned(plan['corpus']['path'], plan['corpus']['sha256'], 'Actual AgentOps corpus'))
    gate.c.validate_corpus(corpus, plan['corpus']['render_config_sha256'])
    base = gate.p.corpus_rows(corpus, 32, [plan['base_index']])[0]
    need(base['effective_cap'] == 32, 'Actual text cap differs')
    fixture = fixture_admission(plan, q, base)
    for key, status in {'cpu_admission': 'PASS_SOURCE_BUILD_DEVICE_AND_CPU_POLICY',
                       'root_review': 'PASS_ROOT_MODALITY_SOURCE_BUILD_CLOSURE',
                       'native_review': 'PASS_SOURCE_REVIEW_NO_BLOCKER',
                       'tree_review': 'PASS_SOURCE_REVIEW_NO_BLOCKER'}.items():
        proof = load(plan[key])
        need(proof['status'] == status, 'Required source/build review is missing: ' + key)
        if 'source_commit' in proof:
            need(proof['source_commit'] == SOURCE, 'Review binds a different runtime')
    execution = plan['execution']
    need(set(execution) == {'campaign', 'lease_plan_sha256', 'binding_sha256'}, 'Exact execution context required')
    campaign = Path(execution['campaign'])
    lease, binding = load(campaign / 'lease-plan.private.json'), load(campaign / 'binding.private.json')
    need(sha(campaign / 'lease-plan.private.json') == execution['lease_plan_sha256'] and
         sha(campaign / 'binding.private.json') == execution['binding_sha256'] and
         lease['identity'] == binding['identity'] == SELECTED and lease['base'] == str(campaign),
         'Actual selected campaign binding differs')
    required = [Path(__file__).resolve(), Path(M.__file__).resolve(), Path(profile['binary']), Path(profile['config']),
        Path(plan['selected_config']), campaign / 'lease-plan.private.json', campaign / 'binding.private.json',
        campaign / 'campaign_resources.py', Path(plan['corpus']['path'])]
    required += [Path(plan[key]) for key in ('cpu_admission', 'root_review', 'native_review', 'tree_review')]
    required += [path for path in Path(plan['image_fixture']).rglob('*') if path.is_file()]
    required += list(tools.rglob('*.py'))
    required += [Path(x['path']) for x in gate.policy.artifact_closure(plan['policy'])]
    need(all(plan['pins'].get(str(path)) == sha(path) for path in required),
         'Every executable helper and actual fixture/prerequisite must be explicitly pinned')
    mounts = [str(Path(path).resolve(strict=True)) for path in plan['mounts']]
    need(all(Path(path).is_dir() for path in mounts), 'Explicit model mounts required')
    need(plan['startup_timeout'] == 300 and plan['request_timeout'] == 300 and plan['arm_timeout'] == 750,
         'Bounded firstgate timeouts changed')
    return plan, gate, profile, base, fixture, mounts


def run(a):
    plan, gate, profile, base, fixture, mounts = admit(a)
    q = gate.q
    if a.check_only:
        print(json.dumps({'status': 'CPU_MODALITY_NATIVE_ADMISSION_PASS', 'plan_sha256': a.plan_sha256,
            'source_commit': SOURCE, 'elf_sha256': ELF, 'prompt_tokens': 91, 'image_tokens': 49,
            'policy': M.POLICY, 'gpu_execution': False}, sort_keys=True))
        return
    execution = plan['execution']
    campaign = Path(execution['campaign'])
    resources = module('modality_gate_resources', campaign / 'campaign_resources.py')
    owner = resources.validate_lease(campaign, campaign / 'lease-plan.private.json', execution['lease_plan_sha256'])
    registry = resources.read_registry(campaign)
    need(os.environ.get('ROCR_VISIBLE_DEVICES') == '0,1,2,3' and len(registry['jobs']) == 1 and
         registry['jobs'][0]['resources'] == {'gpus': [0, 1, 2, 3], 'exclusive': True, 'labels': []} and
         resources.is_descendant(os.getpid(), registry['jobs'][0]['pid'], registry['jobs'][0]['start_ticks']),
         'Exclusive four-owner worker descendant required')
    gate.inherited_locks(plan['locks'])
    need(resources.campaign_kfd([0, 1, 2, 3])['status'] == 'OWN_DEVICES_EMPTY', 'Initial GPU holders remain')
    need(re.fullmatch(r'[A-Za-z0-9_.-]+', a.name), 'Safe campaign output name required')
    out = campaign / a.name
    out.mkdir(mode=0o700)
    result = {'schema': 'qwen4.modality-native-result.v1', 'status': 'RUNNING', 'plan_sha256': a.plan_sha256,
        'execution': execution, 'owner': owner, 'arms': [], 'quality_inherited': False,
        'quality_qualified': False, 'production_qualified': False, 'clean_performance_claim': False,
        'disk_state_scope': 'Existing PP4 SAVE/RESTORE refusal; no persistence extension'}
    Native = native_class(gate)
    references = {}
    image_dir = Path(plan['image_fixture']) / 'out'
    try:
        for arm in ('own-actual-t1', 'own-spec8'):
            armout = out / arm
            armout.mkdir(mode=0o700)
            args = gate.state_args(profile['args'], 'reference' if arm == 'own-actual-t1' else 'candidate')
            need(args[args.index('--prompt-cache-root') + 1] == '0',
                 'Implicit root checkpoints must stay disabled; image pin16 is explicit')
            env = dict(profile['env'], **gate.STATE_ENV, STRATA_STATE_HASH_GDN_FULL='1')
            if arm == 'own-actual-t1':
                for key in gate.MTP_ENV:
                    env.pop(key, None)
                env = gate.kernel_policy.state_reference_environment(env)
            label = uuid.uuid4().hex
            name = os.environ['QWEN4_LAB_NAME']
            command = gate.command(name, label, plan['image'], profile['binary'], args, env, mounts,
                                   [(str(image_dir), str(image_dir))])
            write(armout / 'resolved.private.json', {'source_commit': SOURCE, 'elf_sha256': ELF,
                'config_sha256': CONFIG, 'args': args, 'env': env, 'command': command,
                'diagnostic_scope': 'Explicit pin16 before first image, full state/snapshot observer; no clean timing claim'})
            native = None
            complete = False
            rows, checks = {}, {}
            try:
                native = Native(command, name, label, armout / 'native.private.log', plan['arm_timeout'])
                native.ready(plan['startup_timeout'])
                need(native.info.get('spec') == ('2' if arm == 'own-actual-t1' else '8'), 'Actual verifier width differs')
                write(armout / 'info.private.json', native.info)
                def gen(case, ids, leaf, generation, *, image=None, keys=None, pin=None, ckpt=1, cold=False, stop=False):
                    if case in references:
                        need(q.ids_sha(ids) == references[case]['input_sha256'], 'Own arm derived input differs')
                    row = native.request(ids, 32, case, image=image, keys=keys, pin=pin, ckpt=ckpt,
                        stop_generation=generation if stop else None, timeout=plan['request_timeout'])
                    event = row['modality']['request']
                    need(event['leaf'] == leaf and event['generation'] == generation, 'Wrong active numerical leaf')
                    if cold:
                        need(row['reused'] == 0, 'Expected full rebuild: ' + case)
                    if arm == 'own-actual-t1':
                        need(row['accept'] == row['offered'] == 0, 'Actual T1 arm offered draft tokens')
                    rows[case] = row
                    with (armout / 'requests.private.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
                    if case in references:
                        checks[case] = gate.compare_target(references[case], row, stop)
                    print(json.dumps({'arm': arm, 'case': case, 'generation': generation,
                        'leaf': leaf, 'generated': row['generated'], 'reused': row['reused'],
                        'pp_ms': row['pp_ms'], 'tg_ms': row['tg_ms']}, sort_keys=True), flush=True)
                    return row
                initial = gen('phase/base', base['ids'], M.PHASE, 0, ckpt=0, cold=True)
                ids, keys = fixture['ids'], fixture['image_keys']
                image = str(image_dir / 'image.sve')
                first = gen('original/image', ids, M.ORIGINAL, 1, image=image, keys=keys, pin=16, cold=True)
                append_ids = ids + first['tokens']
                append = gen('original/append', append_ids, M.ORIGINAL, 1, image=image, keys=keys, pin=16)
                need(append['reused'] == len(append_ids) - 1 and append['read_n'] == 1, 'Image append did not reuse committed prefix')
                sticky_ids = ids[:16] + base['ids'][-32:]
                need(fixture['image_pad'] not in sticky_ids, 'Sticky text fixture contains an image pad')
                sticky = gen('original/image-free-prefix', sticky_ids, M.ORIGINAL, 1)
                need(sticky['modality']['request']['compatible_prefix'] == 1 and sticky['reused'] >= 16,
                     'Image-free compatible prefix lost sticky original arithmetic')
                remount_ids = append_ids + append['tokens']
                remount = gen('original/remount', remount_ids, M.ORIGINAL, 1, image=image, keys=keys, pin=16)
                need(remount['reused'] == len(remount_ids) - 1 and remount['read_n'] == 1 and
                     any('conversation cache: parked ' in x for x in sticky['events']) and
                     any('conversation cache: restored ' in x for x in remount['events']), 'Image parked target was not restored')
                readbacks = [q.fields(x) for x in remount['events'] if 'PP4_SNAPSHOT_VERIFY ' in x]
                need({x.get('layers') for x in readbacks if x.get('readback') == 'ok'} ==
                     {'0:10', '10:20', '20:30', '30:40'}, 'All-owner image snapshot readback required')
                checks['parked_image_readbacks'] = readbacks
                hash_base = gen('original/hash-base', ids, M.ORIGINAL, 1, image=image, pin=16)
                hash_append_ids = ids + hash_base['tokens']
                hash_append = gen('original/hash-append', hash_append_ids, M.ORIGINAL, 1, image=image, pin=16)
                need(hash_append['reused'] == len(hash_append_ids) - 1 and hash_append['read_n'] == 1,
                     'Embedding-byte identity control did not reuse the original image')
                changed = gen('original/hash-changed', hash_append_ids + hash_append['tokens'], M.ORIGINAL, 1,
                              image=str(image_dir / 'image-derived.sve'), pin=16)
                need(changed['reused'] <= fixture['image_span']['start'] and changed['read_n'] > 49,
                     'Changed embedding bytes reused the prior image state')
                phase = gen('phase/unrelated', base['ids'], M.PHASE, 2, ckpt=0, cold=True)
                checks['phase_return_exact'] = gate.compare_target(initial, phase)
                invalid = {}
                for name, error in [('truncated', 'ERR short embeddings file'),
                                    ('nonfinite', 'ERR the image embeddings contain non-finite values')]:
                    invalid[name] = native.invalid_image(str(image_dir / ('image-' + name + '.sve')), ids, error)
                    control = gen('phase/after-invalid-' + name, base['ids'], M.PHASE, 2, ckpt=0, cold=True)
                    checks['unchanged_after_invalid_' + name] = gate.compare_target(initial, control)
                checks['invalid_images'] = invalid
                gen('original/stop-during-rebind', ids, M.ORIGINAL, 3, image=image, keys=keys, ckpt=0, cold=True, stop=True)
                reset = gen('phase/after-stop', base['ids'], M.PHASE, 4, ckpt=0, cold=True)
                checks['phase_reset_after_stop_exact'] = gate.compare_target(initial, reset)
                checks['unsupported_disk_state'] = [native.refusal(op, '/tmp/modality-refused.s2s') for op in ('SAVE', 'RESTORE')]
                witness = native.witness.result()
                need(len(witness['banks']) == 5 and len(witness['transitions']) == 4 and
                     len(witness['requests']) == len(rows) == 13, 'Complete intended transition/request inventory missing')
                checks['resident_banks'] = witness
                if arm == 'own-spec8':
                    accepted, offered = sum(x['accept'] for x in rows.values()), sum(x['offered'] for x in rows.values())
                    need(0 < accepted < offered, 'Actual accepted/rejected draft coverage missing')
                    checks['real_draft_coverage'] = {'accepted': accepted, 'offered': offered}
                    need(witness['banks'] == result['arms'][0]['checks']['resident_banks']['banks'],
                         'Actual-T1/spec arms have different resident payloads')
                complete = True
            finally:
                write(armout / 'result.private.json', {'complete': complete, 'rows': rows, 'checks': checks})
                if native is not None:
                    native.close(complete)
            need(sha(profile['binary']) == ELF, 'Runtime ELF changed during gate')
            result['arms'].append({'arm': arm, 'rows': rows, 'checks': checks})
            if arm == 'own-actual-t1':
                references = rows
        result.update(status='PASS_MODALITY_OWN_TARGET_TRANSITIONS_AND_CACHE',
            own_state_qualified=True, fixed32_http_quality_qualified=False, capacity_qualified=False,
            old_target_equality_claim=False, fatal_partial_failure_observed=False,
            stop_scope='Observed STOP before whole-bank footer; complete drain/rebind/readback/recapture then cancellation')
    except BaseException as error:
        result.update(status='FAIL_MODALITY_NATIVE_GATE', error=repr(error))
        raise
    finally:
        result.update(close_resources(resources, campaign, execution, owner))
        result['finished_ns'] = time.time_ns()
        write(out / 'receipt.private.json', result)
    print(json.dumps({'status': result['status'], 'out': str(out)}, sort_keys=True), flush=True)
    need(result['status'].startswith('PASS_'), 'Modality gate failed')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'plan-sha256', 'name'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--check-only', action='store_true')
    run(parser.parse_args())
