"""Explicit head-only model revision and independent no-drafter reference.

Old-target measurements are a performance baseline, never an output oracle for
the corrected target. The original raw T1 replay is retained even when its
comparison against the old model says MISMATCH. A new package freezes those
actual T1 responses, with their provenance, before DFlash qualification.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import stat

import agentops_spec_policy as S

need = S.need
PROFILE = 'qwen4-dflash2-multilingual-head-v1'
T1_PROFILE = 'qwen4-multilingual-head-t1-reference-v1'
PRODUCTION_KIND = 'qwen4-dflash2-head-production-v1'
REFERENCE_KIND = 'qwen4-same-head-t1-reference-v1'
GRAFT = {
    'kind': 'qwen4-head-only-graft', 'tensor': 'output.weight',
    'offset': 22180469888, 'bytes': 540344320, 'gguf_bytes': 23070448768,
    'old_head_sha256': 'c0bd8d532ca57258b513c9319e69cbdb4e0c712213e18c830cceca0ce0b3d29b',
    'new_head_sha256': '6fc026f3bfdd53dff47dd16dc8258ba514c9687a55de462c41ba44c762dbe26d',
    'unchanged_bytes': {
        'prefix_sha256': 'e76464461532bfd2b3131ad81ebe87016d9b1bc42ec6f4051ae07c1d8e2a909e',
        'suffix_sha256': 'aa1d105e71b561bb0ae806f2bf5cebbfa5971b9033dc00b0937b9e6e77ca67de'},
    'tensor_count': 1021, 'non_head_bytes_equal': True,
    'metadata_tokenizer_directory_equal': True,
}


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(',', ':')) + '\n').encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def load(path):
    p = Path(path)
    need(p.is_file() and not p.is_symlink() and p.stat().st_size <= 16 << 20,
         'Bounded immutable JSON required')
    return json.loads(p.read_bytes())


def safe_path(path):
    need(isinstance(path, str) and re.fullmatch(r'/[A-Za-z0-9_./-]+', path) and
         '..' not in Path(path).parts, 'Absolute safe artifact path required')
    return path


def identity(path):
    p = Path(path); s = p.lstat()
    need(stat.S_ISREG(s.st_mode) and not p.is_symlink(), 'Regular model artifact required')
    return {key: getattr(s, 'st_' + key) for key in ('dev', 'ino', 'size', 'mtime_ns', 'ctime_ns')}


def pin(row):
    need(set(row) == {'path', 'sha256'} and re.fullmatch('[0-9a-f]{64}', row['sha256']), 'Explicit artifact pin required')
    safe_path(row['path']); load(row['path'])
    need(sha(row['path']) == row['sha256'], 'Head provenance artifact changed')


def transition(value):
    need(isinstance(value, dict) and set(value) == {'kind', 'reference_target', 'candidate_target', 'graft', 'proof'} and
         value['kind'] == PROFILE, 'Explicit supported head-only transition required')
    a, b = [safe_path(value[k]) for k in ('reference_target', 'candidate_target')]
    need(a != b, 'Head update must use a separate immutable target')
    for key in ('graft', 'proof'):
        row = value[key]
        need(isinstance(row, dict) and set(row) == {'path', 'sha256'} and
             re.fullmatch('[0-9a-f]{64}', row['sha256']), 'Head evidence pin required')
        safe_path(row['path'])
    return {'STRATA_DFLASH2_TARGET': b}


def verify_graft(reference, candidate, graft_path, out):
    """One CPU pass per immutable GGUF; no inference and no donor download."""
    graft = load(graft_path)
    need(all(graft.get(k) == v for k, v in GRAFT.items()), 'Unexpected Global v3.2 graft identity')
    files = {}
    for role, name in (('reference', reference), ('candidate', candidate)):
        safe_path(name); before = identity(name)
        need(before['size'] == GRAFT['gguf_bytes'], 'GGUF length differs')
        pieces = [('prefix_sha256', GRAFT['offset']), ('head_sha256', GRAFT['bytes']),
                  ('suffix_sha256', GRAFT['gguf_bytes'] - GRAFT['offset'] - GRAFT['bytes'])]
        digests = {}
        with Path(name).open('rb') as f:
            for label, count in pieces:
                h = hashlib.sha256()
                while count:
                    block = f.read(min(count, 8 << 20)); need(block, 'Truncated GGUF')
                    h.update(block); count -= len(block)
                digests[label] = h.hexdigest()
            need(not f.read(1), 'GGUF trailing bytes differ')
        need(identity(name) == before, 'GGUF changed during full verification')
        expected = dict(GRAFT['unchanged_bytes'], head_sha256=GRAFT['old_head_sha256' if role == 'reference' else 'new_head_sha256'])
        need(digests == expected, 'Head or non-head bytes differ from the qualified graft')
        files[role] = {'path': name, 'identity': before, 'regions': digests}
    result = {'kind': 'qwen4-verified-head-graft-v1', 'status': 'ALL_BYTES_VERIFIED',
              'graft_sha256': sha(graft_path), 'files': files, 'gpu_execution': False,
              'scope': 'Every byte: shared prefix, explicit old/new Q8_0 head, shared suffix'}
    with Path(out).open('xb') as f: f.write(encoded(result))
    return result


def validate_files(value):
    transition(value)
    for key in ('graft', 'proof'): pin(value[key])
    graft, proof = [load(value[k]['path']) for k in ('graft', 'proof')]
    need(all(graft.get(k) == v for k, v in GRAFT.items()), 'Pinned Global v3.2 graft differs')
    need(proof.get('kind') == 'qwen4-verified-head-graft-v1' and proof.get('status') == 'ALL_BYTES_VERIFIED' and
         proof.get('graft_sha256') == value['graft']['sha256'] and proof.get('gpu_execution') is False,
         'Complete CPU head and unchanged-byte proof required')
    for role, key in (('reference', 'reference_target'), ('candidate', 'candidate_target')):
        row = proof['files'][role]
        expected = dict(GRAFT['unchanged_bytes'], head_sha256=GRAFT['old_head_sha256' if role == 'reference' else 'new_head_sha256'])
        need(row['path'] == value[key] and row['identity']['size'] == GRAFT['gguf_bytes'] and
             row['regions'] == expected and identity(row['path']) == row['identity'],
             'Verified immutable model file was replaced or changed')
    return proof


def config_transition(base, candidate, policy, value, reference_only=False):
    delta = transition(value)
    need(type(reference_only) is bool, 'Reference-only flag must be Boolean')
    artifact = S.artifact_closure(policy)[0]
    need(base.get('exe') == '/qualified-strata' and base.get('log') == '/dev/stderr', 'Selected executable/log differs')
    args, env = base['args'], base['env']
    for key, expected in (('--spec', '8'), ('--pipeline-windows', '0'), ('--prompt-cache', '0'),
                          ('--max-context', '350000'), ('--kv', 'int8'), ('--adapt-every', '0')):
        need(S.option(args, key) == expected, 'Head baseline runtime policy differs')
    need(not {'--mtp', '--mtp-window', '--native-head-gguf'} & set(args), 'Head update excludes auxiliary target/MTP overrides')
    for key in ('--suffix-draft', '--lookup-chain'):
        if key in args: need(S.option(args, key) == '0', 'Plain T1 reference excludes lookup proposals')
    need(S.option(args, '--native') == S.option(args, '--native-dense-gguf') == value['reference_target'],
         'Exactly one target and its unchanged dense source required')
    required = {'STRATA_DFLASH2': artifact['path'], 'STRATA_DFLASH2_TARGET': value['reference_target'],
                'STRATA_DFLASH2_QWEN_HEAD': 'q8', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
                'STRATA_DFLASH2_QWEN_FAST': '1', 'STRATA_DFLASH2_T': '0'}
    need({k: v for k, v in env.items() if k.startswith('STRATA_DFLASH2')} == required and
         env.get('STRATA_Q4_Q8_POLICY') == '1' and not set(S.MTP_ENV) & set(env),
         'Head transition requires the selected adaptive DFlash2 Q8 policy')
    expected = copy.deepcopy(base)
    for key in ('--native', '--native-dense-gguf'):
        expected['args'][args.index(key) + 1] = value['candidate_target']
    expected['env'].update(delta)
    if reference_only:
        # Native serve requires verifier capacity>=2. Without a drafter and
        # lookup proposals its ordinary decode loop actually executes T1.
        expected['args'][args.index('--spec') + 1] = '2'
        expected['env'] = {k: v for k, v in expected['env'].items() if not k.startswith('STRATA_DFLASH2')}
    need(candidate == expected, 'Candidate differs beyond the head-only or explicit no-drafter reference transition')
    return {} if reference_only else delta


def runtime_transition(before, after, reference_only=False):
    need(before['runtime_policy'].get('spec') == 8 and
         after['runtime_policy'] == dict(before['runtime_policy'], spec=2 if reference_only else 8),
         'Observed head runtime policy differs')
    need(before['elf_sha256'] == after['elf_sha256'] and before['renderer'] == after['renderer'] and
         after['base_argv_sha256'] == before['argv_sha256'] and
         after['base_environment_sha256'] == before['environment_sha256'] and
         after['architecture_profile'] == (T1_PROFILE if reference_only else PROFILE),
         'Observed head/target-reference runtime normalization differs')


def freeze_t1(package, measured, response_root, canonical_message, aggregate):
    need(measured['kind'] == 'agentops-replay' and measured['status'] in ('PASS', 'MISMATCH') and
         measured['runtime_policy']['spec'] == 2 and measured.get('input_witness_sha256') and
         measured['package_sha256'] == S.digest(package) and len(measured['rows']) == len(package['rows']) > 0,
         'Complete independent same-head T1 replay required')
    need(measured['totals'] == aggregate(measured['rows']), 'T1 measurement totals differ')
    result = copy.deepcopy(package)
    raw_pins = {}
    for i, (frozen, observation) in enumerate(zip(result['rows'], measured['rows']), 1):
        path = Path(response_root) / ('response-%04d.json' % i); raw = load(path)
        need(all(observation[k] == frozen[k] for k in ('task_id', 'index', 'request_sha256')) and
             raw['request_sha256'] == frozen['request_sha256'] == S.digest(encoded(frozen['request'])) and
             raw['model'] == frozen['request']['model'], 'T1 request order/response binding differs')
        need(observation['draft_offered'] == observation['draft_accepted'] == 0 and
             observation['fresh_tokens'] == raw['usage']['prompt_tokens'] and observation['reused_tokens'] == 0 and
             observation['output_tokens'] == raw['usage']['completion_tokens'] and
             raw['finish_reason'] in ('stop', 'tool_calls', 'length'), 'T1 work or drafter accounting differs')
        need(not any(observation['history'].get(k) for k in ('ram_blobs', 'file_blobs', 'file_mb')),
             'Reference streamed expert data')
        frozen['expected_message'] = canonical_message(raw['message'])
        frozen['expected_usage'] = raw['usage']
        frozen['expected_observation'] = {k: v for k, v in observation.items()
                                          if k not in ('task_id', 'index', 'request_sha256', 'input_ids_sha256',
                                                       'application_exact', 'usage_exact', 'counters_exact')}
        frozen['expected_observation']['finish_reason'] = raw['finish_reason']
        raw_pins[path.name] = sha(path)
    return result, {'kind': REFERENCE_KIND, 'source_package_sha256': S.digest(package),
                    'canonical_package_sha256': S.digest(result), 'raw_t1_status': measured['status'],
                    'raw_t1_receipt_unchanged': True, 'raw_response_sha256': raw_pins,
                    'identity': measured['identity'], 'output_head_sha256': GRAFT['new_head_sha256'],
                    'actual_window_width': 1, 'verifier_capacity': 2,
                    'window_scope': 'ordinary decode, no drafter or lookup proposals; prompt merging is separate'}


def replay_compare(reference, candidate, package, response_root, canonical_message, aggregate):
    """T1 raw observations vs DFlash raw observations, under one corrected head."""
    for key in ('kind', 'implementation_sha256', 'tasks', 'sampling', 'limits'):
        need(reference[key] == candidate[key], 'Same-head replay experiment field differs: ' + key)
    need(reference['status'] in ('PASS', 'MISMATCH') and candidate['status'] in ('PASS', 'MISMATCH') and
         reference['runtime_policy'].get('spec') == 2 and
         candidate['runtime_policy'] == dict(reference['runtime_policy'], spec=8) and
         reference['identity']['source_commit'] == candidate['identity']['source_commit'] and
         reference['identity']['elf_sha256'] == candidate['identity']['elf_sha256'],
         'Exact same-head proof requires same-ELF T1 versus DFlash8')
    need(candidate['package_sha256'] == S.digest(package) and reference.get('input_witness_sha256') and
         candidate.get('input_witness_sha256') and len(reference['rows']) == len(candidate['rows']) == len(package['rows']) > 0,
         'Complete frozen corrected-target input witnesses required')
    for i, (old, new, frozen) in enumerate(zip(reference['rows'], candidate['rows'], package['rows']), 1):
        need(all(old[k] == new[k] == frozen[k] for k in ('task_id', 'index', 'request_sha256')) and
             old['input_ids_sha256'] == new['input_ids_sha256'] and
             re.fullmatch('[0-9a-f]{64}', old['input_ids_sha256']), 'Same-head rendered request IDs differ')
        expected = frozen['expected_observation']
        need(all(old[k] == new[k] == expected[k] for k in S.WORK) and
             old['draft_offered'] == old['draft_accepted'] == 0, 'Same-head target/cache work differs')
        need(new['application_exact'] is True and new['usage_exact'] is True and
             new['counters_exact'] == all(new[k] == expected[k] for k in S.COUNTERS), 'Same-head raw verdict differs')
        need(type(new['draft_offered']) is int and type(new['draft_accepted']) is int and
             0 <= new['draft_accepted'] <= new['draft_offered'], 'Invalid DFlash accounting')
        for key in ('decode_ms', 'prefill_ms', 'http_s', 'ttft_s'):
            need(isinstance(new[key], (int, float)) and math.isfinite(new[key]) and new[key] >= 0, 'Invalid timing')
        raw = load(Path(response_root) / ('response-%04d.json' % i))
        need(raw['request_sha256'] == frozen['request_sha256'] and raw['usage'] == frozen['expected_usage'] and
             canonical_message(raw['message']) == frozen['expected_message'] and
             raw['finish_reason'] == expected['finish_reason'] and raw['model'] == frozen['request']['model'],
             'Corrected-target raw HTTP response/finish/usage differs')
        need(not any(new['history'].get(k) for k in ('ram_blobs', 'file_blobs', 'file_mb')), 'Candidate streamed expert data')
    need(reference['totals'] == aggregate(reference['rows']) and candidate['totals'] == aggregate(candidate['rows']),
         'Same-head totals are not reproducible')
    return {'kind': 'qwen4-same-head-exact-target-comparison', 'status': 'EXACT_SAME_HEAD_T1_TARGET_PASS',
            'canonical_reference_kind': REFERENCE_KIND, 'all_rows_application_exact': True,
            'request_count': len(package['rows']), 'output_head_sha256': GRAFT['new_head_sha256'],
            'raw_reference_status': reference['status'], 'raw_candidate_status': candidate['status'],
            'draft_counter_equality_claim': False, 'old_head_output_equality_claim': False,
            'reference_totals': reference['totals'], 'candidate_totals': candidate['totals']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True); parser.add_argument('--candidate', required=True)
    parser.add_argument('--graft', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(json.dumps(verify_graft(args.reference, args.candidate, args.graft, args.out), sort_keys=True))
