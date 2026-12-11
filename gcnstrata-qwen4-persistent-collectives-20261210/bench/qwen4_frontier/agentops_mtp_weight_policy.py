"""Explicit native MTP1207 weight-only qualification; no service promotion.

Both profiles use one ELF and the same target/configuration. Only --mtp may
change. Runtime manifests pin every file the drafter actually loads. State
qualification uses the existing actual-T1 target reference and exercises real
MTP accept/reject, STOP and hot-cache paths; it does not pretend the DFlash2
forced-replay fixture is an MTP forced-rejection test.
"""
import copy
import hashlib
import json
from pathlib import Path
import re

NATIVE_SCHEMA = 'qwen4.decode.mtp-weight-qualification.v1'
PROFILE = 'qwen4-mtp1207-weight-v1'
FILES = frozenset(('dense.bin', 'dense.txt', 'experts.bin', 'experts.txt', 'draft_vocab.bin'))
UNCHANGED = frozenset(('dense.txt', 'experts.txt', 'draft_vocab.bin'))
UPDATED = {'dense.bin': '48992cb3489fb0d6a38f031740411fc1a78c032ff8a5e31ace6ea1229173c247',
           'experts.bin': '38878628694d666b0fe62459de029b5913500013768be96b2ae7803184674aa6'}


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def option(args, name):
    need(args.count(name) == 1 and args.index(name) + 1 < len(args), 'Unique option required: ' + name)
    return args[args.index(name) + 1]


def runtime(row):
    need(isinstance(row, dict) and set(row) == {'path', 'manifest', 'manifest_sha256'}, 'Runtime manifest binding required')
    for key in ('path', 'manifest'):
        need(isinstance(row[key], str) and re.fullmatch('/[A-Za-z0-9_./-]+', row[key]) and
             '..' not in Path(row[key]).parts, 'Absolute runtime path required')
    need(re.fullmatch('[0-9a-f]{64}', row['manifest_sha256']) and
         sha(row['manifest']) == row['manifest_sha256'], 'MTP runtime manifest changed')
    manifest = json.loads(Path(row['manifest']).read_text())
    need(manifest.get('kind') == 'qwen4-native-mtp-runtime' and manifest.get('block') == 40 and
         manifest.get('expert_type_ids') == [13, 13], 'Native Qwen4 MTP geometry/format required')
    files = manifest['files']
    need(set(files) == FILES, 'MTP runtime file closure differs')
    for name, info in files.items():
        path = Path(row['path']) / name
        need(set(info) == {'bytes', 'sha256'} and type(info['bytes']) is int and info['bytes'] > 0 and
             re.fullmatch('[0-9a-f]{64}', info['sha256']), 'Invalid runtime file identity')
        need(path.stat().st_size == info['bytes'] and sha(path) == info['sha256'], 'Loaded MTP runtime differs: ' + name)
    return files


def config_transition(base, candidate, reference_runtime, candidate_runtime):
    need(base.get('exe') == candidate.get('exe') == '/qualified-strata' and
         base.get('log') == candidate.get('log') == '/dev/stderr', 'Native executable/log differs')
    for cfg, directory in ((base, reference_runtime), (candidate, candidate_runtime)):
        args, env = cfg['args'], cfg['env']
        for key, value in {'--spec': '4', '--pipeline-windows': '0', '--prompt-cache': '0',
                           '--adapt-every': '0', '--mtp-window': '32768', '--mtp': directory}.items():
            need(option(args, key) == value, 'MTP-only profile differs: ' + key)
        need(not any(k.startswith('STRATA_DFLASH2') for k in env) and 'STRATA_Q4_MTP_ADAPT' not in env,
             'MTP weight-only gate excludes a second drafter/depth-policy change')
    need(reference_runtime != candidate_runtime, 'Weight refresh must use separate runtime paths')
    expected = copy.deepcopy(base)
    expected['args'][expected['args'].index('--mtp') + 1] = candidate_runtime
    need(candidate == expected, 'Candidate differs beyond the MTP runtime directory')


def native_transition(plan, profiles, configs):
    need(plan.get('schema') == NATIVE_SCHEMA, 'Explicit MTP weight qualification schema required')
    need('policy' not in plan and 'kernel_transition' not in plan, 'MTP-only gate cannot claim a DFlash/kernel policy')
    declared = plan.get('mtp_weight_transition')
    need(isinstance(declared, dict) and set(declared) == {'kind', 'reference', 'candidate'} and
         declared['kind'] == PROFILE, 'Explicit MTP1207 transition required')
    need(all(profiles[key]['drafter'] == 'mtp' and profiles[key]['spec'] == 4 for key in ('reference', 'candidate')),
         'MTP weight-only profiles must both use MTP4')
    for key in ('source_commit', 'elf_sha256', 'binary'):
        need(profiles['reference'][key] == profiles['candidate'][key], 'MTP-only gate requires one native source/ELF')
    config_transition(configs['reference'], configs['candidate'], declared['reference']['path'], declared['candidate']['path'])
    old, new = runtime(declared['reference']), runtime(declared['candidate'])
    need(all(old[name] == new[name] for name in UNCHANGED), 'MTP descriptors/vocabulary changed')
    need(all(new[name]['sha256'] == digest and new[name] != old[name] for name, digest in UPDATED.items()),
         'Candidate does not contain the pinned MTP1207 dense/expert weights')
    return {'kind': PROFILE, 'loaded_files_pinned': sorted(FILES), 'forced_reject_fixture': False}
