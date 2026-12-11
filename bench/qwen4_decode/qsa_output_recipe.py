#!/usr/bin/env python3
"""CPU freeze/admission for one same-ELF Phase -> QSA output-only experiment."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
FRONTIER = ROOT / 'bench/qwen4_frontier'
DECODE = ROOT / 'bench/qwen4_decode'
sys.path.insert(0, str(FRONTIER))
import agentops_numerical_policy as N

TOOL_PATHS = ('bench/qwen4_decode/qsa_output_recipe.py', 'bench/qwen4_decode/qualify_spec.py',
              'bench/qwen4_decode/candidate_driver.py', 'bench/qwen4_decode/profile_native.py',
              'bench/qwen4_decode/full_gdn_state.py', 'bench/qwen4_decode/capture.py',
              'bench/qwen4_decode/capture_export.py', 'bench/qwen4_frontier/agentops_numerical_policy.py',
              'bench/qwen4_frontier/agentops_spec_policy.py', 'bench/qwen4_frontier/agentops_mtp_weight_policy.py',
              'bench/qwen4_frontier/agentops_kernel_policy.py', 'bench/qwen4_frontier/agentops_hc_bank_witness.py',
              'bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py')
BUILD_SCHEMA = 'qwen4.qsa-output-gfx906-build.v1'
TRANSITION = {'kind': N.QSA_OUTPUT_PROFILE, 'environment_delta': N.QSA_OUTPUT_DELTA}


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    p = Path(path)
    need(p.is_absolute() and p.resolve() == p and p.is_file(), 'Canonical regular pinned file required: ' + str(p))
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pin(path, expected):
    need(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected) and sha(path) == expected,
         'QSA output recipe pin changed: ' + str(path))
    return Path(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
    path.chmod(0o400)


def build_identity(item, image):
    proof = load(pin(item['path'], item['sha256']))
    need(proof['schema'] == BUILD_SCHEMA and proof['architecture'] == 'gfx906' and proof['runtime_image'] == image and
         re.fullmatch('[0-9a-f]{40}', proof['source_commit']), 'Exact same-build gfx906 source/image required')
    elf = pin(proof['binary']['path'], proof['binary']['sha256'])
    with elf.open('rb') as file:
        need(file.read(4) == b'\x7fELF', 'Same-build artifact must be an ELF')
    return {'source_commit': proof['source_commit'], 'binary': str(elf), 'elf_sha256': proof['binary']['sha256']}


def verify_model_pins(config, pins):
    # Pin all named model files, standard GGUF split siblings and the pack.
    args = config['args']
    targets = {Path(args[i+1]) for i, opt in enumerate(args) if opt in (
        '--native','--native-dense-gguf','--native-head-gguf','--ple-gguf')}
    for path in list(targets):
        match = re.fullmatch(r'(.+)-[0-9]{5}-of-([0-9]{5})\.gguf', path.name)
        if match:
            stem, count = match.groups()
            need(1 <= int(count) <= 1024, 'Invalid GGUF shard count')
            targets.update(path.with_name(f'{stem}-{index:05d}-of-{count}.gguf')
                           for index in range(1, int(count)+1))
    pack = Path(N.S.option(args, '--pack'))
    files = {path for path in pack.rglob('*') if path.is_file()}
    need(pack.is_absolute() and pack.resolve() == pack and files and
         {str(path) for path in files | targets} <= pins.keys(), 'Required native model or expert pack pins missing')
    for path, digest in pins.items():
        pin(path, digest)


def project(plan, template_sha, base, phase_ref, build, model_pins):
    need(plan['schema'] == N.NATIVE_SCHEMA and
         plan['numerical_transition'] == {'kind': N.W4A4_PHASE_PROFILE,
                                         'environment_delta': {N.W4A4_CONTROL: 'g16-g32pp'}},
         'Use a pinned Phase-only numerical plan for work, mounts, image and policy')
    pin(phase_ref, plan['candidate']['config_sha256'])
    runtime = build_identity(build, plan['image'])
    candidate = copy.deepcopy(base)
    candidate['env'].update(N.QSA_OUTPUT_DELTA)
    N.qsa_output_config_transition(base, candidate, plan['policy'], TRANSITION)
    verify_model_pins(base, model_pins)
    common = {**runtime, 'spec': 8, 'drafter': 'dflash2'}
    frozen = {key: copy.deepcopy(plan[key]) for key in ('schema','image','corpus','fixtures','base_index',
              'other_index','policy','mounts','locks')}
    frozen.update(numerical_transition=TRANSITION, reference={**common, 'config': str(phase_ref)},
                  candidate=dict(common), qsa_output_recipe={'build': build, 'phase_template_sha256': template_sha,
                  'model_pins': model_pins, 'tools': {name: sha(ROOT / name) for name in TOOL_PATHS}})
    return frozen, candidate


def verify(plan, mode, full_gdn):
    data = plan['qsa_output_recipe']
    need(set(data) == {'build','phase_template_sha256','model_pins','tools'} and
         re.fullmatch('[0-9a-f]{64}', data['phase_template_sha256']) and set(data['tools']) == set(TOOL_PATHS),
         'Exact selective dense recipe required')
    need(mode != 'state' or full_gdn, 'Selective dense own-state requires --gdn-full')
    for name in TOOL_PATHS:
        pin(ROOT / name, data['tools'][name])
    runtime = build_identity(data['build'], plan['image'])
    for key in ('reference','candidate'):
        need(all(plan[key][field] == value for field, value in runtime.items()), 'Recipe changed source or ELF between arms')
    phase = load(pin(plan['reference']['config'], plan['reference']['config_sha256']))
    candidate = load(pin(plan['candidate']['config'], plan['candidate']['config_sha256']))
    N.qsa_output_config_transition(phase, candidate, plan['policy'], plan['numerical_transition'])
    verify_model_pins(phase, data['model_pins'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('template', 'phase-config', 'build', 'model-pins'):
        parser.add_argument('--' + name, required=True)
        parser.add_argument('--' + name + '-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    template = load(pin(args.template,args.template_sha256))
    phase_ref = pin(args.phase_config,args.phase_config_sha256)
    model_pins = load(pin(args.model_pins,args.model_pins_sha256))
    frozen, candidate = project(template,args.template_sha256,load(phase_ref),phase_ref,
        {'path': args.build,'sha256': args.build_sha256},model_pins)
    out = args.out.resolve()
    out.mkdir(mode=0o700)
    candidate_path = out/'candidate.json'
    write(candidate_path,candidate)
    frozen['reference']['config_sha256'] = args.phase_config_sha256
    frozen['candidate'].update(config=str(candidate_path),config_sha256=sha(candidate_path))
    plan_path = out/'plan.json'
    write(plan_path,frozen)
    verify(frozen,'state',True)
    print(json.dumps({'status':'PASS_CPU_QSA_OUTPUT_RECIPE','path':str(plan_path),'sha256':sha(plan_path),
                      'gpu_execution':False,'production_selected':False},sort_keys=True))


if __name__ == '__main__':
    main()
