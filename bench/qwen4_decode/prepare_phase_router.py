#!/usr/bin/env python3
"""Derive a same-ELF Phase/FP32-router native plan. CPU-only; no service access."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re

import qualify_spec as gate

N = gate.numerical_policy
R13_PLAN_SHA256 = 'de7c4999181ea9a7425eb0c3e092a8bb1c666397f490a1ebf7bda2b146063a4d'


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def pin(path, digest, what):
    path = Path(path).resolve(strict=True)
    N.need(path.is_file() and sha(path) == digest, f'{what} pin differs')
    return path


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def prepare(seed_path, binary_path, source, elf_sha, output):
    seed = pin(seed_path, R13_PLAN_SHA256, 'Qualified R13 plan')
    historical = json.loads(seed.read_bytes())
    anchor = N.QUALIFIED_PHASE_ANCHOR
    phase = historical['candidate']
    N.need({key: phase[key] for key in anchor} == anchor and
           historical['numerical_transition'] == {'kind': N.W4A4_PHASE_PROFILE,
                                                  'environment_delta': {N.W4A4_CONTROL: 'g16-g32pp'}},
           'R13 seed does not bind the exact qualified Phase profile')
    # The historical ELF is verified as provenance, not used as a comparator.
    pin(phase['binary'], anchor['elf_sha256'], 'Qualified R13 Phase ELF')
    config = pin(phase['config'], anchor['config_sha256'], 'Qualified R13 Phase config')
    N.need(re.fullmatch(r'[0-9a-f]{40}', source) and re.fullmatch(r'[0-9a-f]{64}', elf_sha),
           'Full source commit and frozen build ELF SHA-256 required')
    binary = pin(binary_path, elf_sha, 'New same-ELF build')
    N.need(os.access(binary, os.X_OK), 'New ELF must be executable')
    with binary.open('rb') as file:
        N.need(file.read(4) == b'\x7fELF', 'New runtime is not an ELF')
    output = Path(output).resolve()
    N.need(not output.exists(), 'Fresh output directory required')
    base = json.loads(config.read_bytes())
    new = copy.deepcopy(base)
    new['env'].update(N.PHASE_ROUTER_DELTA)
    candidate_bytes = encoded(new)
    plan = copy.deepcopy(historical)
    plan['phase_anchor'] = dict(anchor)
    plan['numerical_transition'] = {'kind': N.PHASE_ROUTER_PROFILE,
                                    'environment_delta': dict(N.PHASE_ROUTER_DELTA)}
    plan['reference'] = dict(phase, binary=str(binary), source_commit=source, elf_sha256=elf_sha,
                             config=str(config))
    candidate_config = output / 'config-phase-router.private.json'
    plan['candidate'] = dict(plan['reference'], config=str(candidate_config),
                             config_sha256=hashlib.sha256(candidate_bytes).hexdigest())
    N.native_transition(plan, plan, {'reference': base, 'candidate': new})
    output.mkdir(mode=0o700)
    candidate_config.write_bytes(candidate_bytes)
    plan_path = output / 'qualification.private.json'
    plan_path.write_bytes(encoded(plan))
    return {'status': 'CPU_PHASE_ROUTER_PLAN_PREPARED', 'gpu_execution': False,
            'plan': str(plan_path), 'plan_sha256': sha(plan_path),
            'candidate_config_sha256': plan['candidate']['config_sha256']}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r13-plan', required=True)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--source-commit', required=True, help='Source commit recorded in frozen build receipt')
    parser.add_argument('--elf-sha256', required=True, help='ELF pin recorded in frozen build receipt')
    parser.add_argument('--out', required=True, help='Fresh private output directory')
    args = parser.parse_args()
    print(json.dumps(prepare(args.r13_plan, args.binary, args.source_commit, args.elf_sha256, args.out),
                     sort_keys=True))


if __name__ == '__main__':
    main()
