#!/usr/bin/env python3
"""Compile only the standalone DFlash2 study from a pinned, staged packet. No GPU execution."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--jobs', type=int, default=2)
    a = p.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', a.source) or not 1 <= a.jobs <= 4:
        p.error('Full source commit and 1..4 build jobs required')
    manifest = json.loads((a.packet / 'packet.json').read_text())
    if manifest['source'] != a.source:
        raise RuntimeError('Packet source differs')
    for name, digest in manifest['sha256'].items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or sha(a.packet / rel) != digest:
            raise RuntimeError('Packet file differs: ' + name)
    a.build.mkdir(parents=True, exist_ok=False)
    flags = {'CMAKE_BUILD_TYPE': 'Release', 'CMAKE_HIP_ARCHITECTURES': 'gfx906',
             'CMAKE_HIP_COMPILER': '/opt/rocm/core-7.14/lib/llvm/bin/clang++',
             'CMAKE_PREFIX_PATH': '/opt/rocm', 'CMAKE_EXPORT_COMPILE_COMMANDS': 'ON'}
    commands = [
        ['cmake', '-S', str(a.packet / 'bench/qwen4_decode/accept_study'), '-B', str(a.build), '-G', 'Ninja'] +
        ['-D' + k + '=' + v for k, v in flags.items()],
        ['cmake', '--build', str(a.build), '--parallel', str(a.jobs), '--target', 'dflash2_qwen_bench'],
    ]
    receipt = {'status': 'RUNNING', 'source': a.source, 'packet_manifest_sha256': sha(a.packet / 'packet.json'),
               'flags': flags, 'commands': commands, 'gpu_execution': False, 'build_driver_sha256': sha(__file__)}
    begin = time.monotonic()
    try:
        for index, command in enumerate(commands):
            with (a.build / ('configure.log' if index == 0 else 'build.log')).open('wb') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
        receipt['sha256'] = {name: sha(a.build / name) for name in ('dflash2_qwen_bench', 'CMakeCache.txt', 'compile_commands.json')}
        receipt['status'] = 'COMPILE_LINK_PASS'
    except Exception as exc:
        receipt.update(status='FAIL', error=str(exc))
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - begin
        (a.build / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
