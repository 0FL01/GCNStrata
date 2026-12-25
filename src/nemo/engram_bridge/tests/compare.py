"""Run after cargo build --release: python3 tests/compare.py ROOT ARCHIVE.

ROOT contains trusted run_engram_pytorch.py and donor/{tokenizer,L1-lookup}.json.
"""
import __future__
import ast
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

import tokenizers


def oracle(root):
    # Use the actual reference methods without loading torch or the FP8 table.
    source = ast.parse((root / 'run_engram_pytorch.py').read_text())
    nodes = [n for n in source.body if isinstance(n, ast.ClassDef)
             and n.name in ('CausalUtf8Bridge', 'Layer1EngramStore')]
    ns = {}
    exec(compile(ast.Module(nodes, []), '<reference>', 'exec',
                 flags=__future__.annotations.compiler_flag), ns)
    store = object.__new__(ns['Layer1EngramStore'])
    donor = root / 'donor'
    store.donor_tok = tokenizers.Tokenizer.from_file(str(donor / 'tokenizer.json'))
    lookup = json.loads((donor / 'L1-lookup.json').read_text())
    store.token_map = lookup['token_map']
    store.pad = lookup['pad_id']
    store.primes = lookup['primes']
    store.mult = lookup['multipliers']
    store.offsets = [sum(store.primes[:i]) for i in range(24)]
    return ns['CausalUtf8Bridge'](), store


def check(root, probe):
    assert tokenizers.__version__ == '0.23.1'
    suffix, store = oracle(root)
    rng = random.Random(42)
    text = 'Привет, 世界! العربية 🐈‍⬛ e\u0301\n\t  123456789 '.encode()
    cases = [[b'', b'Hi', b' ', b'\r\n', b'\0', b' ' * 600],
             [bytes([b]) for b in text * 5],
             [b'\xf7', b'A', b'B', b'C', b'\xf0\x80', b'\x80\x80', b'\xed\xa0\x80', b'\xc0!', b'\xff'],
             [rng.randbytes(rng.randrange(16)) for _ in range(500)],
             [token.content.encode() for token in store.donor_tok.get_added_tokens_decoder().values()]]
    # Exercise cuts both inside running text and immediately next to
    # punctuation, repeated whitespace, added tokens and partial UTF-8.
    cases.append([rng.choice([b'a b c d ', b'++ ', b'  ', b'\r\n', b'\xff ', b'x\0 ',
                              ' \u0301я'.encode(), ' 文'.encode(), b'0000 ', b'.x ', b'\t 123 ',
                              '<｜begin▁of▁sentence｜> '.encode()]) for _ in range(1500)])
    commands, expected = [], []
    for case in cases:
        suffix.reset()
        commands.append('reset')
        for chunk in case:
            commands.append(chunk.hex())
            rows = store.hash_window(suffix.feed(chunk)) or [0xffffffff] * 24
            expected.append(struct.pack('<256s4sHH24I', suffix.win, suffix.pend,
                                        len(suffix.win), len(suffix.pend), *rows))
    output = subprocess.check_output([probe, root], input=('\n'.join(commands) + '\n').encode())
    size = len(expected[0])
    assert len(output) == len(expected) * size
    for i, record in enumerate(expected):
        assert output[i * size:(i + 1) * size] == record, f'mismatch at step {i}'
    print(f'{len(expected)} exact suffixes and 24-row vectors')


def main(root, archive):
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / 'probe'
        subprocess.run(['c++', '-std=c++17', '-O2', Path(__file__).with_name('probe.cpp'),
                        archive, '-lpthread', '-ldl', '-lm', '-o', probe], check=True)
        check(root, probe)
        donor = Path(tmp) / 'donor'
        donor.mkdir()
        for name in ['tokenizer.json', 'L1-lookup.json']:
            (donor / name).symlink_to(root / 'donor' / name)
        for path in donor.iterdir():
            original = path.readlink()
            path.unlink()
            path.write_bytes(original.read_bytes() + b' ')
            assert subprocess.run([probe, tmp], input=b'', capture_output=True).returncode == 1
            path.unlink()
            path.symlink_to(original)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
