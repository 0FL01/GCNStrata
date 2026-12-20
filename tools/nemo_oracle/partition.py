"""Compare bulk and single-row Nemo continuation across the 64K radix switch.

From the repo root, with a UTF-8 book containing at least 65793 tokens:
  python3 -B tools/nemo_oracle/partition.py --engine ./native/strata-nemo \
      --model "$p" --corpus book --ctx 500000

One cold fill per process. Default D10 Pipe3; --target-only disables MTP;
--both compares independent target-only and Pipe3. --d9-engine adds a cold
control using that build's own adapter. Compare D, J when applicable and IDs.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.nemo_oracle.speculation import elf_hash, native_env
from serve.nemo.engine import COMMAND_TIMEOUT_S, Engine
from serve.nemo.tekken import Tekken


SWITCH = 65536
PREFIX = SWITCH - 1
END = SWITCH + 257  # A full 256-row tile plus a tail.
DRAWS = ((0.7, 1, 0), (0.7, 1, 0), (0.7, 0.95, 40), (0, 1, 1)) * 2


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def probe(engine, ids, vocab, mtp=True):
    def prompt(pos, expected):
        reused = engine.prefill(ids[:pos], lambda: None)
        if reused != expected:
            raise RuntimeError(f'P {pos}: reused {reused}, expected {expected}')

    def state(name, pos, expected=None):
        result = {}
        for cmd in (('D', 'J') if mtp else ('D',)):
            digest = engine._round_trip((cmd + '\n').encode('ascii'), COMMAND_TIMEOUT_S).strip()
            if not re.fullmatch('[0-9a-f]{64}', digest):
                raise RuntimeError(f'{name}: invalid {cmd} reply: {digest!r}')
            result[cmd] = digest
        report(name, pos=pos, **result)
        if expected is not None and result != expected:
            changed = ', '.join(k for k in result if result[k] != expected[k])
            raise RuntimeError(f'{name} at {pos}: {changed} mismatch')
        return result

    def sample(name, expected=None):
        # Fixed protocol steps even on EOS. The first draw uses checkpoint
        # scores; later draws can take device CDF, shortlist and greedy paths.
        tokens = []
        for i, (temp, p, k) in enumerate(DRAWS):
            token = engine.sample(temp, p, k, 1729 + i, 0.01 if k == 40 else 0)
            if not 0 <= token < vocab:
                raise RuntimeError(f'{name}: invalid token {token}')
            if expected is not None and expected[i] != token:
                raise RuntimeError(f'{name} draw {i}: got {token}, expected {expected[i]}')
            tokens.append(token)
        if engine._stats_reply != mtp:
            raise RuntimeError(f'{name}: unexpected MTP stats mode')
        report(name, ids=tokens, offered=engine.drafts_offered, accepted=engine.drafts_accepted)
        return tokens

    # advance() always cuts at 16384 multiples. Starting at 65535 would
    # therefore process 65536 alone even in the bulk arm. End a three-row
    # tile there separately to exercise striped radix on pre-switch rows.
    prompt(SWITCH - 3, 0)
    prompt(SWITCH, SWITCH - 3)
    boundary = state('bulk_boundary', SWITCH)
    prompt(SWITCH - 3, SWITCH - 3)
    prompt(PREFIX, SWITCH - 3)
    prefix = state('prefix', PREFIX)
    prompt(END, PREFIX)
    bulk = state('bulk', END)
    draws = sample('bulk_samples')
    decoded = state('bulk_decoded', END + len(draws))

    # Rewind before the one-row prompts evict the six-slot checkpoint ring.
    # Each P must reuse the whole preceding prefix, not recompute a suffix.
    prompt(PREFIX, PREFIX)
    state('restored', PREFIX, prefix)
    for pos in range(SWITCH, END + 1):
        prompt(pos, pos - 1)
        if pos == SWITCH:
            state('single_boundary', pos, boundary)
    state('single', END, bulk)
    sample('single_samples', draws)
    state('single_decoded', END + len(draws), decoded)
    return dict(boundary=boundary, prefix=prefix, bulk=bulk, decoded=decoded), draws


def run(args, ids, vocab, mtp, d9=False):
    binary = args.d9_engine if d9 else args.engine
    report('arm', engine='D9' if d9 else 'D10', mtp=mtp, elf_sha256=elf_hash(binary))
    env = native_env(mtp, True, binary if d9 else None)
    # Engine snapshots os.environ on construction; isolate each cold arm.
    old = {k: v for k, v in os.environ.items() if k.startswith('NEMO_')}
    try:
        for k in old:
            del os.environ[k]
        os.environ.update({k: v for k, v in env.items() if k.startswith('NEMO_')})
        engine = Engine(binary, args.model, args.ctx)
    finally:
        for k in env:
            if k.startswith('NEMO_'):
                os.environ.pop(k, None)
        os.environ.update(old)
    with closing(engine):
        result = probe(engine, ids, vocab, mtp)
    if engine.proc.returncode:
        raise RuntimeError(f'engine exit {engine.proc.returncode}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--d9-engine')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--target-only', action='store_true')
    mode.add_argument('--both', action='store_true')
    parser.add_argument('--model', required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--ctx', type=int, default=500000)
    args = parser.parse_args()
    if not END + len(DRAWS) <= args.ctx <= 500000:
        parser.error(f'expected {END + len(DRAWS)} <= ctx <= 500000')
    if args.d9_engine and elf_hash(args.d9_engine) == elf_hash(args.engine):
        parser.error('D9 control must be a different ELF')
    tok = Tekken(args.model)
    ids = list(islice(tok.encode(args.corpus.read_text(encoding='utf-8')), END))
    if len(ids) != END:
        parser.error(f'need {END} corpus tokens, got {len(ids)}')
    report('input', ctx=args.ctx, tokens=len(ids),
           sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    arms = [(not args.target_only, False)]
    if args.both:
        arms.append((False, False))
    if args.d9_engine:
        arms.append((not args.target_only, True))
    baseline, draws = run(args, ids, len(tok.raw), *arms[0])
    for arm in arms[1:]:
        states, tokens = run(args, ids, len(tok.raw), *arm)
        if tokens != draws:
            raise RuntimeError('cross-process sample mismatch')
        for name, result in states.items():
            for cmd, digest in result.items():
                if digest != baseline[name][cmd]:
                    raise RuntimeError(f'{name}: cross-process {cmd} mismatch')
    report('pass', prefix=PREFIX, single_rows=END - PREFIX, sampled=len(DRAWS))


if __name__ == '__main__':
    main()
