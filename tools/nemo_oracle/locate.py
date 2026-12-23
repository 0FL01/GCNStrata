"""Locate where live Nemo state parts from a cold replay of the same IDs.

From the repo root (requires regex, Linux AF_ALG sha256, an idle GPU lease):
  python3 -B tools/nemo_oracle/locate.py --engine ./native/strata-nemo --model "$p" \
      --decode-plan mi50 --profile t2 --steering /abs/edge0.f32 \
      --prompt 160000 --tokens 128 --stride 4096

Synthetic public text only. Token IDs are never printed, only their digest.
Several rounds of prefill + sampled decode + rewound tail build a live state.
The same final IDs are then replayed after R, each arm changing one thing:

  cold_a, cold_b  one P of everything, twice: is prefill itself repeatable?
  bulk            P of the last prompt, then its generated tail in tiles
  single          the same tail one row per P: decode kernels, no proposals
  decode          the same tail sampled again with the original seeds

Any D or J mismatch fails; nothing is tolerated. An ELF with the lab-only DP
command also names the shallowest differing block and its first row chunk.
Both are upper bounds: KV is 8-bit, index/MTP rows are FP16 and GDP state
decays, so a small or old error can be invisible at its origin. The fault is
at or before that block, and at or before that row chunk.

--micro M caps the prefill tile and so selects the batched kernels, without a
rebuild. If single/bulk differ, the smallest failing M narrows the family:
  2    every batch() body: GDP, wide_norm/update, T2 batch_route, two-row q8i
       panels, score_tiled + histogram/choose/compact
  4    + gate_logits_tile, wider q8i panels        16   + q8i encode/batch
  64   + mx_ws_planes (below 64 rows prefill uses decode's project_planes)
M=1 prefills one row at a time, with decode's kernels: single/bulk must agree.

The engine prints sibling (GD wins/kept) and copy counters to stderr on exit.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from array import array
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import render
from serve.nemo.engine import COMMAND_TIMEOUT_S, DECODE_PLANS, Engine
from serve.nemo.tekken import Tekken

DSA = (5, 9, 14, 19, 24, 29, 34, 38)
DENSE = (1, 3, 41, 43)
MTP, TAIL = 44, 45
PARTS = ('gdp_history', 'gdp_matrix', 'kv', 'index')
TAIL_PARTS = ('hidden', 'scores')
# Adjacent arms differ in exactly one mechanism.
CONTRASTS = (
    ('cold_a', 'cold_b', 'prefill is not repeatable: race or hardware, other contrasts are void'),
    ('bulk', 'cold_a', 'prompt boundary or tile partition'),
    ('single', 'bulk', 'one-row decode kernels vs batched prefill kernels'),
    ('decode', 'single', 'Pipe3 scheduling: proposals, sibling, copy, stage split'),
    ('live', 'decode', 'earlier rounds: rewind, checkpoint, RAM return or earlier decode'),
)


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(engine, line):
    return engine._round_trip((line + '\n').encode('ascii'), COMMAND_TIMEOUT_S).strip()


def digest(engine, line):
    value = command(engine, line)
    check(re.fullmatch('[0-9a-f]{64}', value), f'{line}: invalid digest reply {value!r}')
    return value


def capture(engine, n, stride):
    """D and J, plus {(block, part): [digest per row chunk]} when DP exists."""
    state = {'D': digest(engine, 'D'), 'J': digest(engine, 'J')}
    if command(engine, f'DP {TAIL} 0 0 0').startswith('ERR'):
        return state, None
    parts = {}
    for block in range(TAIL + 1):
        if block in DENSE:
            continue
        if block in DSA or block == MTP:
            for part in (2, 3):
                parts[block, part] = [digest(engine, f'DP {block} {part} {lo} {min(n, lo + stride)}')
                                      for lo in range(0, n, stride)]
        else:
            for part in (0, 1):
                parts[block, part] = [digest(engine, f'DP {block} {part} 0 0')]
    check({k: digest(engine, k) for k in 'DJ'} == state, 'reading parts changed D or J')
    return state, parts


def differences(a, b, stride):
    result = []
    for key in sorted(a):
        block, part = key
        chunks = [i for i, pair in enumerate(zip(a[key], b[key])) if pair[0] != pair[1]]
        if chunks:
            row = dict(block='mtp' if block == MTP else 'tail' if block == TAIL else block,
                       part=(TAIL_PARTS if block == TAIL else PARTS)[part])
            if part >= 2:
                row.update(first_row_chunk=chunks[0] * stride, chunks=len(chunks))
            result.append(row)
    return result


def late_rows(tok, ids):
    """Rows on which the T2 ramp and probe are active (same rule as ThinkTokens::age)."""
    start, stops = tok.special['[THINK]'], {tok.eos, tok.special['[/THINK]'], tok.special['[TOOL_CALLS]']}
    age = late = 0
    for token in ids:
        age = 1 if token == start else age + 1 if age and token not in stops else 0
        late += age > 64
    return late


def id_hash(ids):
    return hashlib.sha256(array('i', ids).tobytes()).hexdigest()


def entries(tok, count, first=0):
    lines, total, i = [], 0, first
    while total < count:
        line = f'Entry {i}: station {i * 7919 % 9973} read {i * 104729 % 99991} units and then held.\n'
        total += sum(1 for _ in tok.encode(line))
        lines.append(line)
        i += 1
    return ''.join(lines)


def prefill(engine, ids, expected=None):
    start = time.monotonic()
    reused = engine.prefill(ids, lambda: None)
    check(expected is None or reused == expected, f'P {len(ids)}: reused {reused}, expected {expected}')
    return reused, time.monotonic() - start


def reset(engine):
    check(command(engine, 'R') == 'OK', 'reset failed')
    engine._reset_prompt()


def generate(engine, count, seed):
    return [engine.sample(1, 1, 0, seed + i) for i in range(count)]


def live_state(engine, tok, args):
    """Client-shaped lineage. Returns the last prompt, its tail and tail seed."""
    think = tok.special['[THINK]']
    text = entries(tok, args.prompt) + '\nLook for structure in these readings. Reason carefully and at length.'
    history = render(tok, {'reasoning_effort': 'max', 'messages': [{'role': 'user', 'content': text}]},
                     args.ctx) + [think]
    for r in range(args.rounds):
        start, seed = list(history), args.seed + r * 1000003
        reused, seconds = prefill(engine, start)
        tail = generate(engine, args.tokens, seed)
        report('round', index=r, prompt=len(start), reused=reused, prefill_s=round(seconds, 3),
               generated=len(tail), late=late_rows(tok, start + tail) - late_rows(tok, start),
               offered=engine.drafts_offered, accepted=engine.drafts_accepted)
        if r + 1 < args.rounds:
            # Replace the end of the reply, as clients do with tool arguments.
            history = (start + tail)[:-args.cut] + [
                tok.special['[/THINK]'], tok.eos, tok.special['[INST]'],
                *tok.encode(entries(tok, args.append, 1000000 * (r + 1))), tok.special['[/INST]'], think]
    return start, tail, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--ctx', type=int, default=500000)
    parser.add_argument('--profile', choices=('off', 't1', 't2'), default='off')
    parser.add_argument('--steering')
    parser.add_argument('--decode-plan', choices=DECODE_PLANS, default='stock')
    parser.add_argument('--ram-mib', type=int, choices=(32768,), default=32768)
    parser.add_argument('--prompt', type=int, default=160000, help='approximate first prompt tokens')
    parser.add_argument('--tokens', type=int, default=4096, help='sampled tokens per round')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--append', type=int, default=700, help='approximate new tokens per later round')
    parser.add_argument('--cut', type=int, default=37, help='generated tokens replaced per later round')
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--stride', type=int, default=4096, help='rows per DP chunk')
    parser.add_argument('--micro', type=int, choices=(*range(1, 129), 256), default=256, metavar='M',
                        help='prefill tile rows, 1..128 or 256 (production)')
    parser.add_argument('--arms', default='cold_a,cold_b,bulk,single,decode')
    args = parser.parse_args()
    arms = args.arms.split(',')
    if (args.profile == 'off') != (args.steering is None):
        parser.error('--steering goes with an active profile')
    if arms[0] != 'cold_a' or len(set(arms)) != len(arms) or \
            not set(arms) <= {'cold_a', 'cold_b', 'bulk', 'single', 'decode'}:
        parser.error('--arms must start with cold_a and name each arm once')
    if min(args.prompt, args.rounds, args.append) < 1 or not 1 <= args.cut < args.tokens or args.stride < 2:
        parser.error('invalid workload')
    if args.prompt + args.rounds * (args.tokens + args.append + 256) > args.ctx:
        parser.error('workload does not fit --ctx')

    # No inherited policy, except the memlock choice of the calling environment.
    for key in [k for k in os.environ if k.startswith('NEMO_') and k != 'NEMO_LOCK_EMBED']:
        del os.environ[key]
    os.environ.update(NEMO_STATE_TEST='1', NEMO_MTP='1')
    os.environ["NEMO_RAM_MIB"] = str(args.ram_mib)
    os.environ['NEMO_MICRO'] = str(args.micro)
    tok = Tekken(args.model)
    report('input', elf_sha256=hashlib.sha256(Path(args.engine).read_bytes()).hexdigest(), arms=arms,
           **{k: getattr(args, k) for k in ('profile', 'decode_plan', 'ctx', 'ram_mib', 'prompt', 'tokens',
                                            'rounds', 'append', 'cut', 'seed', 'stride', 'micro')})
    spawn = subprocess.Popen
    with patch.object(subprocess, 'Popen', lambda *a, **k: spawn(*a, **{**k, 'stderr': sys.stderr})):
        engine = Engine(args.engine, args.model, args.ctx, profile=args.profile, steering=args.steering,
                        decode_plan=args.decode_plan)
    states, parts, void = {}, {}, set()
    with closing(engine):
        check(engine.bind_space(bytes(32)), "namespace")
        start, tail, seed = live_state(engine, tok, args)
        ids = start + tail
        check(list(engine._mirror) == ids, 'host mirror differs from the sampled IDs')

        def record(name):
            begun = time.monotonic()
            states[name], parts[name] = capture(engine, len(ids), args.stride)
            report('state', arm=name, tokens=len(ids), ids_sha256=id_hash(ids), localized=parts[name] is not None,
                   capture_s=round(time.monotonic() - begun, 3), **states[name])

        record('live')
        for name in arms:
            reset(engine)
            if name.startswith('cold'):
                prefill(engine, ids, 0)
            else:
                prefill(engine, start, 0)
                if name == 'bulk':
                    prefill(engine, ids, len(start))
                elif name == 'single':
                    for pos in range(len(start) + 1, len(ids) + 1):
                        prefill(engine, ids[:pos], pos - 1)
                else:
                    again = generate(engine, len(tail), seed)
                    if again != tail:
                        # Different IDs make the final state incomparable, not equal.
                        void.add(name)
                        report('sampled_ids_differ', arm=name,
                               first=next(i for i, p in enumerate(zip(again, tail)) if p[0] != p[1]))
                        continue
            record(name)

    failed = bool(void)
    for a, b, meaning in CONTRASTS:
        if a not in states or b not in states:
            if a in void or b in void:
                report('contrast', a=a, b=b, equal=None, meaning='void: sampled IDs differ')
            continue
        changed = [k for k in 'DJ' if states[a][k] != states[b][k]]
        fields = {}
        if changed:
            failed = True
            fields['meaning'] = meaning
            if parts[a] is not None:
                found = differences(parts[a], parts[b], args.stride)
                fields.update(shallowest=found[0] if found else None, differing=found)
        report('contrast', a=a, b=b, equal=not changed, changed=changed, **fields)
    # Also direct: opposite adjacent errors must not hide the original oracle.
    direct = states['live'] == states['cold_a']
    fields = {}
    if not direct and parts['live'] is not None:
        found = differences(parts['live'], parts['cold_a'], args.stride)
        fields.update(shallowest=found[0] if found else None, differing=found)
    report('oracle', a='live', b='cold_a', equal=direct, **fields)
    if failed or not direct:
        report('fail')
        raise SystemExit(1)
    report('pass', arms=list(states))


if __name__ == '__main__':
    main()
