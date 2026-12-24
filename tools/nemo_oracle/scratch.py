"""Do completed past thoughts causally lengthen the next turn? Lab only.

Counterfactual bound, NOT a serving change or a proof of equivalence to a
partial attention mask: removing spans changes the recurrent trajectory and
may even cross the dense/sparse boundary. Two arms at identical boundaries:
  keep  the prompt as the server renders it
  drop  the same IDs minus completed THINK spans; all else is untouched
Each draws only the next assistant turn, with that request's own sampling.

From the repo root, inside a lab job, on public or authored histories only:
  python3 -B tools/nemo_oracle/scratch.py --engine ./strata-nemo --model H5.gguf \
      --profile t2 --steering edge0.f32 --decode-plan mi50 REQUEST.json...
Each REQUEST is one full chat request whose history has reasoning_content.
Boundaries are spaced evenly, never chosen by outcome. Do not use histories of
evaluation projects. Output has counts and digests, never text.

Fixed rule, do not tune: past thoughts are worth partitioning only if drop
 (1) costs at most 0.87 of keep's generated IDs, i.e. repays T2's 15% price,
 (2) is cheaper at three quarters of the boundaries, not just in one tail, and
 (3) has no more cut or invalid turns.
Passing says nothing about delivery. It only justifies a native experiment.
"""

import argparse
import hashlib
import json
import random
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.__main__ import verify_file, verify_inputs
from serve.nemo.chat import EngineError, Output, render
from serve.nemo.engine import DECODE_PLANS, Engine, H5_SHA256
from serve.nemo.server import options
from serve.nemo.tekken import Tekken

ARMS = ('keep', 'drop')
MAX_COST = 0.87


def without_thoughts(ids, tok):
    """Delete [THINK]...[/THINK]. A call or EOS also ends a thought and stays."""
    out, inside = [], False
    for token in ids:
        if token == tok.special['[THINK]']:
            inside = True
        elif inside and token == tok.special['[/THINK]']:
            inside = False
            continue
        elif token in (tok.special['[TOOL_CALLS]'], tok.eos):
            inside = False
        if not inside:
            out.append(token)
    if inside:
        raise ValueError('prompt ends inside a thought')
    return out


def boundaries(messages, count):
    """Evenly spaced points where the model acts on a fresh tool result."""
    points, thoughts = [], 0
    for i, message in enumerate(messages, 1):
        thoughts += bool(message.get('reasoning_content') or message.get('reasoning'))
        ready = i == len(messages) or messages[i]['role'] == 'assistant'
        if message['role'] == 'tool' and ready and thoughts >= 2:
            points.append(i)
    if len(points) <= count:
        return points
    return [points[(2 * i + 1) * len(points) // (2 * count)] for i in range(count)]


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def is_object(text):
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def next_turn(engine, tok, ids, settings, seed, cap, progress=None, *, action_key=digest):
    limit, temp, top_p, top_k, min_p, _, stops, _, _, policy = settings
    output = Output(tok, stops, policy, ids)
    start = perf_counter()
    if progress is None:
        engine.prefill(ids, lambda: None)
    else:
        engine.prefill(ids, lambda: None, progress)
    rng = random.Random(seed)
    calls, sampled, outcome = [], [], 'cut'
    visible = False
    while len(sampled) < min(limit, cap):
        token = engine.sample(temp, top_p, top_k, rng.getrandbits(63), min_p)
        sampled.append(token)
        if progress and len(sampled) % 512 == 0:
            progress(len(sampled))
        try:
            deltas = output.feed(token)
        except EngineError:  # malformed or unadvertised call, not a pipe failure
            outcome = 'invalid'
            break
        for delta in deltas:
            visible |= bool(delta.get('content', '').strip())
            for call in delta.get('tool_calls', ()):
                fn = call['function']
                if 'id' in call:
                    calls.append([fn['name'], fn['arguments']])
                else:
                    calls[-1][1] += fn['arguments']
        if output.done:
            outcome = 'call' if calls else 'answer'
            if (not calls and not visible) or not all(is_object(args) for _, args in calls):
                outcome = 'invalid'
            break
    return dict(generated=len(sampled), reasoning=output.reasoning_tokens, outcome=outcome,
                action=action_key(calls) if calls else None, sha256=digest(sampled),
                seconds=round(perf_counter() - start, 3))


def summarize(rows):
    cost = {}
    bad = dict.fromkeys(ARMS, 0)
    for row in rows:
        point = cost.setdefault((row['history'], row['boundary']), dict.fromkeys(ARMS, 0))
        point[row['arm']] += row['generated']
        bad[row['arm']] += row['outcome'] in ('cut', 'invalid')
    total = {arm: sum(point[arm] for point in cost.values()) for arm in ARMS}
    cheaper = sum(point['drop'] < point['keep'] for point in cost.values())
    supported = (bool(cost) and total['drop'] <= MAX_COST * total['keep'] and
                 4 * cheaper >= 3 * len(cost) and bad['drop'] <= bad['keep'])
    return dict(boundaries=len(cost), generated=total, cheaper_without=cheaper,
                cut_or_invalid=bad, supported=supported)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--profile', choices=('off', 't2'), default='t2')
    parser.add_argument('--steering')
    parser.add_argument('--decode-plan', choices=DECODE_PLANS, default='stock')
    parser.add_argument('--ctx', type=int, default=200000)
    parser.add_argument('--points', type=int, default=4, help='boundaries per history')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--cap', type=int, default=32768, help='lab bound on one turn; reported as cut')
    parser.add_argument('requests', nargs='+', type=Path)
    args = parser.parse_args()
    if (args.profile == 'off') != (args.steering is None):
        parser.error('--steering goes with --profile t2')
    if min(args.points, args.seeds, args.cap) < 1:
        parser.error('expected positive counts')
    if args.steering:
        verify_inputs(args.model, args.steering)
    else:
        verify_file(args.model, H5_SHA256)
    tok = Tekken(args.model)

    # Render everything first: a bad history must not waste a lease.
    plan = []
    for history, path in enumerate(args.requests):
        request = json.loads(path.read_bytes())
        points = boundaries(request['messages'], args.points)
        if not points:
            parser.error(f'history {history} has no tool result after two thoughts')
        for point in points:
            cut = {**request, 'messages': request['messages'][:point]}
            keep = render(tok, cut, args.ctx)
            prompts = dict(keep=keep, drop=without_thoughts(keep, tok))
            plan.append((history, point, cut, prompts))

    rows = []
    with closing(Engine(args.engine, args.model, args.ctx, profile=args.profile,
                        steering=args.steering, decode_plan=args.decode_plan)) as engine:
        print(json.dumps(dict(event='engine', cap=args.cap, seeds=args.seeds, **engine.identity)), flush=True)
        for history, point, request, prompts in plan:
            for arm, ids in prompts.items():
                settings = options(request, args.ctx, len(ids))
                for seed in range(args.seeds):
                    rows.append(dict(history=history, boundary=point, arm=arm, seed=seed,
                                     prompt=len(ids), prompt_sha256=digest(ids),
                                     **next_turn(engine, tok, ids, settings, seed, args.cap)))
                    print(json.dumps(rows[-1]), flush=True)
    print(json.dumps(dict(event='summary', **summarize(rows))), flush=True)


if __name__ == '__main__':
    main()
