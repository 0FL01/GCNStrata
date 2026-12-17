"""Compare native greedy decode with and without MTP (requires regex).

  python3 -B tools/nemo_oracle/speculation.py --engine ./strata-nemo \
      --model /path/model.gguf [--ctx 4096] [--tokens 128]

Two sequential processes, same arithmetic flags. Decode timings include IPC,
not model loading, prompt processing or checkpoint creation. The native MTP
counters cover the whole process, not individual requests.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import render
from serve.nemo.tekken import Tekken


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def prompts(tok, ctx):
    def user(text):
        return render(tok, {'reasoning_effort': 'low', 'messages': [
            {'role': 'user', 'content': text}]}, ctx)

    a = user('Write a Python function that merges sorted iterators using a heap. '
             'Include type hints, comments and three tests.')
    b = user('Explain why the sky changes colour at sunset in a story for children.')
    common = next(i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
    # Cross two MORE boundaries and reach sparse attention on resumption.
    notes = ''.join(f'Entry {i}: rain at dawn, clear by noon.\n' for i in range(400))
    turn = [tok.special['[INST]'], *list(tok.encode(notes))[:2050],
            *tok.encode('\nSummarize the weather in a short poem.'), tok.special['[/INST]']]
    return a[:common], a, b, turn


def compare(name, got, expected):
    for i, (actual, want) in enumerate(zip(got, expected)):
        check(actual == want, f'{name}[{i}]: got id {actual}, expected {want}')
    check(len(got) == len(expected), f'{name}: got {len(got)} ids, expected {len(expected)}')


def exercise(proc, tok, inputs, limit, reference):
    mode = 'off' if reference is None else 'on'
    outputs = {}
    seconds = 0.0

    def exchange(line):
        proc.stdin.write(line + '\n')
        proc.stdin.flush()
        reply = proc.stdout.readline().strip()
        check(reply and not reply.startswith('ERR'), f'{mode} {line[0]}: {reply or "EOF"}')
        return reply

    def prompt(name, ids, reused, cancel=False):
        reply = exchange('P ' + ' '.join(map(str, ids)))
        cursor = reused
        while reply.startswith('MORE '):
            pos = int(reply[5:])
            check(cursor < pos < len(ids), f'{name}: invalid progress {reply}')
            if cancel:
                check(pos == reused + 1024, f'{name}: unexpected committed position {pos}')
                check(exchange('X') == 'OK 0', 'cancel failed')
                report(name, mtp=mode, committed=pos, pending=len(ids)-pos)
                return pos
            cursor = pos
            reply = exchange('C')
        check(not cancel and reply == f'OK {reused}', f'{name}: {reply}, expected reuse {reused}')
        report(name, mtp=mode, prompt=len(ids), reused=reused)

    def decode(name, count):
        nonlocal seconds
        ids = []
        start = perf_counter()
        for _ in range(count):
            reply = exchange('S 0 1 1 0')
            check(reply.startswith('T '), f'{name}: {reply}')
            token = int(reply[2:])
            check(0 <= token < len(tok.raw), f'{name}: invalid token {token}')
            ids.append(token)
            if token == tok.eos:
                break
        elapsed = perf_counter() - start
        seconds += elapsed
        outputs[name] = ids
        report(name, mtp=mode, generated=len(ids), seconds=elapsed,
               tps=round(len(ids)/elapsed, 2), eos=ids[-1] == tok.eos,
               sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        if reference is not None:
            compare(name, ids, reference[name])
        return ids

    prefix, a, b, turn = inputs
    prompt('shared', prefix, 0)
    prompt('branch_a', a, len(prefix))
    # Interrupt the very first proposal before it can be verified. An exact
    # P must roll back provisional stages even though every visible id matches.
    first = decode('first', 1)
    check(first != [tok.eos], 'need a nonempty completion')
    prompt('checkpoint', a + first, len(a)+1)
    original = first + decode('tail', limit-1)
    prompt('branch_b', b, len(prefix))
    decode('sibling', limit)
    prompt('restore_a', a, len(prefix))
    replay = decode('replay', limit)
    compare('split vs uninterrupted', replay, original)

    history = a + replay
    follow = history + ([] if replay[-1] == tok.eos else [tok.eos]) + turn
    committed = prompt('cancel', follow, len(history), cancel=True)
    prompt('resume', follow, committed)
    continuation = decode('continuation', limit)
    # Restore the prompt-end checkpoint directly, including scores and hidden.
    prompt('restore_follow', follow, len(follow))
    compare('continuation replay', decode('repeat', limit), continuation)
    check(exchange('R') == 'OK', 'reset failed')
    prompt('cold_shared', prefix, 0)
    prompt('cold_a', a, len(prefix))
    compare('reset replay', decode('reset', limit), original)
    prompt('uninterrupted', follow, len(history))
    compare('cancel vs uninterrupted', decode('direct', limit), continuation)
    return outputs, seconds


def run(args, tok, inputs, reference=None):
    env = os.environ.copy()
    for key in ('STRATA_API_KEY', 'NEMO_TRACE', 'NEMO_MTP'):
        env.pop(key, None)  # Presence alone enables tracing/MTP, even with value 0.
    if reference is not None:
        env['NEMO_MTP'] = '1'
    cmd = [args.engine, args.model, str(args.ctx)]
    # serve.nemo.Engine discards stderr; capture the destructor counters without
    # blocking on a full pipe, and require a clean shutdown before the next run.
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True, encoding='ascii') as proc:
        try:
            check(proc.stdout.readline() == 'READY\n', 'engine not ready')
            outputs, elapsed = exercise(proc, tok, inputs, args.tokens, reference)
            proc.communicate('Q\n', timeout=60)
            check(proc.returncode == 0, f'engine exit {proc.returncode}')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.seek(0)
            stderr = log.read().decode(errors='replace')
            if proc.returncode:
                print(stderr[-2000:], file=sys.stderr)
    counters = re.findall(r'^mtp_verified=(\d+) accepted=(\d+)$', stderr, re.M)
    check(len(counters) == int(reference is not None), 'unexpected or missing MTP counters')
    if counters:
        verified, accepted = map(int, counters[0])
        total = sum(map(len, outputs.values()))
        check(0 < accepted < verified <= total, f'need hits and rejections: {counters}')
        report('yield', verified=verified, accepted=accepted, rejected=verified-accepted,
               acceptance=accepted/verified, accepted_per_token=accepted/total)
    return outputs, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--ctx', type=int, default=4096)
    parser.add_argument('--tokens', type=int, default=128)
    args = parser.parse_args()
    if args.tokens < 2 or not 2048 < args.ctx <= 350000:
        parser.error('need tokens >= 2 and 2048 < ctx <= 350000')
    tok = Tekken(args.model)
    inputs = prompts(tok, args.ctx)
    if len(inputs[1]) + 2*args.tokens + 1 + len(inputs[3]) > args.ctx:
        parser.error('increase --ctx or reduce --tokens for the follow-up')
    report('input', **vars(args))
    reference, off = run(args, tok, inputs)
    _, on = run(args, tok, inputs, reference)
    total = sum(map(len, reference.values()))
    report('pass', identical_ids=total, off_tps=total/off, on_tps=total/on, speedup=off/on)


if __name__ == '__main__':
    main()
