"""Compare native greedy and seeded decode with and without MTP (requires regex).

  python3 -B tools/nemo_oracle/speculation.py --engine ./strata-nemo \
      --model /path/model.gguf [--ctx 4096] [--tokens 128]

D10 target-only and Pipe3 are separate cold processes. --d9-engine adds
an independent D9 Pipe3 control (old src/native/strata-nemo and its own
adapter). Compare IDs, committed D and valid draft J, not policy counters.
--extended adds mixed sampling replay and multi-tile sibling overwrite.
--state requires Linux AF_ALG sha256. Digest work is outside timings.
--malformed also checks command rejection and unchanged digests.
--snapshot-dir requires --state and STRATA_MODEL_SHA256 from lab env.sh;
use private expendable scratch. SW/SL never crosses ELF boundaries.
Summary timings include IPC and count greedy segments only.
"""

import ast
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from contextlib import nullcontext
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


def native_env(mtp, state, d9_engine=None):
    # Never inherit scheduler overrides, RAM state, tracing or snapshot keys.
    env = {k: v for k, v in os.environ.items() if not k.startswith('NEMO_') and k != 'STRATA_API_KEY'}
    if d9_engine:
        adapter = Path(d9_engine).resolve().parents[1] / 'serve/nemo/__main__.py'
        module = ast.parse(adapter.read_text(encoding='utf-8'))
        policy, = (ast.literal_eval(node.value) for node in module.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'QUALIFIED' for t in node.targets))
        check(policy.get('NEMO_Q8I') == '1' and policy.get('NEMO_MTP') == '1'
              and all(k.startswith('NEMO_') and v.isdecimal() for k, v in policy.items()),
              'expected D9 build with original qualified adapter')
        env.update(policy)
        env.pop('NEMO_LOCK_EMBED', None)  # lab memlock limit
    if mtp:
        env.update(NEMO_MTP='1', NEMO_DRAFT_STATS='1')
    else:
        env.pop('NEMO_MTP', None)
    if state:
        env['NEMO_STATE_TEST'] = '1'
    return env


def elf_hash(binary):
    with open(binary, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def prompts(tok, ctx, effort='low'):
    def user(text):
        return render(tok, {'reasoning_effort': effort, 'messages': [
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


def sample_reply(reply, previous, *, stats, first):
    fields = reply.split()
    check(len(fields) == (4 if stats else 2) and fields[0] == 'T' and all(v.isdigit() for v in fields[1:]),
          f'invalid sample: {reply}')
    if not stats:
        return int(fields[1]), previous, None
    offered, accepted = map(int, fields[2:])
    attempts, hits = offered - previous[0], accepted - previous[1]
    check(0 <= hits <= attempts <= (0 if first else 1), f'invalid draft counter step: {reply}')
    return int(fields[1]), (offered, accepted), bool(hits) if attempts else None


def exercise(proc, tok, inputs, limit, reference, *, extended=False, states=None,
             malformed=False, draft_control=None, snapshot=False):
    mode = 'off' if reference is None else 'on'
    outputs = {}
    seconds = 0.0
    transitions = [0, 0]  # hit -> miss, hit -> hit

    def exchange(line):
        proc.stdin.write(line + '\n')
        proc.stdin.flush()
        reply = proc.stdout.readline().strip()
        check(reply and not reply.startswith('ERR'), f'{mode} {line[0]}: {reply or "EOF"}')
        return reply

    draft_states = {}
    equivalent = {
        'checkpoint': 'first', 'restore_a': 'branch_a', 'replay': 'tail',
        'cancel_cursor': 'cancel', 'rewind_single': 'cancel',
        'restore_follow': 'resume', 'repeat': 'continuation',
        'seeded_follow': 'resume', 'repeat_seeded_follow': 'resume', 'repeat_seeded': 'seeded',
        'mixed_follow': 'resume', 'exact_mixed_follow': 'resume',
        'cold_shared': 'shared', 'cold_a': 'branch_a', 'reset': 'tail',
        'uninterrupted': 'resume', 'direct': 'continuation',
        'repeat_mixed_follow': 'resume', 'repeat_mixed': 'mixed',
    }

    def state(name):
        if states is None:
            return
        digest = exchange('D')
        check(re.fullmatch('[0-9a-f]{64}', digest), f'{name}: invalid state digest')
        if reference is None:
            # Catch shared replay bugs too, even if both engines agree.
            if name in equivalent:
                check(states[equivalent[name]] == digest, f'{name}: target replay state mismatch')
            states[name] = digest
        else:
            check(states.get(name) == digest, f'{name}: committed target state mismatch')
            draft = exchange('J')
            check(re.fullmatch('[0-9a-f]{64}', draft), f'{name}: invalid draft cache digest')
            if name in equivalent:
                prior = equivalent[name]
                check(draft_states[prior] == draft, f'{name} vs {prior}: draft cache mismatch')
            if draft_control is not None:
                check(draft_control.setdefault(name, draft) == draft, f'{name}: D9/D10 draft mismatch')
            draft_states[name] = draft

    def reject_invalid():
        # Probe both a ready prompt and a live, unverified proposal. Compare
        # committed state only; the next valid command must still work.
        commands = ('D', 'J') if reference is not None else ('D',)
        before = [exchange(cmd) for cmd in commands]
        for bad in ('S 0 1 1 42.5', 'S 0 1 1 -1', 'S 0 1 1 18446744073709551616',
                    'S 0+1 1 42', 'S 0 1 1 42 0 extra', 'P 1+2', 'P 1 2x'):
            proc.stdin.write(bad + '\n')
            proc.stdin.flush()
            check(proc.stdout.readline().strip() == 'ERR invalid command or context', f'accepted {bad}')
            check([exchange(cmd) for cmd in commands] == before, f'state changed after {bad}')

    def prompt(name, ids, reused, cancel=False):
        reply = exchange('P ' + ' '.join(map(str, ids)))
        cursor = reused
        while reply.startswith('MORE '):
            pos = int(reply[5:])
            check(cursor < pos < len(ids), f'{name}: invalid progress {reply}')
            if cancel:
                check(exchange('X') == 'OK 0', 'cancel failed')
                state(name)
                report(name, mtp=mode, committed=pos, pending=len(ids)-pos)
                return pos
            cursor = pos
            reply = exchange('C')
        check(not cancel and reply == f'OK {reused}', f'{name}: {reply}, expected reuse {reused}')
        state(name)
        report(name, mtp=mode, prompt=len(ids), reused=reused)

    def decode(name, count, *, seeded=False, mixed=False):
        nonlocal seconds
        ids = []
        counters, last = (0, 0), None  # Each decode follows a new P.
        start = perf_counter()
        for i in range(count):
            # First full draw uses checkpoint scores. The next one must use
            # a fresh target projection, not the intervening draft's scores.
            if mixed and i % 2 == 0:
                command = f'S 0.7 1 0 {1729+i} 0'
            elif seeded or (mixed and i % 4 == 3):
                command = f'S 0.7 0.95 40 {1729+i} 0.01'
            else:
                command = 'S 0 1 1 0'
            reply = exchange(command)
            token, counters, hit = sample_reply(reply, counters, stats=reference is not None, first=i == 0)
            if last and hit is not None:
                transitions[int(hit)] += 1
            last = hit
            check(0 <= token < len(tok.raw), f'{name}: invalid token {token}')
            ids.append(token)
            if token == tok.eos:
                break
        elapsed = perf_counter() - start
        state(name)
        if mixed:
            check(len(ids) >= 5, f'{name}: EOS before full/greedy/full/filtered/full coverage')
        if not seeded and not mixed:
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
    if malformed:
        reject_invalid()
    # Interrupt the very first proposal before it can be verified. An exact
    # P must roll back provisional stages even though every visible id matches.
    first = decode('first', 1)
    if malformed:
        reject_invalid()
    check(first != [tok.eos], 'need a nonempty completion')
    if snapshot:
        saved = a + first
        digest = hashlib.sha256(struct.pack(f'<{len(saved)}i', *saved)).hexdigest()
        check(exchange(f'SW {digest} {digest}') == f'OK {len(saved)}', 'snapshot write failed')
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
    # Checkpoint the exact X cursor, overwrite the first pending row, then
    # rewind to it. The original suffix must match an uninterrupted run.
    prompt('cancel_cursor', follow[:committed], committed)
    other = tok.eos if follow[committed] != tok.eos else tok.special['[INST]']
    prompt('diverge', follow[:committed] + [other], committed)
    if extended:
        prompt('rewind_single', follow[:committed], committed)
        # Cross two maximum-size microtiles and include a one-row tail.
        # The sibling may run past the end of the pending suffix.
        rows = 2 * 256 + 1
        prompt('diverge_tiles', follow[:committed] + [other] * rows, committed)
    prompt('resume', follow, committed)
    continuation = decode('continuation', limit)
    # Restore the prompt-end checkpoint directly, including scores and hidden.
    prompt('restore_follow', follow, len(follow))
    compare('continuation replay', decode('repeat', limit), continuation)
    prompt('seeded_follow', follow, len(follow))
    sampled = decode('seeded', limit, seeded=True)
    prompt('repeat_seeded_follow', follow, len(follow))
    compare('seeded replay', decode('repeat_seeded', limit, seeded=True), sampled)
    if extended:
        prompt('mixed_follow', follow, len(follow))
        prompt('exact_mixed_follow', follow, len(follow))
        mixed = decode('mixed', limit, mixed=True)
    check(exchange('R') == 'OK', 'reset failed')
    prompt('cold_shared', prefix, 0)
    prompt('cold_a', a, len(prefix))
    compare('reset replay', decode('reset', limit), original)
    prompt('uninterrupted', follow, len(history))
    compare('cancel vs uninterrupted', decode('direct', limit), continuation)
    if extended:
        prompt('repeat_mixed_follow', follow, len(follow))
        compare('mixed replay', decode('repeat_mixed', limit, mixed=True), mixed)
    if reference is not None:
        report('transitions', hit_miss=transitions[0], hit_hit=transitions[1])
        check(all(transitions), 'need consecutive hit/miss and hit/hit; increase --tokens')
    if snapshot:
        check(exchange('R') == 'OK', 'snapshot reset failed')
        check(exchange(f'SL {digest} {digest}') == f'OK {len(saved)}', 'snapshot load failed')
        check(exchange('D') == states['first'] and exchange('J') == draft_states['first'],
              'snapshot committed state mismatch')
        # SL restores a live proposal, unlike a fresh P. Compare its next draw.
        token, _, _ = sample_reply(exchange('S 0 1 1 0'), (0, 0), stats=True, first=False)
        check(token == original[1], 'snapshot continuation mismatch')
        report('snapshot', restored=len(saved), next_id=token)
    return outputs, seconds


def run(args, tok, inputs, reference=None, *, states=None, draft_control=None, d9=False):
    binary = args.d9_engine if d9 else args.engine
    mtp = reference is not None
    env = native_env(mtp, states is not None, binary if d9 else None)
    sha = elf_hash(binary)
    report('arm', engine='D9' if d9 else 'D10', mtp=mtp, elf_sha256=sha)
    snapshot = bool(args.snapshot_dir and mtp and not d9)
    scratch = tempfile.TemporaryDirectory(dir=args.snapshot_dir) if snapshot else nullcontext()
    with scratch as root:
        if snapshot:
            env.update(NEMO_SNAP_DIR=root, NEMO_SNAP_MODEL=env['STRATA_MODEL_SHA256'], NEMO_SNAP_ARITH=sha)
        cmd = [binary, args.model, str(args.ctx)]
        return launch(cmd, env, args, tok, inputs, reference, states, draft_control, snapshot)


def launch(cmd, env, args, tok, inputs, reference, states, draft_control, snapshot):
    # serve.nemo.Engine discards stderr; capture the destructor counters without
    # blocking on a full pipe, and require a clean shutdown before the next run.
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True, encoding='ascii') as proc:
        try:
            check(proc.stdout.readline() == 'READY\n', 'engine not ready')
            outputs, elapsed = exercise(proc, tok, inputs, args.tokens, reference,
                                        extended=args.extended, states=states, malformed=args.malformed,
                                        draft_control=draft_control, snapshot=snapshot)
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
        check(0 < accepted < verified <= total + int(snapshot), f'need hits and rejections: {counters}')
        report('yield', verified=verified, accepted=accepted, rejected=verified-accepted,
               acceptance=accepted/verified, accepted_per_token=accepted/(total + int(snapshot)))
    return outputs, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--d9-engine')
    parser.add_argument('--snapshot-dir')
    parser.add_argument('--effort', choices=('low', 'max'), default='low')
    parser.add_argument('--model', required=True)
    parser.add_argument('--ctx', type=int, default=4096)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--extended', action='store_true', help='check mixed replay and sibling overwrite')
    parser.add_argument('--state', action='store_true', help='compare target state and MTP cache digests')
    parser.add_argument('--malformed', action='store_true', help='test invalid commands (requires --state)')
    args = parser.parse_args()
    if args.d9_engine and elf_hash(args.d9_engine) == elf_hash(args.engine):
        parser.error('D9 control must be a different ELF')
    if args.snapshot_dir and (not args.state or not re.fullmatch('[0-9a-f]{64}', os.getenv('STRATA_MODEL_SHA256', ''))):
        parser.error('--snapshot-dir requires --state and STRATA_MODEL_SHA256')
    if args.malformed and not args.state:
        parser.error('--malformed requires --state')
    if args.tokens < 2 or not 2048 < args.ctx <= 500000:
        parser.error('need tokens >= 2 and 2048 < ctx <= 500000')
    tok = Tekken(args.model)
    inputs = prompts(tok, args.ctx, args.effort)
    if len(inputs[1]) + 2*args.tokens + 1 + len(inputs[3]) > args.ctx:
        parser.error('increase --ctx or reduce --tokens for the follow-up')
    if args.extended:
        micro = 256
        if args.tokens < 5:
            parser.error('--extended needs >=5 tokens')
        if len(inputs[1]) + args.tokens + 1 + len(inputs[3]) + 2 * micro > args.ctx:
            parser.error('increase --ctx for the multi-tile sibling')
    report('input', **{k: v for k, v in vars(args).items() if k not in ('extended', 'state', 'malformed') or v})
    states = {} if args.state else None
    reference, off = run(args, tok, inputs, states=states)
    drafts = {} if args.state else None
    _, on = run(args, tok, inputs, reference, states=states, draft_control=drafts)
    if args.d9_engine:
        run(args, tok, inputs, reference, states=states, draft_control=drafts, d9=True)
    if states is not None:
        check(len(states) == len(drafts) and (not args.extended or len(states) == 32), 'missing boundaries')
        report('state', identical_boundaries=len(states), draft_boundaries=len(drafts))
    total = sum(map(len, reference.values()))
    if args.extended and args.tokens == 128:
        check(total == 1408, f'early EOS: only {total}/1408 IDs covered')
    greedy = sum(len(ids) for name, ids in reference.items() if not name.endswith(('seeded', 'mixed')))
    digest = hashlib.sha256(json.dumps(reference, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    report('pass', sha256=digest, identical_ids=total, greedy_ids=greedy,
           off_tps=greedy/off, on_tps=greedy/on, speedup=off/on)


if __name__ == '__main__':
    main()
