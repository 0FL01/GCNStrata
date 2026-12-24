"""Learn the t2-credit gate from verified outcomes of our own TRAIN rollouts.

The gate scales T2's second-route response at block 12 on each steered THINK
row (age > 64), .5*(1+tanh(v.x+b)). v=b=0 is plain T2. Weights stay frozen. The
policy gradient is REINFORCE: the client samples at T=1 with no filter, so
replaying a rollout's own IDs under +/- probes of a few fixed directions
measures d log P(turn)/d gate without autograd.

  C="python3 -B tools/nemo_oracle/credit.py"
  G="--engine ./native/strata-nemo --model H5.gguf --steer axis.bin --rollouts train.jsonl"
  $C zero zero.gate
  $C basis     $G --out basis.json --shared
  $C reference $G --out reference.json                      (plain t2 process)
  NEMO_CREDIT_SCORE=scalar $C price $G --basis basis.json --out scalar.json  # also batch/check
  $C parity    $G --basis basis.json --reference reference.json
  $C replay    $G --basis basis.json --out scores.jsonl
  $C fit --scores scores.jsonl --basis basis.json --steer axis.bin --out fit/
  $C compare --rollouts heldout.jsonl --scores scores.jsonl --a SHA --b t2

Each command starts at most one engine and waits for it to exit. zero, fit and
compare are CPU only. Never serve a process that has NEMO_CREDIT_LAB set.

Rollouts are 0600 JSONL, one trajectory per line, main Solo session only:
  schema "nemo-credit/1"; split "train" or "heldout"
  project, root, rollout   root = identical task, files and prefix; train >= 2
  stamp      one string for the client/OCM/engine arithmetic epoch
  policy     "t2", or the SHA-256 of the gate that generated the rollout
  sampling   [1, 1, 0, 0] = temperature, top_p, top_k, min_p as actually used
  budget_s, elapsed_s   elapsed_s = visible completion (TTCR), or the stop
  checks0    share of independent hidden checks passing at the start, 0..1
  forced     leading turns copied from a shared prefix, not sampled (default 0)
  turns      [{prompt, output, start_s, checks, tool_failed}]
    prompt   IDs, or {keep, ids}: the previous prompt+output cut to keep, + ids
    output   every sampled ID including EOS, also for a turn cut by the deadline
    checks   the same share after this turn's tools, graded offline; null = same
    tool_failed  reported only: a failing test can be useful evidence
  delivered  the visible result arrived in budget with its tests and docs
  durable    the final revision passes every independent check (last checks = 1)

Return of a rollout, with every constant fixed in WEIGHTS below:
  delivered and durable:  1 + .5*(checks gained) - elapsed_s/budget_s
  anything else:              .5*(net checks at the final revision) - 1
A failure is always charged the whole budget, so stopping early never pays.
Token counts, thought length, calls and tool failures are not in the reward.

Output is one JSON object per stdout line. "progress" has monotone done/total
in scored IDs; the last line is "done". Files are 0600 and replaced
atomically. replay resumes per arm (OUT.partial) and per rollout; a changed
grade is refreshed without replay, changed IDs are refused. Scores hold no IDs.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

WIDTH, VOCAB, EOS, CTX = 3072, 262144, 2, 500000
SCHEMA = 'nemo-credit/1'
# Fixed before fitting. Do not tune them on held-out projects. Speed 1 is about
# one verified delivery per budget, the exchange rate of deliveries per hour.
WEIGHTS = dict(delivery=1.0, checks=0.5, speed=1.0)
PROBE = 0.25     # finite-difference step, in standard deviations of a feature
RIDGE = 1.0      # Fisher shrinkage
KL = 1.0         # nats per trajectory between the new policy and its parent
CAP = 0.5        # RMS bound on v.x+b; tanh stays close to linear
STEERED = 64     # native T2 acts on THINK ages above this
BLOCK = 256      # steered rows per calibration block


def need(ok, message):
    if not ok:
        raise SystemExit(f'credit: {message}')


def tell(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def mean(rows):
    rows = list(rows)
    return [math.fsum(col) / len(rows) for col in zip(*rows)]


def matvec(a, x):
    return [dot(row, x) for row in a]


def solve(a, b):
    """Gaussian elimination with partial pivoting for a small dense system."""
    n = len(b)
    a = [list(row) + [v] for row, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        need(a[p][i] != 0, 'singular system')
        a[i], a[p] = a[p], a[i]
        for r in range(i + 1, n):
            f = a[r][i] / a[i][i]
            for c in range(i, n + 1):
                a[r][c] -= f * a[i][c]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (a[i][n] - math.fsum(a[i][c] * x[c] for c in range(i + 1, n))) / a[i][i]
    return x


# ---- files -----------------------------------------------------------------

def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def save(path, data):
    """Replace a private file atomically."""
    tmp = f'{path}.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_private(path):
    need(not os.stat(path).st_mode & 0o077, f'{path} must be 0600')
    return Path(path).read_text(encoding='utf-8')


def read_lines(path):
    return [json.loads(line) for line in read_private(path).splitlines() if line.strip()]


def pack(limit, offset, v):
    need(len(v) == WIDTH, 'wrong gate width')
    return struct.pack(f'<{WIDTH + 2}f', limit, offset, *v)


ZERO = pack(1, 0, [0.0] * WIDTH)


def unpack(data):
    need(len(data) == 4 * (WIDTH + 2), 'wrong gate size')
    limit, offset, *v = struct.unpack(f'<{WIDTH + 2}f', data)
    need(all(map(math.isfinite, (limit, offset, *v))), 'nonfinite gate')
    return limit, offset, v


def directions(steer, seed, count):
    """The effort axis, then seeded random signs. No outcome picks a direction."""
    data = Path(steer).read_bytes()
    need(len(data) == 12 * WIDTH, 'expected the FP32 T2 axis')
    axis = struct.unpack(f'<{3 * WIDTH}f', data)
    first = [axis[i] + axis[i + WIDTH] + axis[i + 2 * WIDTH] for i in range(WIDTH)]
    scale = math.sqrt(WIDTH / dot(first, first))
    rng = random.Random(seed)
    return [[scale * x for x in first]] + [[1.0 - 2 * rng.getrandbits(1) for _ in range(WIDTH)]
                                           for _ in range(count - 1)]


def load_basis(path, steer):
    basis = json.loads(read_private(path))
    need(basis['steer'] == sha(Path(steer).read_bytes()), 'basis belongs to another axis')
    basis['vectors'] = directions(steer, basis['seed'], len(basis['mean']))
    return basis


def move(base, basis, coefficients):
    """Gate whose v.x+b is the parent's plus coefficients . whitened features."""
    limit, offset, v = unpack(base)
    need(limit == 1, 'parent gate must have limit 1')
    for c, p, mu, sd in zip(coefficients, basis['vectors'], basis['mean'], basis['sd']):
        offset -= c * mu / sd
        v = [a + c * b / sd for a, b in zip(v, p)]
    return pack(1, offset, v)


# ---- rollouts ----------------------------------------------------------------

def label(row):
    return f"{row.get('project')}/{row.get('root')}/{row.get('rollout')}"


def check_outcome(row, split):
    name = label(row)
    need(row.get('schema') == SCHEMA and row.get('split') == split, f'{name}: need a {split} row')
    need(all(isinstance(row.get(k), str) and row[k] for k in ('project', 'root', 'rollout', 'stamp', 'policy')),
         f'{name}: missing identity')
    need(row['sampling'] == [1, 1, 0, 0], f'{name}: only unfiltered T=1 has this score function')
    need(type(row['delivered']) is bool and type(row['durable']) is bool, f'{name}: missing outcome')
    forced, turns = row.setdefault('forced', 0), row['turns']
    need(0 <= forced < len(turns) and row['budget_s'] > 0, f'{name}: no sampled turns')
    need(not row['delivered'] or row['elapsed_s'] <= row['budget_s'], f'{name}: delivered after the budget')
    last, checks = 0, row['checks0']
    need(0 <= checks <= 1, f'{name}: invalid checks0')
    for turn in turns:
        need(last <= turn['start_s'] <= row['elapsed_s'], f'{name}: turn times out of order')
        last = turn['start_s']
        checks = checks if turn['checks'] is None else turn['checks']
        need(0 <= checks <= 1, f'{name}: invalid checks')
    # An earlier passing revision that later regressed is not a success.
    need(not row['durable'] or checks == 1, f'{name}: durable, but the final revision fails checks')
    return name


def load_rollouts(path, split):
    rows, seen = read_lines(path), set()
    need(rows, 'no rollouts')
    for row in rows:
        name = check_outcome(row, split)
        need(name not in seen, f'{name}: duplicate')
        seen.add(name)
    need(len({row['stamp'] for row in rows}) == 1, 'do not pool client or engine epochs')
    return rows


def sampled(row):
    """(prompt, output) for every turn this rollout sampled itself."""
    before = []
    for i, turn in enumerate(row['turns']):
        prompt, output = turn['prompt'], turn['output']
        if isinstance(prompt, dict):
            need(0 <= prompt['keep'] <= len(before), 'prompt keeps more than the previous turn')
            prompt = before[:prompt['keep']] + prompt['ids']
        need(prompt and output and len(prompt) + len(output) < CTX and
             all(type(t) is int and 0 <= t < VOCAB for t in itertools.chain(prompt, output)), 'invalid IDs')
        before = prompt + output
        if i >= row['forced']:
            yield prompt, output


def tags(row):
    """Bind scores to the exact IDs, separately from grades that may be revised."""
    return dict(tokens=sha(canonical([row[k] for k in ('project', 'root', 'rollout', 'policy', 'sampling', 'forced')] +
                                     [[t['prompt'], t['output']] for t in row['turns']])),
                opening=sha(canonical(next(sampled(row))[0])),
                draws=sha(canonical([t['output'] for t in row['turns'][row['forced']:]])))


def by_root(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['project'], row['root']].append(row)
    return dict(sorted(groups.items()))


def check_groups(rows):
    for (_, root), group in by_root(rows).items():
        need(len(group) >= 2, f'{root}: needs at least two rollouts')
        need(len({(r['opening'], r['budget_s'], r['checks0']) for r in group}) == 1,
             f'{root}: rollouts do not share one first prompt, budget and starting state')
        need(len({r['draws'] for r in group}) == len(group), f'{root}: the same draws appear twice')


# ---- steered rows ------------------------------------------------------------

def controls(model):
    """IDs of [THINK], [/THINK] and [TOOL_CALLS] from the GGUF header."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from serve.nemo.tekken import metadata
    with open(model, 'rb') as f:
        special = metadata(f)['tokenizer.ggml.tokens'][:1000]
    return tuple(special.index(name) for name in ('[THINK]', '[/THINK]', '[TOOL_CALLS]'))


def steered(prompt, output, ids):
    """Output rows on which native T2 acts; mirrors ThinkTokens::age."""
    start, *ends = ids
    ends, age = {*ends, EOS}, 0
    for back, token in enumerate(reversed(prompt), 1):
        if token == start:
            age = back
        if token == start or token in ends:
            break
    rows = []
    for i, token in enumerate(output):
        age = 1 if token == start else age + 1 if age and token not in ends else 0
        if age > STEERED:
            rows.append(i)
    return rows


def blocks(row, ids):
    """(turn, first output row, rows, IDs before it) of consecutive steered rows."""
    for turn, (prompt, output) in enumerate(sampled(row)):
        rows = steered(prompt, output, ids)
        for _, run in itertools.groupby(enumerate(rows), lambda x: x[1] - x[0]):
            run = [i for _, i in run]
            for at in range(0, len(run), BLOCK):
                size = min(BLOCK, len(run) - at)
                if size >= 64:
                    yield turn, run[at], size, len(prompt) + run[at]


def spread(rows, count):
    """Distinct projects first, then roots, then siblings. Outcomes are not read."""
    seen, keyed = Counter(), []
    for row in rows:
        root = row['project'], row['root']
        if not seen[root]:
            seen[row['project']] += 1
            seen[root, 'index'] = seen[row['project']]
        seen[root] += 1
        keyed.append((seen[root], seen[root, 'index'], len(keyed)))
    return [rows[i] for *_, i in sorted(keyed)[:count]]


# ---- native replay -----------------------------------------------------------

def score_mode():
    mode = os.getenv('NEMO_CREDIT_SCORE', 'scalar')
    need(mode in ('scalar', 'batch', 'check'), 'unknown credit head')
    return mode


class Native:
    KEEP = ('PATH', 'HOME', 'LD_LIBRARY_PATH', 'LANG', 'LC_ALL', 'TMPDIR', 'OPENBLAS_NUM_THREADS',
            'CUDA_VISIBLE_DEVICES')

    def __init__(self, args, profile='t2-credit'):
        self.tmp = tempfile.TemporaryDirectory(prefix='credit-')  # 0700
        # Allowlist: the engine needs its runtime, never the caller's secrets.
        env = {k: v for k, v in os.environ.items() if k in self.KEEP or k.startswith(('HIP_', 'HSA_', 'ROCR_', 'GPU_'))}
        env.update(NEMO_MTP='1', NEMO_LOCK_EMBED='1', NEMO_RAM_MIB='32768', NEMO_DECODE_PLAN='mi50',
                   NEMO_STATE_TEST='1', NEMO_PROFILE=profile, NEMO_STEER=str(Path(args.steer).resolve()))
        # Follow tools/lab/env.sh on the 8 MiB memlock lab worker only.
        # Never clear a requested embedding lock. Production does not run this CLI.
        if os.getenv('STRATA_PROGRESS') and 'NEMO_LOCK_EMBED' not in os.environ:
            env.pop('NEMO_LOCK_EMBED')
        if os.getenv('NEMO_PAR_LOAD') == '1':
            env['NEMO_PAR_LOAD'] = '1'
        if profile == 't2-credit':
            env.update(NEMO_CREDIT_LAB='1', NEMO_CREDIT=str(self.write(ZERO)), NEMO_CREDIT_SHA256=sha(ZERO),
                       NEMO_CREDIT_SCORE=score_mode())
            if os.getenv('NEMO_CREDIT_TIMES') == '1':
                env['NEMO_CREDIT_TIMES'] = '1'
        self.proc = subprocess.Popen([args.engine, args.model, str(CTX)], env=env, text=True, encoding='ascii',
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = self.proc.stdout.readline().strip()
        if ready != f'READY {profile} mi50 h5mx1':
            self.__exit__(SystemExit)
            need(False, f'engine not ready: {ready or "EOF"}')

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        try:
            if kind is None and self.proc.poll() is None:
                self.proc.communicate('Q\n', timeout=120)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.proc.stdout.close()
            self.tmp.cleanup()

    def write(self, gate):
        path = Path(self.tmp.name) / 'gate'
        path.write_bytes(gate)
        return path

    def call(self, line, kind=()):
        self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline().split()
        need(reply and (not kind or reply[0] in kind), f'{line.split()[0]}: {reply[0] if reply else "EOF"}')
        if os.getenv('STRATA_PROGRESS') and reply[0] in ('MORE', 'OK', 'G'):
            with open(os.environ['STRATA_PROGRESS'], 'a') as log:
                print('credit', reply[0], reply[1], file=log)
        return reply

    def install(self, gate):
        self.call(f'GA {sha(gate)} {self.write(gate)}', ('OK',))

    def prompt(self, ids):
        reply = self.call('P ' + ' '.join(map(str, ids)), ('OK', 'MORE'))
        while reply[0] == 'MORE':
            reply = self.call('C', ('OK', 'MORE'))
        return int(reply[1])

    def append(self, ids, expected, scored=True):
        """[log P, steered rows, sum u, sum u^2]. Native must steer the same rows."""
        _, n, logp, late, total, square = self.call(f'GS {int(scored)} ' + ' '.join(map(str, ids)), ('G',))
        need(int(n) == len(ids), 'short replay')
        need(int(late) == expected, f'native steered {late} rows, IDs say {expected}')
        out = [float(logp), int(late), float(total), float(square)]
        need(all(map(math.isfinite, out)), 'nonfinite replay')
        return out

    def draw(self, prefix, seed, count=BLOCK):
        self.prompt(prefix)
        ids = []
        while len(ids) < count and EOS not in ids[-1:]:
            ids.append(int(self.call(f'S 1 1 0 {seed + len(ids)}', ('T',))[1]))
        return ids

    def live(self, prefix, ids):
        """Continue mid-thought until a draw stays steered for long enough."""
        for seed in (1000, 2000, 3000, 4000):
            out = self.draw(prefix, seed)
            if len(steered(prefix, out, ids)) >= 64:
                return out, seed
        need(False, 'four live draws closed the thought within 64 rows')

    def state(self):
        out = [self.call(name)[0] for name in 'DJ']
        need(all(len(x) == 64 for x in out), 'invalid state digest')
        return out


def basis_command(args):
    rows, ids = load_rollouts(args.rollouts, 'train'), controls(args.model)
    # Scales only: at most four rollouts, blocks spread over all their turns.
    # A passive gate (limit 0) leaves T2 unchanged and reports v.x.
    pool = [(row, block) for row in spread(rows, 4) for block in blocks(row, ids)]
    if len(pool) > args.blocks:
        pool = [pool[(2 * i + 1) * len(pool) // (2 * args.blocks)] for i in range(args.blocks)]
    total = sum(size for _, (_, _, size, _) in pool)
    need(total >= 1024, f'only {total} steered rows in the training rollouts')
    out = dict(seed=args.seed, steer=sha(Path(args.steer).read_bytes()), engine=sha(Path(args.engine).read_bytes()),
               rows=total, mean=[], sd=[], blocks=[[label(row), turn, at, size] for row, (turn, at, size, _) in pool])
    axes = [pack(0, 0, v) for v in directions(args.steer, args.seed, args.features)]
    sums, squares = [0.] * len(axes), [0.] * len(axes)
    shared = getattr(args, 'shared', False)
    done = 0
    with Native(args) as native:
        for start in range(1 if shared else len(axes)):
            native.install(axes[start])
            for _, group in itertools.groupby(pool, lambda x: label(x[0])):
                group = list(group)
                wanted = defaultdict(list)
                for _, (turn, at, size, _) in group:
                    wanted[turn].append((at, size))
                for turn, (prompt, output) in enumerate(sampled(group[0][0])):
                    for at, size in wanted[turn]:
                        prefix = prompt + output[:at]
                        for j in (range(len(axes)) if shared else (start,)):
                            reused = native.prompt(prefix)
                            if shared:
                                need(not j or reused == len(prefix), 'lost the calibration checkpoint')
                                gate = axes[j]
                                reply = native.call(f'GV {sha(gate)} {native.write(gate)}', ('OK',))
                                need(int(reply[1]) == len(prefix), 'passive swap moved the cursor')
                            _, _, a, b = native.append(output[at:at + size], size, False)
                            sums[j] += a
                            squares[j] += b
                            done += size
                            tell('progress', command='basis', done=done, total=total * args.features)
    for s, q in zip(sums, squares):
        var = q / total - (s / total) ** 2
        need(var > 0, 'constant feature')
        out['mean'].append(s / total)
        out['sd'].append(math.sqrt(var))
    save(args.out, canonical(out))
    tell('done', command='basis', sha256=sha(canonical(out)), rows=total, mean=out['mean'], sd=out['sd'])


def parity_window(args, ids):
    """The shallowest full block of real steered rows, to keep cold prefills short."""
    rows = load_rollouts(args.rollouts, 'train')
    found = [(depth, i, turn, at) for i, row in enumerate(rows)
             for turn, at, size, depth in blocks(row, ids) if size == BLOCK]
    need(found, f'no thought has {BLOCK} consecutive steered rows')
    _, i, turn, at = min(found)
    row = rows[i]
    prompt, output = list(sampled(row))[turn]
    return prompt + output[:at], output[at:at + BLOCK], dict(tokens=tags(row)['tokens'], turn=turn, start=at)


def reference_command(args):
    """Plain T2 on the parity window, cached so that no two engines overlap."""
    ids = controls(args.model)
    prefix, actual, window = parity_window(args, ids)
    with Native(args, 't2') as native:
        native.prompt(prefix + actual)
        cold = native.state()
        drawn, seed = native.live(prefix, ids)
        live = native.state()
    out = dict(window=window, engine=sha(Path(args.engine).read_bytes()), steer=sha(Path(args.steer).read_bytes()),
               cold=cold, live=live, seed=seed, drawn=sha(canonical(drawn)))
    save(args.out, canonical(out))
    tell('done', command='reference', depth=len(prefix), drawn=len(drawn), engine=out['engine'])


def price_command(args):
    """Time the same real TRAIN suffixes with and without the known-token head.

    Compare runs with scalar/batch/check by rows (including D/J and exact logp),
    not time to start a second engine or time spent in the state oracle.
    """
    from time import perf_counter
    ids = controls(args.model)
    rows = load_rollouts(args.rollouts, 'train')
    basis = load_basis(args.basis, args.steer)
    # Distinct purposes: draw/scale boundaries, an actual medium response,
    # and a long response spanning the native chunk. Prefer cheap prefixes.
    choices = [(len(p), i, j, len(o)) for i, r in enumerate(rows) for j, (p, o) in enumerate(sampled(r))]
    need(choices, 'no TRAIN case')
    def pick(size):
        _, i, j, _ = min(choices, key=lambda x: (x[3] < size, x[0] if x[3] >= size else -x[3]))
        return next(itertools.islice(sampled(rows[i]), j, None))
    p, o = pick(1024)
    long_p, long_o = pick(8193)
    lengths = sorted({min(n, len(o)) for n in (1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 193, 257, 960, 1024)})
    pool = [(p, o[:n]) for n in lengths] + [(p, o), (long_p, long_o)]
    results = []
    with Native(args) as native:
        native.install(ZERO)
        native.prompt(p)
        native.append(o[:65], len(steered(p, o[:65], ids)))  # scratch and kernel warmup
        for i, (prompt, output) in enumerate(pool):
            late = len(steered(prompt, output, ids))
            stats = dict(case=i, depth=len(prompt), rows=len(output), late=late,
                         tape=sha(canonical([prompt, output])))
            # Cross the order to avoid pricing first-touch or restore as head cost.
            repeats = 2 if i >= len(lengths) - 2 else 1
            for rep in range(repeats):
                observed = None
                for scored in (bool(rep), not rep):
                    start = perf_counter()
                    native.prompt(prompt)
                    ready = perf_counter()
                    result = native.append(output, late, scored)
                    end = perf_counter()
                    state = native.state()
                    # S samples from the committed tip after GS, not a new P.
                    # No IDs leave the host; catch stale head or scratch use.
                    draws = [int(native.call(f'S 1 1 0 {seed}', ('T',))[1]) for seed in range(4)]
                    need(not observed or (state, draws) == observed, 'head changed state or continuation')
                    observed = state, draws
                    results.append(dict(**stats, rep=rep, scored=scored, state=state, draws=sha(canonical(draws)), value=result,
                                        prefill_s=ready - start, wall_s=end - ready))
        # Same central differences as the learner. All arms start empty;
        # no derivative may use a state produced by a different gate.
        prefix, actual, _ = parity_window(args, ids)
        slopes = []
        for j in range(len(basis['mean'])):
            lp = []
            for sign in (1, -1):
                native.install(move(ZERO, basis, [sign * PROBE * (i == j) for i in range(len(basis['mean']))]))
                native.prompt(prefix)
                lp.append(native.append(actual, BLOCK)[0])
            slopes.append((lp[0] - lp[1]) / (2 * PROBE))
    report = dict(engine=sha(Path(args.engine).read_bytes()), basis=sha(Path(args.basis).read_bytes()),
                  scorer=score_mode(), prices=results, slopes=slopes)
    save(args.out, canonical(report))
    times = [sum(t['wall_s'] for t in results if t['scored'] == mode) for mode in (False, True)]
    tell('done', command='price', scorer=score_mode(), cases=len(pool), slopes=slopes,
         rows=sum(t['rows'] for t in results if t['scored']), unscored_s=times[0], scored_s=times[1])


def parity_command(args):
    """Zero gate = T2; live = replay = cold; and the gate really moves log P."""
    ids, basis = controls(args.model), load_basis(args.basis, args.steer)
    prefix, actual, window = parity_window(args, ids)
    ref = json.loads(read_private(args.reference))
    need(ref['window'] == window and ref['steer'] == basis['steer'], 'reference covers another window or axis')
    m = len(basis['mean'])
    active = move(ZERO, basis, [0.5] + [0.0] * (m - 1))
    _, offset, v = unpack(active)
    effects = []
    with Native(args) as native:
        native.install(ZERO)
        native.prompt(prefix + actual)
        need(native.state() == ref['cold'], 'zero gate differs from plain T2 after cold prefill')
        drawn = native.draw(prefix, ref['seed'])
        need(sha(canonical(drawn)) == ref['drawn'], 'zero gate draws differ from plain T2')
        need(native.state() == ref['live'], 'zero gate differs from plain T2 after live decode')
        native.prompt(prefix)
        zero = native.append(actual, BLOCK)[0]
        need(native.state() == ref['cold'], 'scored replay differs from cold prefill')
        native.prompt(prefix)
        need(native.append(actual, BLOCK)[0] == zero, 'log P is not reproducible')
        native.install(pack(0, offset, v))
        native.prompt(prefix + actual)
        need(native.state() == ref['cold'], 'passive gate differs from the zero gate')
        tell('progress', command='parity', done=1, total=3)

        native.install(active)
        drawn, _ = native.live(prefix, ids)
        live = native.state()
        native.prompt(prefix)
        native.append(drawn, len(steered(prefix, drawn, ids)))
        need(native.state() == live, 'active gate: scored replay differs from live decode')
        native.install(active)
        native.prompt(prefix + drawn)
        need(native.state() == live, 'active gate: cold prefill differs from live decode')
        # D contains the gate's hash, so only J (the MTP cache, written from
        # target hidden rows) and log P show that the computation changed.
        native.prompt(prefix + actual)
        need(native.state()[1] != ref['cold'][1], 'active gate left every hidden row unchanged')
        tell('progress', command='parity', done=2, total=3)

        for j in range(m):
            slopes = []
            for h in (PROBE, PROBE / 2):
                logp = []
                for sign in (1, -1):
                    native.install(move(ZERO, basis, [sign * h * (i == j) for i in range(m)]))
                    native.prompt(prefix)
                    logp.append(native.append(actual, BLOCK)[0])
                slopes.append((logp[0] - logp[1]) / (2 * h))
            effects.append(dict(nats=2 * PROBE * slopes[0], slope=slopes[0], half_step_slope=slopes[1]))
    need(any(abs(e['nats']) >= 1e-3 for e in effects), f'no measurable log P sensitivity: {effects}')
    engine = sha(Path(args.engine).read_bytes())
    tell('done', command='parity', depth=len(prefix), nats_per_id=-zero / BLOCK, sensitivity=effects, engine=engine,
         same_engine=engine == ref['engine'], basis=sha(Path(args.basis).read_bytes()))


def replay_command(args):
    base = Path(args.base).read_bytes() if args.base else ZERO
    basis, ids = load_basis(args.basis, args.steer), controls(args.model)
    identity = dict(basis=sha(Path(args.basis).read_bytes()), base=sha(base), probe=PROBE,
                    engine=sha(Path(args.engine).read_bytes()))
    if score_mode() != 'scalar':
        identity['score_mode'] = score_mode()
    rows = load_rollouts(args.rollouts, 'train')
    names = {identity['base']} | ({'t2'} if base == ZERO else set())
    need(all(row['policy'] in names for row in rows), 'rollouts were sampled by a different gate; pass it as --base')
    for row in rows:
        row.update(tags(row))
    check_groups(rows)

    scores = {label(r): r for r in read_lines(args.out)} if os.path.exists(args.out) else {}
    need(all(r['identity'] == identity for r in scores.values()), 'existing scores use another basis, gate or engine')
    need(all(r['stamp'] == rows[0]['stamp'] for r in scores.values()), 'existing scores use another epoch')

    def store(row, measured):
        kept = {k: v for k, v in row.items() if k != 'turns'}
        kept['turns'] = [{k: t.get(k) for k in ('start_s', 'checks', 'tool_failed')} for t in row['turns']]
        scores[label(row)] = dict(kept, identity=identity, **measured)
        save(args.out, b''.join(canonical(r) + b'\n' for r in scores.values()))

    pending = []
    for row in rows:
        old = scores.get(label(row))
        if old:
            need(old['tokens'] == row['tokens'], f'{label(row)}: IDs changed since it was scored')
            store(row, {k: old[k] for k in ('scored', 'drift')})  # grades may be newer
        else:
            pending.append(row)

    m = len(basis['mean'])
    arms = [base] + [move(base, basis, [s * PROBE * (i == j) for i in range(m)]) for j in range(m) for s in (1, -1)]
    partial, done = f'{args.out}.partial', 0
    total = len(arms) * sum(len(t['output']) for r in pending for t in r['turns'][r['forced']:])
    if pending:
        with Native(args) as native:
            for row in pending:
                turns = [(p, o, len(steered(p, o, ids))) for p, o in sampled(row)]
                state = dict(identity=identity, tokens=row['tokens'], results=[])
                if os.path.exists(partial):
                    old = json.loads(read_private(partial))
                    if (old['identity'], old['tokens']) == (identity, row['tokens']):
                        state = old
                size = sum(len(o) for _, o, _ in turns)
                done += size * len(state['results'])
                for k in range(len(state['results']), len(arms)):
                    native.install(arms[k])
                    result = []
                    for prompt, output, late in turns:
                        native.prompt(prompt)
                        result.append(native.append(output, late))
                        done += len(output)
                        tell('progress', command='replay', rollout=label(row), arm=k + 1, arms=len(arms),
                             turn=len(result), turns=len(turns), done=done, total=total)
                    state['results'].append(result)
                    save(partial, canonical(state))
                store(row, summarize(turns, state['results'], m))
                os.unlink(partial)
    tell('done', command='replay', rollouts=len(scores), scored_now=len(pending), identity=identity)


def summarize(turns, results, m):
    """Central differences per turn, and how far calibration was off (in sd)."""
    scored, drift = [], []
    for i, (_, output, late) in enumerate(turns):
        l0 = results[0][i][0]
        plus, minus = ([results[k + 2 * j][i][0] for j in range(m)] for k in (1, 2))
        scored.append(dict(n=len(output), late=late, logp=l0,
                           score=[(a - b) / (2 * PROBE) for a, b in zip(plus, minus)],
                           second=[(a + b - 2 * l0) / PROBE ** 2 for a, b in zip(plus, minus)]))
    late = sum(t[2] for t in turns)
    for j in range(m):
        shift = math.fsum(a[2] - b[2] for a, b in zip(results[1 + 2 * j], results[0]))
        drift.append(shift / PROBE / late if late else 0.0)
    return dict(scored=scored, drift=drift)


# ---- learner -----------------------------------------------------------------

def episode(row, weights=WEIGHTS):
    """(checks, start) before each sampled turn and the return still to come.

    Time already spent is excluded: a turn cannot have caused it. A failure is
    charged up to the full budget whenever it stopped.
    """
    won, budget = row['delivered'] and row['durable'], row['budget_s']
    end = row['elapsed_s'] if won else budget
    checks, states, gains = row['checks0'], [], []
    for turn in row['turns']:
        states.append((checks, turn['start_s']))
        after = checks if turn['checks'] is None else turn['checks']
        gains.append(after - checks)
        checks = after
    value, rest = weights['delivery'] * won, []
    for (_, start), gain in zip(reversed(states), reversed(gains)):
        value += weights['checks'] * gain
        rest.append(value - weights['speed'] * max(0, end - start) / budget)
    return states[row['forced']:], rest[::-1][row['forced']:]


def advantages(group, weights=WEIGHTS):
    """Each turn against the siblings from the same verified progress.

    The baseline is what the siblings still needed when they first held as many
    checks (or their best, if they never did), less the time this rollout had
    already spent at that level. It uses only siblings and this rollout's past,
    so it does not bias the gradient; it does not make turns independent.
    """
    runs = [episode(row, weights) for row in group]

    def entry(states, checks):
        level = min(checks, max(c for c, _ in states))
        return next(i for i, (c, _) in enumerate(states) if c >= level)

    out = []
    for i, (states, rest) in enumerate(runs):
        others = [run for k, run in enumerate(runs) if k != i]
        row = []
        for (checks, start), value in zip(states, rest):
            spent = weights['speed'] * (start - states[entry(states, checks)][1]) / group[i]['budget_s']
            row.append(value - spent - math.fsum(r[entry(s, checks)] for s, r in others) / len(others))
        out.append(row)
    return out


def equal_projects(per_root):
    """Average roots within a project, then projects."""
    groups = defaultdict(list)
    for (project, _), value in per_root.items():
        groups[project].append(value)
    return mean(mean(v) for v in groups.values())


def gradients(rows, weights=WEIGHTS):
    """One policy gradient per root, the independent unit."""
    m = len(rows[0]['scored'][0]['score'])
    return {key: mean([math.fsum(a * t['score'][j] for a, t in zip(adv, row['scored'])) for j in range(m)]
                      for row, adv in zip(group, advantages(group, weights)))
            for key, group in by_root(rows).items()}


def square(flat):
    m = math.isqrt(len(flat))
    return [flat[i * m:(i + 1) * m] for i in range(m)]


def outer(turns, scale):
    m = len(turns[0]['score'])
    return [math.fsum(c * t['score'][i] * t['score'][j] for c, t in zip(scale, turns))
            for i in range(m) for j in range(m)]


def fisher(rows):
    """Turn scores are martingale increments, so cross terms vanish in expectation."""
    return square(equal_projects({key: mean(outer(r['scored'], itertools.repeat(1)) for r in group)
                                  for key, group in by_root(rows).items()}))


def signal(rows, gradient):
    """g' V^-1 g / m, with V the variance of g if outcomes ignored the draws.
    About 1 is what noise gives; the fit is not evidence until it is well above."""
    groups, parts = by_root(rows), []
    roots = Counter(project for project, _ in groups)
    for (project, _), group in groups.items():
        c = 1 / (len(group) * roots[project] * len(roots)) ** 2
        for row, adv in zip(group, advantages(group)):
            parts.append(outer(row['scored'], [c * a * a for a in adv]))
    v = square([math.fsum(col) for col in zip(*parts)])
    tiny = 1e-9 * sum(v[i][i] for i in range(len(v)))
    if not tiny:
        return 0.0
    v = [[x + tiny * (i == j) for j, x in enumerate(r)] for i, r in enumerate(v)]
    return dot(gradient, solve(v, gradient)) / len(gradient)


def damped(f):
    m = len(f)
    shrink = RIDGE * math.fsum(f[i][i] for i in range(m)) / m
    return [[f[i][j] + shrink * (i == j) for j in range(m)] for i in range(m)]


def step(gradient, f):
    """Shrunk natural gradient, scaled to the KL budget or the linear range."""
    if not any(gradient) or not any(map(any, f)):
        return [0.0] * len(gradient)
    w = solve(damped(f), gradient)
    kl, norm = 0.5 * dot(w, matvec(f, w)), math.sqrt(dot(w, w))
    scale = min(math.sqrt(KL / kl) if kl > 0 else math.inf, CAP / norm)
    return [scale * x for x in w]


def heldout(rows):
    """Fit without each project, score on it, and flip whole roots for the null."""
    projects = sorted({r['project'] for r in rows})
    if len(projects) < 2:
        return None
    grads = gradients(rows)
    folds = {p: fisher([r for r in rows if r['project'] != p]) for p in projects}
    roots = sorted(grads)

    def value(sign):
        flipped = {k: [sign[k] * x for x in g] for k, g in grads.items()}
        return {p: dot(step(equal_projects({k: g for k, g in flipped.items() if k[0] != p}), folds[p]),
                       equal_projects({k: g for k, g in flipped.items() if k[0] == p})) for p in projects}

    observed = value(dict.fromkeys(roots, 1))
    stat = math.fsum(observed.values()) / len(projects)
    # A global flip changes nothing, so the first root's sign is fixed.
    free = len(roots) - 1
    exact = free <= 12
    if exact:
        signs = itertools.product((1, -1), repeat=free)
    else:
        rng = random.Random(0)
        signs = [[1 - 2 * rng.getrandbits(1) for _ in range(free)] for _ in range(4095)]
    null = [math.fsum(value(dict(zip(roots, (1, *s)))).values()) / len(projects) for s in signs]
    hits = sum(x >= stat - 1e-12 for x in null)
    return dict(value=stat, per_project=observed, p=hits / len(null) if exact else (hits + 1) / (len(null) + 1),
                smallest_p=1 / len(null) if exact else 1 / (len(null) + 1))


def fit(rows, seed=0):
    check_groups(rows)
    need(len({r['stamp'] for r in rows}) == 1, 'do not pool client or engine epochs')
    need(len({canonical(r['identity']) for r in rows}) == 1, 'mixed basis, gate or engine')
    turns = [t for r in rows for t in r['scored']]
    m = len(turns[0]['score'])
    need(m >= 2, 'the sham arm needs at least two features')
    squares = [math.fsum(t['score'][j] ** 2 for t in turns) for j in range(m)]
    need(any(squares), 'the probes never changed log P')
    z_score = [math.fsum(t['score'][j] for t in turns) / math.sqrt(s) if s else 0.0 for j, s in enumerate(squares)]
    need(all(abs(z) <= 5 for z in z_score), f'IDs were not sampled from the replayed policy: score z {z_score}')
    ratio = [-math.fsum(t['second'][j] for t in turns) / s if s else 0.0 for j, s in enumerate(squares)]
    consistent = all(0.2 <= x <= 5 for x in ratio)

    grads, f = gradients(rows), fisher(rows)
    g = equal_projects(grads)
    w = step(g, f)
    need(any(w), 'no outcome contrast inside any root: collect more rollouts')
    # Null arm: same size as the learned step and orthogonal to it, both in the
    # damped metric because few rollouts can leave the raw Fisher singular.
    metric, rng = damped(f), random.Random(seed)
    mw = matvec(metric, w)
    z = [rng.gauss(0, 1) for _ in w]
    c = dot(z, mw) / dot(w, mw)
    z = [a - c * b for a, b in zip(z, w)]
    size = math.sqrt(dot(w, mw) / dot(z, matvec(metric, z)))
    z = [size * a for a in z]
    shrink = min(1, CAP / math.sqrt(dot(z, z)))
    w, z = ([shrink * a for a in x] for x in (w, z))

    cv = heldout(rows)
    outcomes = {k: [(r['delivered'] and r['durable'], episode(r)[1][0]) for r in v] for k, v in by_root(rows).items()}
    report = dict(
        projects=len({k[0] for k in grads}), roots=len(grads), rollouts=len(rows), turns=len(turns),
        roots_with_contrast=sum(len(set(v)) > 1 for v in outcomes.values()),
        roots_with_delivery_contrast=sum(len({x[0] for x in v}) > 1 for v in outcomes.values()),
        turns_with_tool_failure=sum(bool(t.get('tool_failed')) for r in rows for t in r['turns']),
        weights=WEIGHTS, gradient=g, fisher=f, learned=w, sham=z, signal=signal(rows, g),
        kl_per_trajectory=dict(learned=0.5 * dot(w, matvec(f, w)), sham=0.5 * dot(z, matvec(f, z))),
        # In-sample and first order, therefore optimistic. The parts add up.
        predicted={name: dot(w, equal_projects(gradients(rows, {k: x * (k == name) for k, x in WEIGHTS.items()})))
                   for name in WEIGHTS},
        heldout=cv, supported=bool(consistent and cv and cv['value'] > 0 and cv['p'] <= 0.05),
        # Correct on-policy replay: |z| of a few, ratios near 1, drift below 1.
        replay_consistent=consistent, score_z=z_score, information_ratio=ratio,
        worst_drift=[max((r.get('drift', [0.0] * m)[j] for r in rows), key=abs) for j in range(m)])
    return w, z, report


def fit_command(args):
    rows = read_lines(args.scores)
    need(rows, 'no scores')
    for row in rows:
        name = check_outcome(row, 'train')
        need(len(row['scored']) == len(row['turns']) - row['forced'], f'{name}: scores do not match turns')
    basis = load_basis(args.basis, args.steer)
    base = Path(args.base).read_bytes() if args.base else ZERO
    need(rows[0]['identity']['basis'] == sha(Path(args.basis).read_bytes()) and
         rows[0]['identity']['base'] == sha(base), 'scores use another basis or parent gate')
    w, z, report = fit(rows, args.seed)
    out = Path(args.out)
    out.mkdir(mode=0o700, exist_ok=True)
    report.update(scores_sha256=sha(Path(args.scores).read_bytes()), identity=rows[0]['identity'])
    for name, x in (('learned', w), ('sham', z)):
        gate = move(base, basis, x)
        save(out / f'{name}.gate', gate)
        report[f'{name}_sha256'] = sha(gate)
    save(out / 'report.json', json.dumps(report, indent=1).encode())
    tell('done', command='fit', **report)


# ---- live comparison ---------------------------------------------------------

def compare(rows, a, b, trained=()):
    need(not {r['project'] for r in rows} & set(trained), 'held-out project was used for training')
    need({r['policy'] for r in rows} <= {a, b}, 'unexpected policy')
    diffs, arms = defaultdict(list), {a: [], b: []}
    for (project, root), group in by_root(rows).items():
        split = {arm: [r for r in group if r['policy'] == arm] for arm in (a, b)}
        need(all(split.values()), f'{root}: missing arm')
        for arm, part in split.items():
            arms[arm] += part
        diffs[project].append([math.fsum(f(r) for r in split[a]) / len(split[a]) -
                               math.fsum(f(r) for r in split[b]) / len(split[b])
                               for f in (lambda r: float(r['delivered'] and r['durable']),
                                         lambda r: episode(r)[1][0])])
    per_project = [mean(v) for v in diffs.values()]
    out = dict(projects=len(per_project))
    for name, arm in (('a', a), ('b', b)):
        won = [r['delivered'] and r['durable'] for r in arms[arm]]
        charged = math.fsum(r['elapsed_s'] if ok else r['budget_s'] for r, ok in zip(arms[arm], won))
        out[name] = dict(policy=arm, delivered=sum(won), rollouts=len(won), delivered_per_hour=sum(won) * 3600 / charged)
    need(len(per_project) <= 16, 'too many projects for the exact test')
    for i, name in enumerate(('delivery', 'return')):
        d = [x[i] for x in per_project]
        null = [math.fsum(s * x for s, x in zip(signs, d)) for signs in itertools.product((1, -1), repeat=len(d))]
        out[name] = dict(difference=math.fsum(d) / len(d), p=sum(x >= math.fsum(d) - 1e-12 for x in null) / len(null))
    return out


def compare_command(args):
    trained = {r['project'] for r in read_lines(args.scores)}
    tell('done', command='compare', **compare(load_rollouts(args.rollouts, 'heldout'), args.a, args.b, trained))


def zero_command(args):
    save(args.out, ZERO)
    tell('done', command='zero', sha256=sha(ZERO))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def command(name, *required):
        p = sub.add_parser(name)
        for key in required:
            p.add_argument('--' + key, required=True)
        return p

    sub.add_parser('zero').add_argument('out')
    native = ('engine', 'model', 'steer', 'rollouts')
    p = command('basis', *native, 'out')
    p.add_argument('--shared', action='store_true', help='reuse each prefix across passive axes (GV)')
    p.add_argument('--features', type=int, default=2, choices=range(2, 17))
    p.add_argument('--blocks', type=int, default=16, choices=range(4, 257))
    p.add_argument('--seed', type=int, default=1)
    command('reference', *native, 'out')
    command('price', *native, 'basis', 'out')
    command('parity', *native, 'basis', 'reference')
    command('replay', *native, 'basis', 'out').add_argument('--base', help='gate that sampled the rollouts (default T2)')
    p = command('fit', 'scores', 'basis', 'steer', 'out')
    p.add_argument('--base')
    p.add_argument('--seed', type=int, default=0, help='sham direction only')
    command('compare', 'rollouts', 'scores', 'a', 'b')
    args = parser.parse_args()
    globals()[args.command + '_command'](args)


if __name__ == '__main__':
    main()
