"""Credit for one random T2 write strength per steered thought.

The gate learner needs 2D+1 replays for D parameters. Here the policy itself is
random: each thought that reaches age 65 gets gain .5*(1+strength*sign) with
P(+1)=1/2 (src/nemo/credit_option.hpp). For P(+1)=sigmoid(theta.f) at theta=0
the score of an action is sign/2*f, so one replay that reads f gives the policy
gradient for all 3073 parameters. No engine derivative or token score is used.

  C="python3 -B tools/nemo_oracle/credit_option.py"
  $C policy  policies/ --strength 0.5         one new file SHA.option per rollout
  $C audit   --rollouts train.jsonl --model H5.gguf            CPU, before a replay
  $C capture --rollouts train.jsonl --model H5.gguf --policies policies/ \\
             --engine ./native/strata-nemo --steer axis.bin --out options.jsonl
  $C fit     --options options.jsonl --out candidate.json
  $C export  --candidate candidate.json --base policies/SHA.option --out arms/

Rollouts use credit.py's schema and reward. "policy" is the SHA-256 of the file
that the engine loaded. live_dj is the [D,J] pair at the end of the last turn.
Salts are used once: one rollout, one engine process,
one Solo session. A side request with a steered thought at the same position
would share its random sign.

capture --live starts no engine. Each rollout then carries "captured": the list
from Engine.take_options() of the engine that sampled it with credit_capture.
--engine names that same binary; nothing here can check it. The output has the
format of a replay and its state is live_dj itself, so live inputs are certified
once by running both on the same rollouts: the two output files must be equal,
byte for byte, in distinct fresh files. A replay ignores "captured".

export writes three files the engine runs, all with the salt and strength of
--base, so that all thoughts at one position share one random number:
  learned   P(+1) = sigmoid(clamp(offset + v.x, -limit, limit)) at age 65
  constant  P(+1) = the learned policy's mean on the training actions
  zero      P(+1) = 1/2: the signs, and in the engine D and J, of --base itself
learned - constant is what choosing by state adds. The arms agree on a thought
unless its random number falls between their two probabilities ("switched" in
the report), so a small policy changes few thoughts. One base per paired
comparison; capture verifies each arm in its own output file, and fit accepts
rollouts with P=1/2 only.

An action is keyed by the absolute position of its [THINK]. It is refused if
  - its first steered row is prompt text the rollout did not sample there:
    history was rewritten or moved, so an old thought got a new random sign;
  - its position was used before: a retry or edit reused the same random sign.
Refusal stops the command. Dropping only the bad rollouts would select on
something the signs can cause; drop the whole root and report it instead.

Files are 0600. The features and the candidate stay in them; stdout has counts
and statistics only. The candidate is a stochastic policy per thought. Its
deterministic mean per token is a different, untested controller.

In the fit report, "executed" describes the policy in the candidate: the joint
policy of policies_from() on all rows. Its numbers are in-sample. v is a sum of
at most one direction per training action, in 3072 dimensions, so they say
nothing about quality. "conditioning" estimates first-order alignment using the same construction on
projects held out of the fit, with a constant shift separated from
choosing by state. It decides nothing. The other fields describe the plain
gradient, whose step (kl_per_trajectory, rms_logit, largest_logit) no engine
runs; cross_project includes the intercept and scales x with all projects.
"""

import argparse
import json
import math
import os
import random
import struct
from array import array
from collections import Counter, namedtuple
from operator import mul
from pathlib import Path

import credit
from credit import label, need

MAGIC, WIDTH, FIRST = b'D13OPT01', credit.WIDTH, credit.STEERED + 1
LEARNED = b'D13OPT02'
MASK = (1 << 64) - 1
# z(x) = clamp(offset + v.x, -limit, limit); v=() stands for all zeros.
Logit = namedtuple('Logit', 'offset limit v')
UNIFORM = Logit(0.0, 0.0, ())


def inner(a, b):
    return sum(map(mul, a, b))


# ---- policy ------------------------------------------------------------------

def pack(strength, salt):
    need(0 <= strength <= 1 and math.copysign(1, strength) > 0 and len(salt) == 16, 'invalid option policy')
    return MAGIC + struct.pack('<fI', strength, 0) + salt


def unpack(data):
    """(strength, salt) of a canonical policy file."""
    need(len(data) == 32 and data[:8] == MAGIC, 'not an option policy')
    strength, _ = struct.unpack('<fI', data[8:16])
    need(pack(strength, data[16:]) == data, 'option policy is not canonical')
    return strength, data[16:]


def pack_learned(strength, salt, logit):
    offset, limit, v = logit
    v = array('f', v or [0.0] * WIDTH)
    need(len(v) == WIDTH and all(map(math.isfinite, (offset, *v))) and 0 <= limit <= 32 and
         math.copysign(1, limit) > 0, 'invalid learned policy')
    return LEARNED + pack(strength, salt)[8:] + struct.pack(f'<2d{WIDTH}f', offset, limit, *v)


def read_policy(data):
    """(strength, salt, Logit) of either policy file."""
    if data[:8] != LEARNED:
        return *unpack(data), UNIFORM
    need(len(data) == 48 + 4 * WIDTH, 'wrong learned policy size')
    strength, salt = unpack(MAGIC + data[8:32])
    offset, limit, *v = struct.unpack(f'<2d{WIDTH}f', data[32:])
    logit = Logit(offset, limit, array('f', v))
    need(pack_learned(strength, salt, logit) == data, 'learned policy is not canonical')
    return strength, salt, logit


def score(logit, x):
    """z(x), bit for bit as credit_option.hpp: a plain loop, as sum() compensates."""
    z = logit.offset
    for a, b in zip(logit.v, x):
        z += a * b
    need(math.isfinite(z), 'nonfinite logit')
    return max(-logit.limit, min(logit.limit, z))


def chance(z):
    return 1 / (1 + math.exp(-z))


def prf(salt, message):
    """SipHash-2-4 of one 64-bit little-endian message."""
    k0, k1 = struct.unpack('<QQ', salt)
    a, b = k0 ^ 0x736f6d6570736575, k1 ^ 0x646f72616e646f6d
    c, d = k0 ^ 0x6c7967656e657261, k1 ^ 0x7465646279746573

    def turn(x, n):
        return (x << n | x >> 64 - n) & MASK

    for word, rounds in ((message, 2), (8 << 56, 2), (None, 4)):
        if word is None:
            c ^= 0xff
        else:
            d ^= word
        for _ in range(rounds):
            a = (a + b) & MASK; b = turn(b, 13) ^ a; a = turn(a, 32)
            c = (c + d) & MASK; d = turn(d, 16) ^ c
            a = (a + d) & MASK; d = turn(d, 21) ^ a
            c = (c + b) & MASK; b = turn(b, 17) ^ c; c = turn(c, 32)
        a ^= word or 0
    return a ^ b ^ c ^ d


def sign(salt, opening, z=0.0):
    """+1 with probability chance(z). At z=0 this is the highest bit of the PRF."""
    return 1 if (prf(salt, opening) >> 11) * 2.0 ** -53 >= 1 / (1 + math.exp(z)) else -1


# ---- actions -----------------------------------------------------------------

def shared(a, b):
    """Length of the common prefix."""
    low, high = 0, min(len(a), len(b))
    if a[:high] == b[:high]:
        return high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if a[low:middle] == b[low:middle] else (low, middle)
    return low


def thoughts(tokens, begin, ids):
    """Openings of the thoughts whose first steered row (age 65) is at or after begin."""
    start, *ends = ids
    ends, opening, out = {*ends, credit.EOS}, None, []
    for i in range(begin - 1, -1, -1):
        if tokens[i] == start:
            opening = i
        if tokens[i] == start or tokens[i] in ends:
            break
    for i in range(begin, len(tokens)):
        opening = i if tokens[i] == start else None if tokens[i] in ends else opening
        if opening is not None and i - opening == FIRST - 1:
            out.append(opening)
    return out


def actions(row, ids):
    """(prompt, output, openings) per sampled turn, or refuse the rollout."""
    before, used = [], set()
    for prompt, output in credit.sampled(row):
        tokens = prompt + output
        # Rows already computed under the same IDs keep their action. A retry
        # of the same prompt samples again, so all of its output is new.
        found = thoughts(tokens, min(shared(before, tokens), len(prompt)), ids)
        for opening in found:
            need(opening + FIRST > len(prompt), f'{label(row)}: a steered thought was injected, moved or rewritten')
            need(opening not in used, f'{label(row)}: an action key was used twice')
            used.add(opening)
        yield prompt, output, found
        before = tokens


def check_policies(rows):
    need(len({r['policy'] for r in rows}) == len(rows), 'every rollout needs its own salt')


# ---- learner -----------------------------------------------------------------

def pushes(rows, weights=credit.WEIGHTS):
    """[(row, option, weight, push)]: the gradient at theta=0 is sum push*f(x).

    weight averages rollouts, then roots, then projects, as in credit.py. The
    advantage is that of the turn which sampled the thought. An action whose
    first steered row is the rollout's last ID cannot affect anything.
    """
    groups = credit.by_root(rows)
    roots = Counter(project for project, _ in groups)
    out = []
    for (project, _), group in groups.items():
        weight = 1 / (len(group) * roots[project] * len(roots))
        for row, advantage in zip(group, credit.advantages(group, weights)):
            for o in row['options']:
                if o['after'] or o['turn'] + 1 < len(advantage):
                    out.append((row, o, weight, weight * advantage[o['turn']] * o['sign'] / 2))
    return out


def features(raw):
    """[1, standardized x / sqrt(width)]: the intercept and all of x weigh the same."""
    mean, sd = [], []
    for column in zip(*raw):
        m = math.fsum(column) / len(column)
        mean.append(m)
        sd.append(math.sqrt(math.fsum((x - m) ** 2 for x in column) / len(column)))
    scale = [1 / (s * math.sqrt(len(sd))) if s else 0.0 for s in sd]
    return [array('d', [1.0] + [(x - m) * s for x, m, s in zip(row, mean, scale)]) for row in raw], mean, scale


def fit(rows, draws=999, seed=0):
    """(theta offset, theta on raw x, report)."""
    credit.check_groups(rows)
    check_policies(rows)
    need(len({(r['stamp'], credit.canonical(r['identity']), r['strength']) for r in rows}) == 1,
         'mixed epoch, engine, axis or strength')
    need(rows[0]['strength'] > 0, 'strength 0 has no actions')
    items = pushes(rows)
    push, weight = [x[3] for x in items], [x[2] for x in items]
    need(any(push), 'no outcome contrast on any sampled thought: collect more rollouts')
    signs = sum(o['sign'] for _, o, *_ in items) / math.sqrt(len(items))
    need(abs(signs) <= 5, f'signs are not balanced: z {signs}')
    f, mean, scale = features([o['x'] for _, o, *_ in items])
    gram = [[0.0] * len(f) for _ in f]
    for i, a in enumerate(f):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = inner(a, f[j])

    # Plain gradient direction: far more parameters than actions, so a fitted
    # Fisher inverse would only follow noise. KL is that of a Bernoulli at 1/2.
    z = [inner(k, push) for k in gram]
    norm, chance = inner(push, z), math.fsum(a * a * gram[i][i] for i, a in enumerate(push))
    need(norm > 1e-12 * chance, 'the credits cancel exactly: collect more rollouts')
    kl = math.fsum(w * x * x for w, x in zip(weight, z)) / 8
    rms = math.sqrt(math.fsum(w * x * x for w, x in zip(weight, z)) / math.fsum(weight))
    step = min(math.sqrt(credit.KL / kl), credit.CAP / rms)
    theta = [step * inner(push, column) for column in zip(*f)]
    v = [t * s for t, s in zip(theta[1:], scale)]
    offset = theta[0] - inner(v, mean)

    projects = [r['project'] for r, *_ in items]
    names = sorted({r['project'] for r in rows})
    cross = None
    if len(names) > 1:
        # Sum over projects of g_other.g_held. If the signs affect nothing, any
        # redraw of them was equally likely with the same x and advantages.
        apart = [[k if p != q else 0.0 for k, q in zip(row, projects)] for row, p in zip(gram, projects)]
        held = [a * inner(k, push) for a, k in zip(push, apart)]
        rng, hits = random.Random(seed), 0
        for _ in range(draws):
            other = [a if rng.getrandbits(1) else -a for a in push]
            hits += inner(other, [inner(k, other) for k in apart]) >= math.fsum(held) - 1e-15
        cross = dict(value=math.fsum(held), p=(hits + 1) / (draws + 1),
                     per_project={n: math.fsum(h for h, p in zip(held, projects) if p == n) for n in names})
    per = Counter(label(r) for r, *_ in items)
    report = dict(
        projects=len(names), roots=len(credit.by_root(rows)), rollouts=len(rows), actions=len(items),
        dropped_terminal=sum(len(r['options']) for r in rows) - len(items),
        actions_per_rollout=[min(per[label(r)] for r in rows), max(per[label(r)] for r in rows)],
        propensity=0.5, strength=rows[0]['strength'], sign_z=signs, weights=credit.WEIGHTS,
        # The only well-posed estimate with few rollouts: more or less write on
        # average. The null SD treats advantages as fixed and signs as random.
        average=dict(gradient=math.fsum(push), null_sd=math.sqrt(math.fsum(a * a for a in push))),
        # Squared norm over its null expectation. About 1 is noise.
        signal=norm / chance,
        cross_project=cross, kl_per_trajectory=step * step * kl, rms_logit=step * rms,
        largest_logit=step * max(map(abs, z)), in_sample_gain=step * norm,
        supported=bool(cross and cross['value'] > 0 and cross['p'] <= 0.05 and
                       all(x > 0 for x in cross['per_project'].values())))
    return offset, v, report


def policies_from(rows):
    """{name: (Logit, stats)}: a constant, a state-only and a joint policy, each
    alone at the full KL and logit budget. Everything comes from rows. The
    Logit is what an engine executes, with v already rounded to FP32.

    x is centred with the weights of the gradient, so an effect that is the same
    in every state cancels from the state part. Its variances shrink toward
    their mean by one pseudo-rollout: a feature that barely moved in a few
    rollouts cannot get a huge scale. Logits stay within the range seen here.
    """
    items = pushes(rows)
    if not items:
        return {}
    weight, push = [x[2] for x in items], [x[3] for x in items]
    columns, mass = list(zip(*(o['x'] for _, o, *_ in items))), math.fsum(weight)
    mean = [inner(weight, c) / mass for c in columns]
    var = [math.fsum(w * (x - m) ** 2 for w, x in zip(weight, c)) / mass for c, m in zip(columns, mean)]
    pooled, n = math.fsum(var) / len(var), len({label(r) for r, *_ in items})
    varies = pooled > 1e-12 * inner(mean, mean) / len(mean)     # more than rounding
    scale = [math.sqrt((n + 1) / (n * s + pooled) / len(var)) if varies else 0.0 for s in var]

    def standard(x):
        return array('d', [(a - m) * s for a, m, s in zip(x, mean, scale)])

    f = [standard(o['x']) for _, o, *_ in items]
    shift, state = math.fsum(push), [inner(push, c) for c in zip(*f)]
    if shift * shift <= 1e-12 * inner(push, push):              # exact cancellation
        shift = 0.0
    if inner(state, state) <= 1e-12 * math.fsum(p * p * inner(x, x) for p, x in zip(push, f)):
        state = [0.0] * len(state)
    z, out = [inner(state, x) for x in f], {}
    for name, a, b in (('constant', shift, 0.0), ('state', 0.0, 1.0), ('joint', shift, 1.0)):
        raw = [a + b * t for t in z]
        power = math.fsum(w * t * t for w, t in zip(weight, raw))
        step = min(math.sqrt(8 * credit.KL / power), credit.CAP * math.sqrt(mass / power)) if power else 0.0
        top = step * max(map(abs, raw))
        v = array('f', [step * b * t * s for t, s in zip(state, scale)])
        out[name] = (Logit(step * a - inner(v, mean), top, v),
                     dict(kl=step * step * power / 8, rms=step * math.sqrt(power / mass), largest=top))
    return out


def matched(rows, logit):
    """The constant logit with the same mean P(+1) on these actions, and how
    often each arm differs from the zero policy under the same random numbers."""
    items = pushes(rows)
    weight, p = [x[2] for x in items], [chance(score(logit, o['x'])) for _, o, *_ in items]
    mass = math.fsum(weight)
    mean = math.fsum(map(mul, weight, p)) / mass
    return math.log(mean / (1 - mean)), dict(
        propensity=[min(p), mean, max(p)], switched=math.fsum(w * abs(q - 0.5) for w, q in zip(weight, p)) / mass,
        constant_switched=abs(mean - 0.5))


def conditioning(rows):
    """Does choosing by state predict more than a constant shift elsewhere?

    For each project, policies_from() sees the other projects only. gain is then
    the first-order change of this project's mean return, sum push*logit, and
    equals outcome (delivery and checks) + speed. within is the gain left after
    removing the policy's mean logit on this project, that is, what choosing
    between its states adds. null_sd is the spread of gain if this project's
    signs did nothing. held shows the KL and logits the policy reaches here,
    which training did not calibrate.

    Report only: nothing is refused or selected. Actions share outcomes, so the
    unit is the project, and the folds share training projects.
    """
    names = sorted({r['project'] for r in rows})
    if len(names) < 2:
        return None
    folds = {}
    for name in names:
        inside = [r for r in rows if r['project'] == name]
        policies = policies_from([r for r in rows if r['project'] != name])
        items = pushes(inside, credit.WEIGHTS | dict(speed=0.0))
        outcome = [x[3] for x in items]
        speed = [x[3] for x in pushes(inside, credit.WEIGHTS | dict(delivery=0.0, checks=0.0))]
        push, weight = [a + b for a, b in zip(outcome, speed)], [x[2] for x in items]
        fold = folds[name] = dict(actions=len(items), rollouts=len(inside))
        if not items:
            continue
        mass = math.fsum(weight)
        for kind, (logit, train) in policies.items():
            z = [score(logit, o['x']) for _, o, *_ in items]
            gains, power = list(map(mul, push, z)), math.fsum(w * t * t for w, t in zip(weight, z))
            fold[kind] = dict(
                gain=math.fsum(gains), outcome=inner(outcome, z), speed=inner(speed, z),
                within=math.fsum(gains) - inner(weight, z) / mass * math.fsum(push),
                null_sd=math.sqrt(inner(gains, gains)), train=train,
                held=dict(kl=power / 8, rms=math.sqrt(power / mass), largest=max(map(abs, z))))
    scored = [f for f in folds.values() if 'joint' in f]
    return dict(projects=folds, mean={
        kind: {k: math.fsum(f[kind][k] for f in scored) / len(scored) for k in ('gain', 'outcome', 'speed', 'within')}
        for kind in ('constant', 'state', 'joint')} if scored else None)


# ---- commands ----------------------------------------------------------------

def policy_command(args):
    data = pack(args.strength, os.urandom(16))
    out = Path(args.out)
    out.mkdir(mode=0o700, exist_ok=True)
    path = out / f'{credit.sha(data)}.option'
    credit.save(path, data)
    credit.tell('done', command='policy', path=str(path), sha256=credit.sha(data), strength=args.strength)


def audit_command(args):
    rows, ids = credit.load_rollouts(args.rollouts, 'train'), credit.controls(args.model)
    check_policies(rows)
    bad = 0
    for row in rows:
        try:
            found = [len(x) for *_, x in actions(row, ids)]
            credit.tell('audit', rollout=label(row), usable=True, turns=len(found), actions=sum(found))
        except SystemExit as error:
            bad += 1
            credit.tell('audit', rollout=label(row), usable=False, reason=str(error))
    credit.tell('done', command='audit', rollouts=len(rows), refused=bad)


def option_row(turn, tokens, opening, action, x, salt, logit):
    """One option of the output file, checked against the policy."""
    need(len(x) == 8 * WIDTH, 'short option input')
    z = score(logit, struct.unpack(f'>{WIDTH}f', bytes.fromhex(x)))
    need(action == sign(salt, opening, z), 'native and policy disagree on a sign')
    return dict(turn=turn, opening=opening, sign=action, x=x, after=len(tokens) - opening - FIRST) | (
        {} if logit is UNIFORM else dict(propensity=chance(z)))


def live_options(row, ids, salt):
    """(options, unused): the inputs kept while this rollout was sampled.

    An input belongs to an action only if its hash is that of the rollout's own
    IDs through the decision row. A side request or abandoned reply is not
    admissible in Solo: it may have used one of the rollout's random signs.
    """
    found, options, used = {}, [], set()
    for o in row['captured']:
        need(o['history'] not in found, f'{label(row)}: two live inputs for one history')
        found[o['history']] = o
    for turn, (prompt, output, expected) in enumerate(actions(row, ids)):
        tokens = array('i', prompt + output)
        for opening in expected:
            history = credit.sha(tokens[:opening + FIRST].tobytes())
            need(history in found, f'{label(row)}: a sampled thought has no live input')
            o = found[history]
            need(o['opening'] == opening, f'{label(row)}: live input at another position')
            used.add(history)
            options.append(option_row(turn, tokens, opening, o['sign'], o['x'], salt, UNIFORM))
    need(len(used) == len(found), f'{label(row)}: unused live decision in Solo')
    return options, 0


def capture_command(args):
    rows, ids = credit.load_rollouts(args.rollouts, 'train'), credit.controls(args.model)
    check_policies(rows)
    identity = dict(engine=credit.sha(Path(args.engine).read_bytes()), steer=credit.sha(Path(args.steer).read_bytes()))
    policies = {}
    for row in rows:
        row.update(credit.tags(row))
        need(len(row['policy']) == 64 and not set(row['policy']) - set('0123456789abcdef'), 'policy is not a SHA-256')
        data = (Path(args.policies) / f"{row['policy']}.option").read_bytes()
        need(credit.sha(data) == row['policy'], f'{label(row)}: policy file changed')
        policies[label(row)] = data, *read_policy(data)
        for _ in actions(row, ids):  # refuse all bad data before loading a model
            pass
        need(not args.live or 'captured' in row, f'{label(row)}: not sampled with live capture')
        need(not args.live or policies[label(row)][-1] is UNIFORM, 'live capture is for uniform policies')
    need(len({salt for _, _, salt, _ in policies.values()}) == len(rows),
         'two rollouts share a salt: capture paired arms into separate files')
    credit.check_groups(rows)
    # Never certify a live capture by resuming its own output as a replay.
    if args.live or any('captured' in r for r in rows):
        need(not os.path.exists(args.out), 'live comparison requires fresh output files')
    done = {label(r): r for r in credit.read_lines(args.out)} if os.path.exists(args.out) else {}
    need(done.keys() <= set(map(label, rows)), 'existing file contains unrelated rollouts')
    need(all(r['identity'] == identity for r in done.values()), 'existing options use another engine or axis')

    def store(row, **found):
        need(found['state'] == row['live_dj'], f'{label(row)}: replay differs from live D/J')
        kept = {k: v for k, v in row.items() if k not in ('turns', 'captured')}
        kept['turns'] = [{k: t.get(k) for k in ('start_s', 'checks', 'tool_failed')} for t in row['turns']]
        done[label(row)] = dict(kept, identity=identity, **found)
        credit.save(args.out, b''.join(credit.canonical(r) + b'\n' for r in done.values()))

    pending = []
    for row in rows:
        old = done.get(label(row))
        if old:
            need(old['tokens'] == row['tokens'], f'{label(row)}: IDs changed since the capture')
            store(row, **{k: old[k] for k in ('options', 'strength', 'state')})  # grades may be newer
        else:
            pending.append(row)
    if args.live:
        for row in pending:
            _, strength, salt, _ = policies[label(row)]
            options, unused = live_options(row, ids, salt)
            store(row, options=options, strength=strength, state=row['live_dj'])
            credit.tell('live', rollout=label(row), actions=len(options), unused=unused)
    elif pending:
        with credit.Native(args) as native:
            for row in pending:
                data, strength, salt, logit = policies[label(row)]
                native.install(data)
                options, turns = [], len(row['turns']) - row['forced']
                for turn, (prompt, output, expected) in enumerate(actions(row, ids)):
                    native.prompt(prompt)
                    reply = native.call('GO ' + ' '.join(map(str, output)), ('O',))
                    n, late, count = map(int, reply[1:4])
                    need(n == len(output) and late == len(credit.steered(prompt, output, ids)), 'short or misplaced replay')
                    need(count == len(expected) and len(reply) == 4 + 3 * count, 'native and IDs disagree on the thoughts')
                    for opening, at, action, x in zip(expected, reply[4::3], reply[5::3], reply[6::3]):
                        need(int(at) == opening, 'native and IDs disagree on a thought')
                        options.append(option_row(turn, prompt + output, opening, int(action), x, salt, logit))
                    credit.tell('progress', command='capture', rollout=label(row), turn=turn + 1, turns=turns,
                                actions=len(options))
                state = native.state()
                store(row, options=options, strength=strength, state=state)
                # Compare with D and J of the live session after its last ID.
                credit.tell('state', rollout=label(row), D=state[0], J=state[1])
    credit.tell('done', command='capture', rollouts=len(done), captured_now=len(pending),
                actions=sum(len(r['options']) for r in done.values()), live=args.live)


def fit_command(args):
    rows = credit.read_lines(args.options)
    need(rows, 'no options')
    for row in rows:
        credit.check_outcome(row, 'train')
        need(row['state'] == row['live_dj'], 'uncertified replay')
        for o in row['options']:
            o['x'] = struct.unpack(f'>{WIDTH}f', bytes.fromhex(o['x']))
            need(o['sign'] in (1, -1) and all(map(math.isfinite, o['x'])), 'invalid option')
            need(o.get('propensity', 0.5) == 0.5, f'{label(row)}: actions of a learned policy have another score')
    _, _, report = fit(rows, args.draws)
    logit, stats = policies_from(rows)['joint']
    constant, spread = matched(rows, logit)
    report.update(executed=stats | spread | dict(constant=constant), conditioning=conditioning(rows),
                  options_sha256=credit.sha(Path(args.options).read_bytes()), identity=rows[0]['identity'])
    credit.save(args.out, credit.canonical(dict(
        policy='P(+1)=sigmoid(clamp(offset+v.x,-limit,limit)) once per thought at age 65; lab only',
        strength=rows[0]['strength'], offset=logit.offset, limit=logit.limit, v=list(logit.v), constant=constant,
        report=report)))
    credit.tell('done', command='fit', **report)


def export_command(args):
    candidate = json.loads(credit.read_private(args.candidate))
    need({'strength', 'offset', 'limit', 'v', 'constant'} <= candidate.keys(), 'not an executable candidate: fit again')
    base = Path(args.base).read_bytes()
    strength, salt = unpack(base)
    need(strength == candidate['strength'], 'the policy was learned at another strength')
    constant = candidate['constant']
    out, files = Path(args.out), {}
    out.mkdir(mode=0o700, exist_ok=True)
    for name, logit in (('learned', Logit(candidate['offset'], candidate['limit'], candidate['v'])),
                        ('constant', Logit(constant, abs(constant), ())), ('zero', UNIFORM)):
        data = pack_learned(strength, salt, logit)
        files[name] = credit.sha(data)
        credit.save(out / f'{files[name]}.option', data)
    credit.tell('done', command='export', base=credit.sha(base), strength=strength,
                candidate=credit.sha(Path(args.candidate).read_bytes()), **files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('policy')
    p.add_argument('out')
    p.add_argument('--strength', type=float, required=True)
    for name, keys in (('audit', ('rollouts', 'model')), ('fit', ('options', 'out')),
                       ('export', ('candidate', 'base', 'out')),
                       ('capture', ('rollouts', 'model', 'policies', 'engine', 'steer', 'out'))):
        p = sub.add_parser(name)
        for key in keys:
            p.add_argument('--' + key, required=True)
        if name == 'fit':
            p.add_argument('--draws', type=int, default=999, help='sign redraws for the cross-project null')
        if name == 'capture':
            p.add_argument('--live', action='store_true', help='use each rollout\'s "captured" inputs, without an engine')
    args = parser.parse_args()
    globals()[args.command + '_command'](args)


if __name__ == '__main__':
    main()
