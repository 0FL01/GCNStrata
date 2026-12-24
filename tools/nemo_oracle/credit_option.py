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
  $C fit     --options options.jsonl --out centered.json --state-only
  $C export  --candidate candidate.json --base policies/SHA.option --out arms/

Rollouts use credit.py's schema and reward. "policy" is the SHA-256 of the file
that the engine loaded. live_dj is the [D,J] pair at the end of the last turn.
Salts are used once: one rollout, one engine process,
one Solo session. A side request with a steered thought at the same position
would share its random sign.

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
policy of policies_from() by default. --state-only excludes the global shift
before scaling the state component to the same KL and RMS limits. Its raw
coordinate offset is still needed for centering; the mean probability may
still differ from 1/2. Neither export changes the evidence test. The executed
numbers are in-sample. v is a sum of
at most one direction per training action, in 3072 dimensions, so they say
nothing about quality. "conditioning" estimates first-order alignment using the same construction on
projects held out of the fit, with a constant shift separated from
choosing by state. It decides nothing. The other fields describe the plain
gradient, whose step (kl_per_trajectory, rms_logit, largest_logit) no engine
runs; cross_project includes the intercept and scales x with all projects.

"project_test" flips the signs of whole projects, over all 2^(N-1) distinct
flips of N projects. outcome.within is the primary diagnostic: does
choosing between a project's thoughts agree with the other projects on delivery
and checks. The other five say where an effect sits (a constant, a shift per
project, speed) and are not corrected for being several.
  resolution   2^(1-N), the lowest p any data could give
  ties         other flips with the observed value, all counted in p
  smallest_p   the lowest p any flip of these data gives: a project whose
               credits cancel adds no evidence, only ties
  contrast     projects with nonzero outcome or speed credits, not necessarily
               different terminal results (see delivery_contrast). The
               learner's direction uses both credits, so a project that differs
               only in speed still counts in outcome's flips: read outcome
               against its own contrast, not against N
A small p rejects "the signs changed nothing". It does not say that the policy
improves delivery, by how much, or that a new project behaves like these: folds
share projects and the alignment is first order. Only a live comparison on
projects outside the fit can. "supported" means TRAIN evidence only: require
both the existing action diagnostic and positive outcome.within at p<=0.05.
Choose the final project count in advance. Looking after each batch, changing
that count or stopping on a small p makes these tests exploratory only.
"""

import argparse
import itertools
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
        # A diagnostic of that null only: actions are not independent evidence,
        # and x is scaled with all projects.
        apart = [[k if p != q else 0.0 for k, q in zip(row, projects)] for row, p in zip(gram, projects)]
        held = [a * inner(k, push) for a, k in zip(push, apart)]
        rng, hits = random.Random(seed), 0
        for _ in range(draws):
            other = [a if rng.getrandbits(1) else -a for a in push]
            hits += inner(other, [inner(k, other) for k in apart]) >= math.fsum(held) - 1e-15
        cross = dict(value=math.fsum(held), p=(hits + 1) / (draws + 1),
                     per_project={n: math.fsum(h for h, p in zip(held, projects) if p == n) for n in names})
        cross.update(unit='action', diagnostic=True, passes=cross['value'] > 0 and cross['p'] <= 0.05 and
                     all(x > 0 for x in cross['per_project'].values()))
    blocked = project_test(rows)
    primary = blocked and blocked['outcome']['within']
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
        project_test=blocked,
        supported=bool(primary and primary['value'] > 0 and primary['p'] <= 0.05 and cross['passes']))
    return offset, v, report


def calibrate(items):
    """(mean, scale) of x over pushes(). Reads no sign and no outcome.

    x is centred with the weights of the gradient, so an effect that is the same
    in every state cancels from the state part. Its variances shrink toward
    their mean by one pseudo-rollout: a feature that barely moved in a few
    rollouts cannot get a huge scale.
    """
    weight = [x[2] for x in items]
    columns, mass = list(zip(*(o['x'] for _, o, *_ in items))), math.fsum(weight)
    mean = [inner(weight, c) / mass for c in columns]
    var = [math.fsum(w * (x - m) ** 2 for w, x in zip(weight, c)) / mass for c, m in zip(columns, mean)]
    pooled, n = math.fsum(var) / len(var), len({label(r) for r, *_ in items})
    varies = pooled > 1e-12 * inner(mean, mean) / len(mean)     # more than rounding
    return mean, [math.sqrt((n + 1) / (n * s + pooled) / len(var)) if varies else 0.0 for s in var]


def standard(items, mean, scale):
    return [array('d', [(a - m) * s for a, m, s in zip(o['x'], mean, scale)]) for _, o, *_ in items]


def policies_from(rows):
    """{name: (Logit, stats)}: a constant, a state-only and a joint policy, each
    alone at the full KL and logit budget. Everything comes from rows. The
    Logit is what an engine executes, with v already rounded to FP32. Logits
    stay within the range seen here.
    """
    items = pushes(rows)
    if not items:
        return {}
    weight, push = [x[2] for x in items], [x[3] for x in items]
    mass, (mean, scale) = math.fsum(weight), calibrate(items)
    f = standard(items, mean, scale)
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


def flip_test(table, error=0.0):
    """Exact one-sided test of sum(table) when the signs of project p flip as a
    block, which multiplies table[p][q] by e_p*e_q. Flipping all projects
    changes nothing, so the first keeps its sign. Values closer than error are
    ties and count against the observed one."""
    n = len(table)
    pairs = [(p, q, table[p][q] + table[q][p]) for p in range(n) for q in range(p)]
    null = [math.fsum(e[p] * e[q] * a for p, q, a in pairs) for e in itertools.product((1,), *[(1, -1)] * (n - 1))]
    value, top = null[0], max(null)
    return dict(value=value, p=sum(x >= value - error for x in null) / len(null),
                ties=sum(abs(x - value) <= error for x in null) - 1,
                smallest_p=sum(x >= top - error for x in null) / len(null))


def project_test(rows):
    """Do the credits of different projects agree more than under random signs?

    Entry [p][q] of a table is the credit of held-out project p along the
    gradient of training project q, with x calibrated without p. The gradient is
    the learner's; the credit of p is split into outcome (delivery and checks)
    and speed, and the direction into
      shift    one constant for every thought
      between  the state direction at p's mean state: a shift per project
      within   the state direction around that mean: choosing between thoughts
    between + within is the fold's state policy of conditioning() before its
    positive step size and clamp.

    A project flips as a block: all its roots, siblings and actions. If signs
    affect nothing, that is exact, whatever the dependence inside a project.
    None for fewer than 2 or more than 16 projects.
    """
    names = sorted({r['project'] for r in rows})
    n = len(names)
    if not 2 <= n <= 16:
        return None
    items = pushes(rows, credit.WEIGHTS | dict(speed=0.0))
    weight, credits = [x[2] for x in items], dict(
        outcome=[x[3] for x in items],
        speed=[x[3] for x in pushes(rows, credit.WEIGHTS | dict(delivery=0.0, checks=0.0))])
    push = list(map(sum, zip(*credits.values())))
    groups = [[i for i, (r, *_) in enumerate(items) if r['project'] == name] for name in names]
    parts = ('within', 'between', 'shift')
    tables = {(kind, part): [[0.0] * n for _ in names] for kind in credits for part in parts}
    size = dict.fromkeys(parts, 0.0)        # of the terms that may cancel, for ties
    for p, held in enumerate(groups):
        train = [x for i, x in enumerate(items) if i not in held]
        if not held or not train:
            continue
        f = standard(items, *calibrate(train))
        norm = [math.sqrt(inner(x, x)) for x in f]
        w = [weight[i] for i in held]
        mass, reach = math.fsum(w), max(norm[i] for i in held)
        for q, group in enumerate(groups):
            if q == p or not group:
                continue
            g = [push[i] for i in group]
            direction = [inner(g, column) for column in zip(*(f[i] for i in group))]
            z = [inner(f[i], direction) for i in held]
            middle, shift = inner(w, z) / mass, math.fsum(g)
            for kind, all_credits in credits.items():
                c = [all_credits[i] for i in held]
                tables[kind, 'within'][p][q] = math.fsum(a * (b - middle) for a, b in zip(c, z))
                tables[kind, 'between'][p][q] = math.fsum(c) * middle
                tables[kind, 'shift'][p][q] = math.fsum(c) * shift
            state = mass * reach * math.fsum(weight[i] * norm[i] for i in group)
            size['within'] += state
            size['between'] += state
            size['shift'] += mass * math.fsum(weight[i] for i in group)
    out = dict(projects=n, flips=2 ** (n - 1), resolution=0.5 ** (n - 1), primary='outcome.within', contrast={
        kind: sum(any(abs(c[i]) > 1e-12 * weight[i] for i in group) for group in groups) for kind, c in credits.items()})
    out['delivery_contrast'] = len({p for (p, _), group in credit.by_root(rows).items()
                                    if len({r['delivered'] and r['durable'] for r in group}) > 1})
    for (kind, part), table in tables.items():
        out.setdefault(kind, {})[part] = flip_test(table, 1e-12 * size[part]) | dict(
            per_project=dict(zip(names, map(math.fsum, table))))
    return out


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
    need(len({salt for _, _, salt, _ in policies.values()}) == len(rows),
         'two rollouts share a salt: capture paired arms into separate files')
    credit.check_groups(rows)
    done = {label(r): r for r in credit.read_lines(args.out)} if os.path.exists(args.out) else {}
    need(done.keys() <= set(map(label, rows)), 'existing file contains unrelated rollouts')
    need(all(r['identity'] == identity for r in done.values()), 'existing options use another engine or axis')

    def store(row, **found):
        need(found['state'] == row['live_dj'], f'{label(row)}: replay differs from live D/J')
        kept = {k: v for k, v in row.items() if k != 'turns'}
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
    if pending:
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
                        need(len(x) == 8 * WIDTH, 'short option input')
                        z = score(logit, struct.unpack(f'>{WIDTH}f', bytes.fromhex(x)))
                        need((int(at), int(action)) == (opening, sign(salt, opening, z)),
                             'native and policy disagree on a sign')
                        options.append(dict(turn=turn, opening=opening, sign=int(action), x=x,
                                            after=len(prompt) + len(output) - opening - FIRST))
                        if logit is not UNIFORM:
                            options[-1]['propensity'] = chance(z)
                    credit.tell('progress', command='capture', rollout=label(row), turn=turn + 1, turns=turns,
                                actions=len(options))
                state = native.state()
                store(row, options=options, strength=strength, state=state)
                # Compare with D and J of the live session after its last ID.
                credit.tell('state', rollout=label(row), D=state[0], J=state[1])
    credit.tell('done', command='capture', rollouts=len(done), captured_now=len(pending),
                actions=sum(len(r['options']) for r in done.values()))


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
    kind = 'state' if getattr(args, 'state_only', False) else 'joint'
    logit, stats = policies_from(rows)[kind]
    if kind == 'state':
        need(logit.limit > 0 and any(logit.v), 'no conditional direction to export')
    constant, spread = matched(rows, logit)
    report['executed_kind'] = kind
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
            p.add_argument('--state-only', action='store_true', help='omit the unconditional write shift')
            p.add_argument('--draws', type=int, default=999, help='sign redraws for the cross-project null')
    args = parser.parse_args()
    globals()[args.command + '_command'](args)


if __name__ == '__main__':
    main()
