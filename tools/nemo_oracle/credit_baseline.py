"""A less noisy baseline for credit_option.py, and a test of whether it is one.

  C="python3 -B tools/nemo_oracle/credit_baseline.py"
  $C --options options.jsonl                                   report only
  $C --options options.jsonl --state-only --out candidate.json also a candidate
                                                               for credit_option.py export

CPU only. Reward, rollouts, random signs, KL budget and the engine's policy are
those of credit_option.py. Only the number subtracted from the return changes.

Why. credit.advantages() compares a turn with its siblings. With two rollouts
per root that is one noisy return minus another: twice the variance of a return
around the root's true mean, on every thought of both. Here, for a thought at a
turn with the siblings' return S and the time H already spent at these checks,
  current   baseline = S + H
  prefix    baseline = level + M + a*(S - M) + b*(H - N) + N,   0 <= a, b <= 1
M, N, level, a and b come from the OTHER projects, by minimizing the squared
advantage there, and shrink toward the current baseline by one pseudo-project.
a=1 trusts the sibling, a=0 the other projects. After 7 deliveries in 8 a
delivery is then no longer news, and a failure still is.

Why it stays unbiased. The sign is a fair coin given everything before it. Any
number that does not depend on that coin or on what followed it has zero
expected product with it. S is an independent rollout, H is this rollout's
past, the rest is other projects. Never read: the rollout's own return, later
turns or grades, the number of its thoughts or IDs, "after", and any sign at
all. This holds for fixed feature scales, as for the current estimator, and
requires a check suite that does not depend on the rollout: if the final tests
were extended because of what a rollout did, its earlier "checks" know its future.

"variance" holds out one project at a time. noise is sum push^2*|f|^2, the
variance of that project's state gradient if signs affect nothing, with |f|
and the baseline from the other projects. It reads no sign.
  ratio              noise relative to the current baseline, all projects
  worst_without_one  the same after dropping the least favourable project
  holds              both below 1; an exploratory screen
  squared_ratio      same for the squared gradient, |sum push*f|^2, with all
                     dependence between a project's thoughts. Both estimators
                     have the same mean, so old - new estimates the variance
                     removed without assuming a null, but far less precisely
  leak_z             sum of sign*change over its spread. Heuristic only; shared folds mean
                     the terms need not be independent
  if_root_mean_known what the exact mean return of each root would leave on
                     average: 1/2 for pairs. Not a bound on one sample
  effective_projects near 1: one project carries the noise and any ratio
"activation" also predicts the rest of the advantage from x by ridge regression.
It is a diagnostic, never exported. Reading the three ratios:
  prefix < 1               sibling noise was removable; use the candidate
  activation < prefix      x predicts returns across projects; worth modelling
  neither                  the rest arises after the thought, or needs its
                           project. More siblings per
                           root do (n/(n-1) for n), or siblings that branch
                           from one shared prefix ("forced")

"transfer" fits on the other projects, with their baselines also fitted without
the held one, and scores the executed policy on the held project. gain, outcome
and speed use the ORIGINAL credits for both directions; under "current" they
are the means of credit_option.conditioning(). corrected_gain scores the same
policy with the less noisy credits. Compare gains with their null_sd. Folds
share projects: this describes, and no p-value is given.

The project_test of credit_option.py and its "supported" are neither run nor
changed here. A candidate from this file is exploratory.
"""

import argparse
import math
import struct
from array import array
from pathlib import Path

import credit
import credit_option as option
from credit import label, need
from credit_option import inner


def projects(items):
    return sorted({row['project'] for row, *_ in items})


# ---- baseline ----------------------------------------------------------------

def past(group, row, turn, weights=credit.WEIGHTS):
    """[S, H] when this sampled turn starts. Their sum is the baseline of
    credit.advantages(). Only states through this turn are used."""
    def entry(states, checks):
        level = min(checks, max(c for c, _ in states))
        return next(i for i, (c, _) in enumerate(states) if c >= level)

    states = credit.episode(row, weights)[0][:turn + 1]
    checks, start = states[-1]
    others = [credit.episode(r, weights) for r in group if r is not row]
    return [math.fsum(rest[entry(s, checks)] for s, rest in others) / len(others),
            weights['speed'] * (start - states[entry(states, checks)][1]) / row['budget_s']]


def prefixes(rows, items):
    groups = credit.by_root(rows)
    return [past(groups[row['project'], row['root']], row, o['turn']) for row, o, *_ in items]


def credits(items):
    """The advantages in pushes(). The sign cancels exactly."""
    return [2 * push * o['sign'] / weight for _, o, weight, push in items]


def subtract(items, change):
    return [(row, o, weight, push - weight * c * o['sign'] / 2)
            for (row, o, weight, push), c in zip(items, change)]


def learn(items, states):
    """(level, [a-1, b-1], [M, N]) with the least squared advantage on items.

    The bounds keep the baseline between the current one and an average, also
    for a held project unlike all of these.
    """
    n, mass = len(projects(items)), [x[2] ** 2 for x in items]
    total, shrink = math.fsum(mass), n / (n + 1)
    middle = [inner(mass, column) / total for column in zip(*states)]
    z, y = [[a - m for a, m in zip(s, middle)] for s in states], credits(items)
    gram = [[math.fsum(w * s[j] * s[k] for w, s in zip(mass, z)) for k in range(2)] for j in range(2)]
    right = [math.fsum(w * s[j] * a for w, s, a in zip(mass, z, y)) for j in range(2)]
    slope = [0.0, 0.0]
    for _ in range(100):        # coordinate descent of a convex 2D problem in a box
        for j, k in ((0, 1), (1, 0)):
            if gram[j][j] > 1e-12 * total:
                slope[j] = max(-1.0, min(0.0, shrink * (right[j] - gram[j][k] * slope[k]) / gram[j][j]))
    return shrink * inner(mass, y) / total, slope, middle


def predict(model, state):
    level, slope, middle = model
    return level + math.fsum(b * (a - m) for a, b, m in zip(state, slope, middle))


def corrected(rows):
    """option.pushes(rows), each project with a baseline from the others."""
    items = option.pushes(rows)
    states, change = prefixes(rows, items), [0.0] * len(items)
    for name in projects(items):
        train = [i for i, x in enumerate(items) if x[0]['project'] != name]
        if not train:
            continue
        model = learn([items[i] for i in train], [states[i] for i in train])
        for i, x in enumerate(items):
            if x[0]['project'] == name:
                change[i] = predict(model, states[i])
    return subtract(items, change)


# ---- diagnostics -------------------------------------------------------------

def activation(items, f, left, held):
    """Ridge prediction of left from f, applied to held. The penalty weighs as
    much as one average project: thoughts of a rollout are not independent."""
    gram, mass = [[0.0] * len(f) for _ in f], [x[2] ** 2 for x in items]
    for i, a in enumerate(f):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = inner(a, f[j])
    penalty = math.fsum(w * gram[i][i] for i, w in enumerate(mass)) / len(projects(items))
    if not penalty:
        return [0.0] * len(held)
    for i, w in enumerate(mass):
        gram[i][i] += penalty / w
    dual = credit.solve(gram, left)
    direction = [inner(dual, column) for column in zip(*f)]
    return [inner(direction, x) for x in held]


def variance(rows):
    items = option.pushes(rows)
    states, groups = prefixes(rows, items), credit.by_root(rows)
    table, moved, known = {}, dict(prefix=[], activation=[]), []
    for name in projects(items):
        held, rest = [], []
        for x, s in zip(items, states):
            (held if x[0]['project'] == name else rest).append((x, s))
        inside, at = zip(*held)
        train, seen = zip(*rest)
        scales = option.calibrate(train)
        f, g = option.standard(inside, *scales), option.standard(train, *scales)
        model = learn(train, seen)
        prefix = [predict(model, s) for s in at]
        left = [a - predict(model, s) for a, s in zip(credits(train), seen)]
        change = dict(current=[0.0] * len(inside), prefix=prefix,
                      activation=[a + b for a, b in zip(prefix, activation(train, g, left, f))])
        size = [inner(x, x) for x in f]
        fold = table[name] = dict(actions=len(inside), rollouts=len({label(r) for r, *_ in inside}),
                                  keeps=dict(sibling=1 + model[1][0], spent=1 + model[1][1]))
        for kind, c in change.items():
            push = [x[3] for x in subtract(inside, c)]
            total = [inner(push, column) for column in zip(*f)]
            fold[kind] = dict(noise=math.fsum(p * p * s for p, s in zip(push, size)), squared=inner(total, total))
            if kind in moved:
                moved[kind] += [weight * a * o['sign'] for (_, o, weight, _), a in zip(inside, c)]
        for (row, _, _, push), s in zip(inside, size):
            n = len(groups[row['project'], row['root']])
            known.append(push * push * s * (n - 1) / n)

    def column(kind, key):
        return [fold[kind][key] for fold in table.values()]

    old, square = column('current', 'noise'), math.fsum(column('current', 'squared'))
    total = math.fsum(old)
    need(total > 0, 'no outcome contrast on any thought whose state varies')
    out = dict(per_project=table, effective_projects=total ** 2 / inner(old, old),
               if_root_mean_known=math.fsum(known) / total)
    for kind, terms in moved.items():
        new, spread = column(kind, 'noise'), math.sqrt(inner(terms, terms))
        # A project that carried all of the noise leaves no evidence without it.
        without = [(math.fsum(new) - a) / (total - b) if total - b > 1e-12 * total else 1.0 for a, b in zip(new, old)]
        ratio, worst = math.fsum(new) / total, max(without)
        out[kind] = dict(ratio=ratio, worst_without_one=worst, holds=ratio < 1 and worst < 1,
                         improved=sum(a < b for a, b in zip(new, old)),
                         squared_ratio=math.fsum(column(kind, 'squared')) / square if square else None,
                         leak_z=math.fsum(terms) / spread if spread else 0.0)
    return out


def policy(items, state_only):
    """(Logit, stats) of option.policies_from() for pushes that are given."""
    weight, push = [x[2] for x in items], [x[3] for x in items]
    mass, (mean, scale) = math.fsum(weight), option.calibrate(items)
    f = option.standard(items, mean, scale)
    shift, state = math.fsum(push), [inner(push, c) for c in zip(*f)]
    if state_only or shift * shift <= 1e-12 * inner(push, push):
        shift = 0.0
    if inner(state, state) <= 1e-12 * math.fsum(p * p * inner(x, x) for p, x in zip(push, f)):
        state = [0.0] * len(state)
    raw = [shift + inner(state, x) for x in f]
    power = math.fsum(w * t * t for w, t in zip(weight, raw))
    step = min(math.sqrt(8 * credit.KL / power), credit.CAP * math.sqrt(mass / power)) if power else 0.0
    top = step * max(map(abs, raw))
    v = array('f', [step * t * s for t, s in zip(state, scale)])
    return (option.Logit(step * shift - inner(v, mean), top, v),
            dict(kl=step * step * power / 8, rms=step * math.sqrt(power / mass), largest=top))


def transfer(rows):
    now, new = option.pushes(rows), corrected(rows)
    outcome, found = option.pushes(rows, credit.WEIGHTS | dict(speed=0.0)), {}
    for name in projects(now):
        train = [r for r in rows if r['project'] != name]
        for direction, items in (('current', option.pushes(train)), ('prefix', corrected(train))):
            for kind in ('state', 'joint'):
                logit, _ = policy(items, kind == 'state')
                for a, b, c in zip(outcome, now, new):
                    if b[0]['project'] == name:
                        z = option.score(logit, b[1]['x'])
                        found.setdefault((kind, direction), []).append((name, a[3] * z, b[3] * z, c[3] * z))
    out = {}
    for (kind, direction), parts in found.items():
        _, checked, gain, low = zip(*parts)
        out.setdefault(kind, {})[direction] = dict(
            gain=math.fsum(gain), null_sd=math.sqrt(inner(gain, gain)),
            outcome=math.fsum(checked), speed=math.fsum(gain) - math.fsum(checked),
            corrected_gain=math.fsum(low), corrected_null_sd=math.sqrt(inner(low, low)),
            per_project={name: math.fsum(x[2] for x in parts if x[0] == name) for name in projects(now)})
    return out


# ---- command -----------------------------------------------------------------

def load(path):
    """The checks of option.fit_command() and option.fit()."""
    rows = credit.read_lines(path)
    need(rows, 'no options')
    for row in rows:
        credit.check_outcome(row, 'train')
        need(row['state'] == row['live_dj'], 'uncertified replay')
        for o in row['options']:
            o['x'] = struct.unpack(f'>{option.WIDTH}f', bytes.fromhex(o['x']))
            need(o['sign'] in (1, -1) and all(map(math.isfinite, o['x'])), 'invalid option')
            need(o.get('propensity', 0.5) == 0.5, f'{label(row)}: actions of a learned policy have another score')
    credit.check_groups(rows)
    option.check_policies(rows)
    need(len({(r['stamp'], credit.canonical(r['identity']), r['strength']) for r in rows}) == 1,
         'mixed epoch, engine, axis or strength')
    need(rows[0]['strength'] > 0, 'strength 0 has no actions')
    need(len(projects(option.pushes(rows))) >= 3, 'needs three projects: one held out, two to fit each other')
    return rows


def run(args):
    rows = load(args.options)
    items = option.pushes(rows)
    report = dict(estimator='prefix', projects=len(projects(items)), rollouts=len(rows), actions=len(items),
                  options_sha256=credit.sha(Path(args.options).read_bytes()), identity=rows[0]['identity'],
                  variance=variance(rows), transfer=transfer(rows))
    if args.out:
        # Selection is exploratory: even sign-free statistics depend on sampled outcomes.
        prefix = report['variance']['prefix']
        need(prefix['holds'], f"no candidate: noise ratio {prefix['ratio']:.3f}, without one project "
                              f"{prefix['worst_without_one']:.3f}. Keep the current estimator")
        need(abs(prefix['leak_z']) <= 5, 'unusually large baseline-sign association; audit before export')
        logit, stats = policy(corrected(rows), args.state_only)
        need(logit.limit > 0 and (any(logit.v) or not args.state_only), 'no direction to export')
        constant, spread = option.matched(rows, logit)
        report.update(executed_kind='state' if args.state_only else 'joint', supported=False,
                      executed=stats | spread | dict(constant=constant))
        credit.save(args.out, credit.canonical(dict(
            policy='P(+1)=sigmoid(clamp(offset+v.x,-limit,limit)) once per thought at age 65; lab only',
            strength=rows[0]['strength'], offset=logit.offset, limit=logit.limit, v=list(logit.v), constant=constant,
            report=report)))
    credit.tell('done', command='baseline', **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--options', required=True)
    parser.add_argument('--out', help='also write a candidate, if the noise ratio holds')
    parser.add_argument('--state-only', action='store_true', help='omit the unconditional write shift')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
