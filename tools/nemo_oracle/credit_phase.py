"""One exploratory rank-one restriction of the Option gradient. TRAIN only.

Use the existing checked Option rows, with `kit` on each turn: whether its
*resulting* revision has tests, docs and passes the public gate. Independent
check coverage is the existing `checks` field. Fit the representation from
within-rollout contrasts, not the signs or the times. Pick its orientation
with the original full-task policy gradient. All rollouts still contribute to
the latter, including those that never reach the milestone.

Kit and independent checks are strictly offline supervision, not controller
inputs. A milestone is neither the terminal reward nor a stopping rule. Do
not use test outcomes to choose this subspace or a salt. Train on separate
projects and validate a locked policy; the direction estimated from these
same rollouts does not give an unbiased estimate of its own usefulness.
"""

import math
from array import array

import credit
import credit_option as option
from credit import need
from credit_option import inner


def progress(row):
    """One flag per turn, evaluated *before* any decision in it."""
    need(not row.get('forced'), 'requires an unedited training root')
    flags = [False]
    for t in row['turns'][:-1]:
        need(type(t.get('kit')) is bool and t['checks'] is not None, 'incomplete progress record')
        flags.append(t['kit'] and t['checks'] == 1)
    return flags


def mean(vectors):
    return [math.fsum(xs) / len(xs) for xs in zip(*vectors, strict=True)]


def direction(rows):
    projects = {}
    for (name, _), group in credit.by_root(rows).items():
        contrasts = []
        for row in group:
            flags, before, after = progress(row), [], []
            for o in row['options']:
                need(0 <= o['turn'] < len(flags), 'bad action index')
                (after if flags[o['turn']] else before).append(o['x'])
            if before and after:
                contrasts.append([a - b for a, b in zip(mean(after), mean(before), strict=True)])
        if contrasts:
            projects.setdefault(name, []).append(mean(contrasts))
    need(projects, 'no transition within a rollout')
    return mean([mean(roots) for roots in projects.values()])


def policy(rows):
    """D13OPT02 logit; no extra inference state and the original KL/RMS limits."""
    need(rows and all(r['split'] == 'train' for r in rows), 'TRAIN only')
    for r in rows:
        credit.check_outcome(r, 'train')
        need(r['state'] == r['live_dj'], 'uncertified training state')
    credit.check_groups(rows)
    option.check_policies(rows)
    need(len({(r['stamp'], credit.canonical(r['identity']), r['strength']) for r in rows}) == 1
         and rows[0]['strength'] > 0, 'incompatible training runs')
    need(all(o.get('propensity', .5) == .5 and o['sign'] in (-1, 1) for r in rows for o in r['options']),
         'requires uniform exploration')
    axis = direction(rows)
    items = option.pushes(rows)
    need(items, 'no effective actions')
    mass = sum(w for _, _, w, _ in items)
    center = math.fsum(inner(axis, o['x']) * w for _, o, w, _ in items) / mass
    score = [inner(axis, o['x']) - center for _, o, _, _ in items]
    slope = inner([push for _, _, _, push in items], score)
    power = math.fsum(item[2] * x * x for item, x in zip(items, score))
    need(power > 0 and math.isfinite(power) and slope and math.isfinite(slope), 'no usable gradient')
    step = math.copysign(min(math.sqrt(8 * credit.KL / power), credit.CAP * math.sqrt(mass / power)), slope)
    return option.Logit(-step * center, abs(step) * max(map(abs, score)), array('f', [x * step for x in axis]))
