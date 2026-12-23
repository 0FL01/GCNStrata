#!/usr/bin/env python3
"""Learn a T2 input from the outcomes of repeated OFF responses, or refuse to.

    python3 outcome_direction.py ROWS.jsonl --steering edge0.f32 --out DIR.f32 [--without PROJECT]

One JSON object per response, every prompt with the same samplers:
    project, prompt, arm   labels; arm is the sampler ("stock" twice and "min_p" once)
    think                  IDs of the first thought
    cost                   whole graded trajectory, that thought included
    rows, mean             from the native command U over ages 1..min(think of the prompt)//2

The question is whether responses to one prompt that went on to need less work already
differed, at equal age and in the same way across projects, in the residual entering
block 12. The target is -log(cost - think), without what log(think) explains: a direction
that only means "stop sooner" scores zero.

Each project is predicted from the others alone. A prompt is centred and scaled on itself;
the sampler offsets, the length slope and the direction all come from the training
projects (learn), and are applied as they are to the one held out. All of these must hold
to write a vector:
    p <= .05           see below
    all projects but one, at least, positive
    saving >= 10%      in later work, taking the response each held-out prompt is predicted
                       to finish cheapest instead of the average one; equal residuals
                       cannot be told apart and count as their average

p exchanges the residuals of the two responses that share a sampler, within prompts,
and nothing else. Those two are independent draws, so this is a valid test of "the residual
says nothing about length and later work". The third response stays in place: it adds to
the score but not to the evidence in p. An exchange leaves every offset, slope and
target as it was, so that no refit is needed.

The vector is the sum of target times residual, at the length of the shipped one. Its
negative is written next to it as the control. --without trains the vector on the other
projects only, so that this one can be used for the generation screen. The decision to
write it still uses all projects.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import struct
import sys
from collections import Counter, defaultdict, namedtuple
from operator import itemgetter, mul
from pathlib import Path

WIDTH = 9216
LEAST_ROWS = 32
DRAWS = 9999
LARGEST = 3.4028234663852886e38  # FP32

# goal: -log(later work), length: log(think), shift: residual; all centred within the prompt.
# same: the first response of the prompt with this residual.
Response = namedtuple('Response', 'project prompt arm think later goal length shift same')


def dot(a, b):
    return sum(map(mul, a, b))


def label(value):
    if type(value) not in (str, int):
        raise ValueError('expected text or integer labels')
    return str(value)


def whole(value):
    if type(value) is not int or value < 0:
        raise ValueError('expected a count')
    return value


def real(value):
    if type(value) not in (int, float) or not abs(value) <= LARGEST:  # also NaN
        raise ValueError('expected a finite number')
    return float(value)


def centre(vectors):
    """Differences from the first come first: equal inputs give exact zeros."""
    vectors = [[a - b for a, b in zip(v, vectors[0])] for v in vectors]
    mean = [sum(column) / len(vectors) for column in zip(*vectors)]
    return [[a - b for a, b in zip(v, mean)] for v in vectors]


def prepare(group):
    """Everything that needs one prompt only."""
    same = []
    for i, row in enumerate(group):
        size = dot(row['mean'], row['mean'])
        same.append(next((j for j in sorted(set(same)) if
                          sum((a - b) ** 2 for a, b in zip(row['mean'], group[j]['mean'])) <= 1e-12 * size), i))
    shift = centre([group[j]['mean'] for j in same])
    size = math.sqrt(sum(dot(v, v) for v in shift))  # every prompt counts the same
    if size:
        shift = [[a / size for a in v] for v in shift]
    later = [math.log(row['cost'] - row['think']) for row in group]
    scalars = centre([[-a, math.log(row['think'])] for a, row in zip(later, group)])
    return [Response(row['project'], row['prompt'], row['arm'], row['think'], a, *b, v, j)
            for row, a, b, v, j in zip(group, later, scalars, shift, same)]


def load(lines):
    prompts = defaultdict(list)
    for line in lines:
        if line.strip():
            row = json.loads(line)
            row = dict({key: label(row[key]) for key in ('project', 'prompt', 'arm')},
                       think=whole(row['think']), rows=whole(row['rows']), cost=real(row['cost']),
                       mean=[real(v) for v in row['mean']])
            if len(row['mean']) != WIDTH:
                raise ValueError('unexpected residual size')
            if not 0 < row['think'] < row['cost']:
                raise ValueError('cost must include the thought')
            prompts[row['project'], row['prompt']].append(row)
    kept = []
    for group in prompts.values():
        if any(row['rows'] != group[0]['rows'] or 2 * row['rows'] > row['think'] for row in group):
            raise ValueError('responses to one prompt need the same ages, from the first half of the shortest')
        if group[0]['rows'] >= LEAST_ROWS:
            kept.append(group)
    arms = [Counter(row['arm'] for row in group) for group in kept]
    if not kept or any(a != arms[0] for a in arms) or sorted(arms[0].values())[-2:] not in ([2], [1, 2]):
        raise ValueError('expected the same samplers for every prompt, exactly one of them twice')
    return [r for group in kept for r in prepare(group)], len(prompts) - len(kept)


def learn(train):
    """All that is estimated across prompts. It must be given the training projects only."""
    members = defaultdict(list)
    for i, r in enumerate(train):
        members[r.arm].append(i)
    goal, length = ({arm: sum(getattr(train[i], name) for i in index) / len(index)
                     for arm, index in members.items()} for name in ('goal', 'length'))
    y = [r.goal - goal[r.arm] for r in train]
    x = [r.length - length[r.arm] for r in train]
    size = dot(x, x)
    slope = dot(y, x) / size if size > 1e-18 * len(train) else 0.

    def target(r):
        return r.goal - goal[r.arm] - slope * (r.length - length[r.arm])

    weights = [target(r) for r in train]
    if dot(weights, weights) <= 1e-18 * dot(y, y):  # nothing left but rounding
        weights = [0.] * len(train)
    return weights, target, members


def crossfit(responses):
    """Prediction and target of every response from the other projects. The score, the sum
    of their products, also equals the sum of coefficient[i][j]*gram[i][j]."""
    count = len(responses)
    gram = [[0.] * count for _ in responses]
    for i in range(count):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = dot(responses[i].shift, responses[j].shift)
    guess, goals = [0.] * count, [0.] * count
    coefficient = [[0.] * count for _ in responses]
    for name in sorted({r.project for r in responses}):
        kept = [i for i, r in enumerate(responses) if r.project != name]
        weights, target, members = learn([responses[i] for i in kept])
        for i, r in enumerate(responses):
            if r.project != name:
                continue
            # The residual less the usual one of its sampler. In training that offset drops
            # out, because the weights of a sampler sum to zero.
            peers = [kept[k] for k in members[r.arm]]
            goals[i] = target(r)
            for w, j in zip(weights, kept):
                guess[i] += w * (gram[i][j] - sum(gram[k][j] for k in peers) / len(peers))
                coefficient[i][j] += goals[i] * w
                for k in peers:
                    coefficient[k][j] -= goals[i] * w / len(peers)
    return guess, goals, coefficient, gram


def exchange(responses, groups, coefficient, gram, draws):
    """One-sided p over exchanges of the two residuals that share a sampler."""
    pairs = []
    for index in groups:
        for i, j in itertools.combinations(index, 2):
            if responses[i].arm == responses[j].arm and responses[i].same != responses[j].same:
                pairs.append((i, j))

    def score(swaps):
        order = list(range(len(responses)))
        for (i, j), swap in zip(pairs, swaps):
            if swap:
                order[i], order[j] = j, i
        pick = itemgetter(*order)
        return sum(dot(line, pick(gram[i])) for line, i in zip(coefficient, order))

    # Exchanges that change nothing must count as ties whatever the rounding.
    slack = 1e-12 * sum(abs(a * b) for line, row in zip(coefficient, gram) for a, b in zip(line, row))
    least = score([0] * len(pairs)) - slack
    if 2 ** len(pairs) <= draws:
        scores = [score(swaps) for swaps in itertools.product((0, 1), repeat=len(pairs))]
        return sum(s >= least for s in scores) / len(scores), len(pairs)
    rng = random.Random(0)
    above = sum(score([rng.getrandbits(1) for _ in pairs]) >= least for _ in range(draws))
    return (1 + above) / (1 + draws), len(pairs)


def fit(responses, draws):
    names = sorted({r.project for r in responses})
    if len(names) < 3:
        raise ValueError('expected several projects')
    groups = defaultdict(list)
    for i, r in enumerate(responses):
        groups[r.project, r.prompt].append(i)
    groups = list(groups.values())
    guess, goals, coefficient, gram = crossfit(responses)
    p, pairs = exchange(responses, groups, coefficient, gram, draws)

    def average(index):
        return sum(responses[i].later for i in index) / len(index)

    def saving(choose):
        return 1 - math.exp(sum(average(choose(index)) - average(index) for index in groups) / len(groups))

    def predicted(index):
        top = max(guess[i] for i in index)
        same = {responses[i].same for i in index if guess[i] == top}
        return [i for i in index if responses[i].same in same]

    def shortest(index):
        least = min(responses[i].think for i in index)
        return [i for i in index if responses[i].think == least]

    by_project = {name: sum(a * b for a, b, r in zip(goals, guess, responses) if r.project == name) for name in names}
    report = dict(prompts=len(groups), responses=len(responses), exchangeable_prompts=pairs,
                  distinct_residuals=len({(r.project, r.prompt, r.same) for r in responses}), p=p,
                  positive_projects=sum(v > 0 for v in by_project.values()), projects=len(names),
                  by_project=by_project, saving=saving(predicted), saving_shortest_thought=saving(shortest),
                  saving_best_possible=saving(lambda index: [min(index, key=lambda i: responses[i].later)]))
    report['pass'] = p <= .05 and report['positive_projects'] >= len(names) - 1 and report['saving'] >= .10
    return report


def direction(responses, effort, without=None):
    train = [r for r in responses if r.project != without]
    if without is not None and len(train) == len(responses):
        raise ValueError('unknown project')
    weights = learn(train)[0]
    v = [dot(weights, column) for column in zip(*(r.shift for r in train))]
    size, goal = math.sqrt(dot(v, v)), math.sqrt(dot(effort, effort))
    if not size or not goal:
        raise ValueError('empty direction')
    v = [a * goal / size for a in v]
    return v, dict(cosine_to_shipped=dot(v, effort) / goal ** 2, largest_coordinate=max(a * a for a in v) / goal ** 2)


def pack(values):
    """Little-endian FP32, as the engine reads it; a value out of range raises."""
    return struct.pack(f'<{WIDTH}f', *values)


def unpack(data):
    if len(data) != 4 * WIDTH:
        raise ValueError('unexpected steering size')
    values = struct.unpack(f'<{WIDTH}f', data)
    if not all(map(math.isfinite, values)):
        raise ValueError('nonfinite steering')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('rows', type=Path)
    parser.add_argument('--steering', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--without')
    args = parser.parse_args()
    outputs = ((args.out, 1), (Path(f'{args.out}.minus'), -1))
    if any(path.exists() for path, _ in outputs):
        parser.error('output exists')
    effort = unpack(args.steering.read_bytes())
    with args.rows.open(encoding='utf-8') as file:
        responses, short = load(file)
    if args.without is not None and args.without not in {r.project for r in responses}:
        parser.error('unknown project')
    report = fit(responses, DRAWS)
    report['prompts_too_short'] = short
    if report['pass']:
        v, about = direction(responses, effort, args.without)
        report.update(about, without=args.without, files={})
        for path, sign in outputs:
            data = pack([sign * a for a in v])
            with path.open('xb') as file:
                file.write(data)
            report['files'][str(path)] = hashlib.sha256(data).hexdigest()
    print(json.dumps(report, indent=1))
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
