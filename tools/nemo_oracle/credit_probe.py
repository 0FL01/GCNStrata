"""Does a fitted t2-credit gate move mass off the repeated loop, or fit an artifact?

  P="python3 -B tools/nemo_oracle/credit_probe.py"
  A="--rollouts train.jsonl --scores scores.jsonl --fit fit/ --model H5.gguf"
  $P explain $A                                            CPU, stored scores only
  $P redraw  $A --engine ./native/strata-nemo --steer axis.bin      one engine

explain gives every sampled turn one kind, from its IDs and grades alone:
  gain, loss   this turn's tools changed the share of independent checks
  entry        the first reply of the rollout that copies: identical to an
               earlier reply, or its first 512 IDs already stand in its prompt
  exact, head  later copies: identical reply, or only those first 512 IDs
  again        a new thought, but tool-call IDs already used at these checks.
               Can be legitimate, for example a rerun after an ungraded edit
  green        every check already passed before this turn
  lead, other  the rest, before the rollout's last gain or not
"table" is each kind's part of the fitted objective, w.g, split by reward term.
"noise" is its size if outcomes ignored the draws, "largest" the share of one
turn. "learned" and "sham" are predicted changes of log P in nats, [first
order, with the diagonal curvature]; positive means more likely.
"refit" repeats the step with part of the evidence removed. The Fisher matrix
stays the same, so only the evidence differs. Nothing is written.

Limits: the credit is the rollout's later outcome, not the worth of the turn.
Turns of one rollout are not independent; roots are. The full fit is in-sample.
Refits are sensitivity checks, not held-out predictions: Fisher and the
feature calibration are still shared. "useful" includes turns leading up to
progress and is not a causal assessment. Leave probabilities are arithmetic
means at the observed prefixes, not an estimate of escaping the whole loop.

redraw replays a few automatically chosen turns under zero, learned and sham.
It scores the original reply and then draws from the client's own seed stream.
A turn counts only if zero reproduces the original IDs and the stored log P.
Each arm recomputes the whole history under its gate, as serving would. The
engine cannot hold the zero-gate state fixed and gate only the new reply, so
the two effects are not separated. One draw is an example, log P is the
measurement. Diverging from a copy is not a solve. Output has no IDs or text.
"""

import argparse
import itertools
import json
import math
import random
from array import array
from collections import Counter
from pathlib import Path

if __package__:
    from . import credit
else:
    import credit

dot, label, need = credit.dot, credit.label, credit.need

COPY = 512
COPIES, USEFUL = ('entry', 'exact', 'head'), ('gain', 'lead')
KINDS = ('gain', 'lead', 'entry', 'exact', 'head', 'again', 'green', 'other', 'loss')


def short(x):
    if isinstance(x, float):
        return float(f'{x:.4g}')
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    return [short(v) for v in x] if isinstance(x, (list, tuple)) else x


# ---- turns -------------------------------------------------------------------

def within(prompt, output):
    """Do the first COPY IDs of this reply already stand in its prompt?"""
    if len(output) < COPY:
        return False
    text, part = (array('I', ids).tobytes() for ids in (prompt, output[:COPY]))
    at = text.find(part)
    while at >= 0 and at % array('I').itemsize:
        at = text.find(part, at + 1)
    return at >= 0


def action(output, controls):
    """The tool-call IDs of a finished reply."""
    call = controls[2]
    return tuple(output[output.index(call):]) if call in output and output[-1] == credit.EOS else None


def study(row, turns, controls):
    """Facts about each sampled turn. Grades come from row, IDs from turns."""
    before = [checks for checks, _ in credit.episode(row)[0]]
    final = next((t['checks'] for t in reversed(row['turns']) if t['checks'] is not None), row['checks0'])
    after = before[1:] + [final]
    last = max((i for i, (a, b) in enumerate(zip(before, after)) if b > a), default=-1)
    out, replies, actions, entered, previous = [], set(), set(), False, None
    for i, (prompt, output) in enumerate(turns):
        reply, call = tuple(output), action(output, controls)
        exact, again = reply in replies, call in actions
        copied = exact or within(prompt, output)
        if after[i] != before[i]:
            kind = 'gain' if after[i] > before[i] else 'loss'
        elif copied:
            kind = 'entry' if not entered else 'exact' if exact else 'head'
        else:
            kind = 'again' if again else 'green' if before[i] == 1 else 'lead' if i < last else 'other'
        out.append(dict(kind=kind, depth=len(prompt), copied=copied, again=again, same=reply == previous,
                        earlier=frozenset(actions)))
        entered, previous = entered or copied, reply
        replies.add(reply)
        if after[i] != before[i]:
            actions.clear()
        elif call:
            actions.add(call)
    return out


def longest(facts):
    """The longest stretch of replies identical to the one just before."""
    best = []
    for same, group in itertools.groupby(range(len(facts)), lambda i: facts[i]['same']):
        group = list(group)
        if same and len(group) > len(best):
            best = group
    return best


def select(rows, facts):
    """Up to three turns of the longest loop, each with a useful turn at a
    similar depth. Projects and scores play no part in the choice."""
    runs = {label(r): longest(facts[label(r)]) for r in rows}
    loop = max(sorted(runs), key=lambda name: len(runs[name]))
    run, turns = runs[loop], facts[loop]
    need(run, 'no reply was repeated back to back')
    first = {key: next((i for i, t in enumerate(turns) if t[key]), None) for key in ('copied', 'again')}
    picks = {}
    for role, i in (('entry', first['copied']), ('action', first['again']), ('run', run[len(run) // 2])):
        if i is not None:
            picks.setdefault((loop, i), role)
    pool = [(row['project'], label(row), i) for row in rows
            for i, t in enumerate(facts[label(row)]) if t['kind'] in USEFUL]
    used = Counter()
    for _, i in list(picks):
        free = [x for x in pool if x[1:] not in picks]
        if free:
            project, name, k = min(free, key=lambda x: (
                facts[x[1]][x[2]]['kind'] != 'gain', used[x[0]],
                abs(facts[x[1]][x[2]]['depth'] - turns[i]['depth']), x))
            picks[name, k] = facts[name][k]['kind']
            used[project] += 1
    return picks


# ---- stored scores -----------------------------------------------------------

def effect(turn, w):
    """Predicted change of log P. The replay measured no cross derivatives."""
    first = dot(w, turn['score'])
    return [first, first + dot([x * x for x in w], turn['second']) / 2]


def total(turns, w):
    return [math.fsum(x) for x in zip(*(effect(t, w) for t in turns))] or [0.0, 0.0]


def explain(rows, facts, report):
    """(event, fields) lines. Reads scores and grades, never an engine."""
    learned, sham = report['learned'], report['sham']
    groups, f, m = credit.by_root(rows), credit.fisher(rows), len(learned)
    metric, roots, out = credit.damped(f), Counter(project for project, _ in groups), []
    parts = {}
    for name in credit.WEIGHTS:
        only = {k: x * (k == name) for k, x in credit.WEIGHTS.items()}
        parts[name] = {label(r): a for group in groups.values() for r, a in zip(group, credit.advantages(group, only))}

    def turns(names):
        return [t for r in rows for t, x in zip(r['scored'], facts[label(r)]) if x['kind'] in names]

    spread = dot(learned, credit.matvec(f, learned))
    for key, group in groups.items():
        scale = 1 / (len(group) * roots[key[0]] * len(roots))
        for kind in KINDS:
            mine = [(label(r), i, t) for r in group for i, t in enumerate(r['scored'])
                    if facts[label(r)][i]['kind'] == kind]
            if not mine:
                continue
            along = [dot(learned, t['score']) for *_, t in mine]
            push = {p: [scale * parts[p][name][i] * x for (name, i, _), x in zip(mine, along)] for p in parts}
            each = [math.fsum(x) for x in zip(*push.values())]
            size = math.fsum(map(abs, each))
            part = [t for *_, t in mine]
            out.append(('table', dict(
                root='/'.join(key), kind=kind, turns=len(part), ids=sum(t['n'] for t in part),
                nats=-math.fsum(t['logp'] for t in part), push={p: math.fsum(x) for p, x in push.items()},
                noise=math.sqrt(dot(each, each)), largest=max(map(abs, each)) / size if size else 0.0,
                fisher_share=scale * dot(along, along) / spread if spread else 0.0,
                learned=total(part, learned), sham=total(part, sham))))

    for row in rows:
        run = [row['scored'][i] for i in longest(facts[label(row)])]
        if run:
            logp = math.fsum(t['logp'] for t in run)
            # Mean chance per turn to leave the exact IDs. A paraphrase leaves too.
            out.append(('loop', dict(rollout=label(row), repeats=len(run), nats=-logp, leave={
                name: math.fsum(-math.expm1(min(0.0, t['logp'] + (effect(t, w)[1] if w else 0.0)))
                                for t in run) / len(run)
                for name, w in (('zero', None), ('learned', learned), ('sham', sham))})))

    everything = lambda key, kind: True
    tests = [('full', parts, everything), ('outcome only', ('delivery', 'checks'), everything),
             ('speed only', ('speed',), everything),
             ('without copies', parts, lambda key, kind: kind not in COPIES),
             ('copies only', parts, lambda key, kind: kind in COPIES),
             ('without green', parts, lambda key, kind: kind != 'green')]
    tests += [('without ' + '/'.join(k), parts, lambda key, kind, k=k: key != k) for k in groups]
    for name, use, keep in tests:
        g = credit.equal_projects({key: credit.mean(
            [math.fsum(parts[p][label(r)][i] * t['score'][j] for p in use for i, t in enumerate(r['scored'])
                       if keep(key, facts[label(r)][i]['kind'])) for j in range(m)] for r in group)
            for key, group in groups.items()})
        w = credit.step(g, f)
        if not any(w):
            out.append(('refit', dict(evidence=name, w=None)))
            continue
        norm = math.sqrt(dot(w, credit.matvec(metric, w)) * dot(learned, credit.matvec(metric, learned)))
        same = dot(w, credit.matvec(metric, learned)) / norm
        need(name != 'full' or same > 1 - 1e-6, 'the fit does not follow from these scores')
        out.append(('refit', dict(evidence=name, w=w, cosine=same, entry=total(turns(('entry',)), w),
                                  copies=total(turns(('exact', 'head')), w), useful=total(turns(USEFUL), w))))
    every = [t for r in rows for t in r['scored']]
    # log P cannot exceed 0: such turns show where the extrapolation fails.
    out.append(('limits', {name: dict(turns=len(every), above_zero=sum(t['logp'] + effect(t, w)[1] > 1e-3 for t in every))
                           for name, w in (('learned', learned), ('sham', sham))}))
    return out


def load(args):
    rows = credit.read_lines(args.scores)
    report = json.loads(credit.read_private(Path(args.fit) / 'report.json'))
    need(report['scores_sha256'] == credit.sha(Path(args.scores).read_bytes()), 'the fit used other scores')
    rollouts = {label(r): r for r in credit.load_rollouts(args.rollouts, 'train')}
    need(rows and len(rows) == len(rollouts) and set(rollouts) == set(map(label, rows)), 'scores and rollouts differ')
    controls, facts = credit.controls(args.model), {}
    for row in rows:
        name = credit.check_outcome(row, 'train')
        raw = rollouts[name]
        need(credit.tags(raw)['tokens'] == row['tokens'], f'{name}: IDs changed since it was scored')
        need(all(raw[k] == row[k] for k in ('stamp', 'checks0', 'delivered', 'durable', 'elapsed_s', 'budget_s')) and
             [(t['checks'], t['start_s']) for t in raw['turns']] ==
             [(t['checks'], t['start_s']) for t in row['turns']], f'{name}: outcomes changed since scoring')
        need(len(row['scored']) == len(row['turns']) - row['forced'], f'{name}: scores do not match turns')
        facts[name] = study(row, credit.sampled(rollouts[name]), controls)
    return rows, rollouts, controls, facts, report


def explain_command(args):
    rows, _, _, facts, report = load(args)
    for event, fields in explain(rows, facts, report):
        credit.tell(event, **short(fields))
    if any(map(longest, facts.values())):
        forced = {label(r): r['forced'] for r in rows}
        for (name, i), role in select(rows, facts).items():
            credit.tell('would_redraw', rollout=name, turn=forced[name] + i + 1, role=role, depth=facts[name][i]['depth'])
    credit.tell('done', command='explain', rollouts=len(rows), roots=len(credit.by_root(rows)))


# ---- native redraw -----------------------------------------------------------

def draw(native, prompt, stream, limit):
    """The adapter's sampling loop: one 63-bit seed per token."""
    native.prompt(prompt)
    rng, out = random.Random(stream), []
    while len(out) < limit and credit.EOS not in out[-1:]:
        out.append(int(native.call(f'S 1 1 0 {rng.getrandbits(63)}', ('T',))[1]))
    return out


def judge(case, ids, controls):
    """Counts and flags only; None where the reply is too short or unfinished."""
    call = action(ids, controls)
    return dict(ids=len(ids), finished=ids[-1] == credit.EOS, closed_thought=controls[1] in ids,
                diverged_at=next((i for i, (a, b) in enumerate(zip(ids, case['output'])) if a != b), None),
                copies_prompt=within(case['prompt'], ids) if len(ids) >= COPY else None,
                repeats_action=call in case['earlier'] if call else None,
                original_action=call == action(case['output'], controls) if call else None)


def redraw_command(args):
    need(args.limit > COPY, f'--limit must exceed {COPY}')
    rows, rollouts, controls, facts, report = load(args)
    engine_sha = credit.sha(Path(args.engine).read_bytes())
    need(all(r['identity']['engine'] == engine_sha for r in rows),
         'redraw must use the scored engine')
    gates = dict(zero=credit.ZERO)
    need(rows[0]['identity']['base'] == credit.sha(credit.ZERO), 'only a fit on plain T2 can be redrawn')
    for name in ('learned', 'sham'):
        gates[name] = (Path(args.fit) / f'{name}.gate').read_bytes()
        need(credit.sha(gates[name]) == report[f'{name}_sha256'], f'{name}.gate is not the fitted one')
    picks, cases = select(rows, facts), []
    for row in rows:
        name = label(row)
        # Prompts reach hundreds of thousands of IDs: keep only the chosen ones.
        for i, (prompt, output) in enumerate(credit.sampled(rollouts[name])):
            if (name, i) in picks:
                turn = row['forced'] + i + 1
                cases.append(dict(rollout=name, turn=turn, role=picks[name, i], prompt=prompt, output=output,
                                  stream=f"D13:{row['rollout']}:{turn}", scored=row['scored'][i],
                                  earlier=facts[name][i]['earlier'], late=len(credit.steered(prompt, output, controls))))
    sums = {arm: {side: [] for side in ('loop', 'useful')} for arm in ('learned', 'sham')}
    with credit.Native(args) as native:
        for arm, gate in gates.items():
            native.install(gate)
            for case in cases:
                prompt, output = case['prompt'], case['output']
                native.prompt(prompt)
                logp = native.append(output, case['late'])[0]
                limit = min(args.limit, credit.CTX - len(prompt) - 1)
                where = dict(rollout=case['rollout'], turn=case['turn'], role=case['role'], arm=arm, depth=len(prompt))
                if arm == 'zero':
                    ids = draw(native, prompt, case['stream'], min(limit, len(output)))
                    gap = logp - case['scored']['logp']
                    case.update(zero=logp, valid=ids == output[:limit] and abs(gap) <= 1e-6)
                    credit.tell('redraw', **where, valid=case['valid'], original_ids=len(output), logp=logp,
                                stored_gap=gap, **judge(case, ids, controls))
                    continue
                ids, change = draw(native, prompt, case['stream'], limit), logp - case['zero']
                sums[arm]['useful' if case['role'] in USEFUL else 'loop'].append(change)
                credit.tell('redraw', **where, change=change, predicted=effect(case['scored'], report[arm]),
                            **judge(case, ids, controls))
            if arm == 'zero':
                refused = sum(not case['valid'] for case in cases)
                cases = [case for case in cases if case['valid']]
                need(cases, 'zero reproduced no original draw: nothing can be interpreted')
    credit.tell('done', command='redraw', refused=refused, history='recomputed under each gate', change={
        arm: {side: dict(turns=len(x), nats=math.fsum(x)) for side, x in v.items()} for arm, v in sums.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, extra in (('explain', ()), ('redraw', ('engine', 'steer'))):
        p = sub.add_parser(name)
        for key in ('rollouts', 'scores', 'fit', 'model', *extra):
            p.add_argument('--' + key, required=True)
        if extra:
            p.add_argument('--limit', type=int, default=2048, help='drawn IDs per turn and arm')
    args = parser.parse_args()
    globals()[args.command + '_command'](args)


if __name__ == '__main__':
    main()
