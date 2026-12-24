"""Train the D13OPT02 sigmoid from runs that differ in exactly one write decision.

A base run executes every steered thought with one sign b. A flip run repeats it
with the same seeds and world, and takes -b at one thought chosen beforehand.
The policy it trains, its files and its export are those of credit_option.py.

  C="python3 -B tools/nemo_oracle/credit_pair.py"
  $C plan    --out study/ --strength 0.5 --flips 2 P1/R1 P2/R2 ...   before any run
             run one Solo per root with the printed base policy
  $C capture --policies study/ --rollouts train.jsonl --captures caps.jsonl \\
             --model H5.gguf --engine ./native/strata-nemo --steer axis.bin
  $C flip    --study study/ --rollouts train.jsonl --captures caps.jsonl --model H5.gguf
             run one Solo per printed flip policy, with the base run's seeds
  $C capture ...                                      again; replays only new runs
  $C audit   --study study/ --rollouts train.jsonl --captures caps.jsonl     CPU
  $C fit     --study study/ --rollouts train.jsonl --captures caps.jsonl --out candidate.json
  python3 -B tools/nemo_oracle/credit_option.py export --candidate candidate.json ...

Rollouts use credit.py's schema plus credit_option.py's live_dj, and two strings.
Both must be equal within a pair; this file cannot check what they stand for:
  exogenous  the seed schedule, snapshot, environment and client. Seeds must
             follow the request index, not its content.
  grader     the revision of the checks and rules behind checks and durable.
             After a correction, regrade both runs of every affected pair.

One flip with the present engine. With <a,b> = sum a_i*b_i/g_i^2, g the gain of
the norm that made x, and u(x) = <x,target>/<target,target>, a flip run executes
  z(x) = -b*(64 - 2^20*(1 - u(x))),  clamped to 32
This is -b at the target (u=1) and b wherever u <= 1 - 96/2^20. Nothing makes the
target the largest u: the norm's epsilon leaves q = <x,x>/3072 below 1 by an
amount that varies (.9982 to .9991 on 52 H5 states), so a state in the target's
direction with a larger q has u > 1. As q <= 1, u(x) <= cos(x,target)/sqrt(q of
the target): only states with a cosine above about .999 can be taken for it.
That is a reason to expect one flip, not evidence. flip evaluates the policy on
every thought of the base run, audit and fit on every thought of the flip run,
and each z must be exactly 32 or -32 as intended. "nearest" is the largest u of
another thought. At |z|=32 the random number behind a sign matters with
probability 1e-14 only, hence so do positions, which move once the runs diverge.

Limits of this mechanism:
  - The other signs are constant, not random. A linear z cannot also be 0 at all
    unseen states, and a uniform policy's signs are tied to absolute positions.
    Keeping P=1/2 elsewhere needs native code: an opening whose sign is
    inverted, and signs keyed by the thought's ordinal.
  - So a pair measures a flip among thoughts that all write b. b is a coin per
    root, which averages both cases. Using it near P=1/2 is an extrapolation.
  - Equal seeds cancel everything before the flip. After the first ID that
    differs the runs are in effect independent, whatever their seeds.

Selection. plan fixes a nonce; b and the order in which a run's thoughts are
flipped are hashes of it. Record the printed plan SHA before the first run. The
sum over a run's n thoughts is estimated by its drawn ones times n/flips.
  no thoughts  zero credit, kept in the averages; no flip run needed
  prefix       IDs differ before the decision. The flip cannot have caused this:
               the pair is left out and may be run again, a number of times fixed
               in advance. What remains describes reproducible prefixes only.
               A differing prompt is the world, a differing output seeds/engine
  missing      fit refuses: a crashed or abandoned run may be an effect
  broken       fit refuses: a second flip, other x or grades for equal IDs, a
               changed policy file or replay. If it cannot be repaired by grading
               or replay, drop the whole project and report that
A rollout that belongs to no planned policy stops audit and fit.

Time. Only the clock from the start of the flipped turn counts. The run that got
there earlier is moved to the later start, and what it did after the budget on
that clock is cut off. Both runs then had the same time left, so a slow prefix
cannot decide a delivery. prefix_s shows both starts, as a measure of clock
noise. Within the flipped turn, prefill and the IDs before the flip still count.
If all IDs are equal the flip did nothing and the pair counts as exactly zero.

Precision. Per run, one flip is usually a weaker estimator than random signs on
every thought, which inform all n thoughts at once. For equal numbers of runs,
its variance is n*r/2 times that of two random-sign siblings, r being the share
of the return's variance that remains after the flip. At n=13 it wins only for
r < 0.15. It buys identification: no other sign differs.

outcome.within of credit_option's project_test is the primary diagnostic, and
needs two different flipped thoughts in a project, hence --flips 2. Its flips
are exact for "write strength changes nothing", because b is a coin.
"supported" is positive outcome.within with p<=0.05 on TRAIN. It says nothing
about held-out projects; compare the exported arms live there. The p-value also
assumes that grading rules were fixed before the results were seen: after a
correction prompted by them it is exploratory.
"""

import argparse
import json
import os
import struct
import sys
from array import array
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import credit
import credit_option as option
from credit import label, need

WIDTH, FIRST = credit.WIDTH, option.FIRST
LIMIT = 32.0            # the format's largest: a sign is then certain up to 1e-14
SHARP = 2.0 ** 20       # states with u <= 1-3*LIMIT/SHARP keep the base sign
PAIRED = ('exogenous', 'grader', 'budget_s', 'checks0', 'forced')
GAIN = 'blk.12.moe_sc_norm.weight'
OUTCOME = credit.WEIGHTS | dict(speed=0.0)
SPEED = credit.WEIGHTS | dict(delivery=0.0, checks=0.0)


# ---- policies ----------------------------------------------------------------

def base_policy(strength, salt, sign):
    return option.pack_learned(strength, salt, option.Logit(sign * LIMIT, LIMIT, ()))


def flip_policy(strength, salt, sign, x, gain):
    """-sign at x, sign at states far from it; check() decides which those are."""
    need(len(x) == len(gain) == WIDTH, 'wrong width')
    dual = [a / g / g if g else 0.0 for a, g in zip(x, gain)]
    size = option.inner(dual, x)
    # An RMS norm is at most 1, and below it by its epsilon. More is another
    # gain. Less is no error: any positive g gives a valid, checked policy.
    need(0 < size / WIDTH <= 1 + 1e-4, 'x is not an RMS norm times this gain')
    v = array('f', [-sign * SHARP * a / size for a in dual])
    # The offset also absorbs the FP32 rounding of v.
    return option.pack_learned(strength, salt, option.Logit(-sign * 2 * LIMIT - option.inner(v, x), LIMIT, v))


def check(name, policy, strength, salt, sign, actions, at):
    """Evaluate a flip policy on recorded thoughts: -sign at index at, sign at all
    others, never in between. Returns the largest u of another thought."""
    found = option.read_policy(policy)
    need(found[:2] == (strength, salt), f'{name}: the policy has another strength or salt')
    logit, nearest = found[2], None
    for i, o in enumerate(actions):
        x = values(o)
        need(option.score(logit, x) == (-sign if i == at else sign) * LIMIT, f'{name}: thought {i} is on the wrong side of the flip')
        if i != at:
            u = 1 - (2 * LIMIT + sign * (logit.offset + option.inner(logit.v, x))) / SHARP
            nearest = u if nearest is None else max(nearest, u)
    return nearest


def shortcut_gain(model):
    """g of block 12's shortcut norm, the only tensor read."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gguf_reader import GGUFFile
    file = GGUFFile(model)
    found = [t for t in file.tensors if t.name == GAIN]
    need(len(found) == 1 and found[0].type_name == 'F32' and found[0].shape == [WIDTH], f'no FP32 {GAIN}')
    with open(model, 'rb') as f:
        f.seek(file.data_start + found[0].offset)
        return struct.unpack(f'<{WIDTH}f', f.read(4 * WIDTH))


# ---- plan --------------------------------------------------------------------

def draw(plan, *what):
    return credit.sha(credit.canonical([plan['nonce'], *what]))


def base_sign(plan, key):
    return 1 if int(draw(plan, 'sign', key), 16) & 1 else -1


def salt_of(plan, key):
    return bytes.fromhex(draw(plan, 'salt', key))[:16]


def targets(plan, key, found):
    """A uniform sample without replacement, in an order fixed by the plan."""
    return sorted(found, key=lambda o: draw(plan, 'target', key, o['opening']))[:plan['flips']]


def values(action):
    return struct.unpack(f'>{WIDTH}f', bytes.fromhex(action['x']))


# ---- runs --------------------------------------------------------------------

def load(args):
    study = Path(args.study)
    rows, captures = credit.load_rollouts(args.rollouts, 'train'), {}
    for row in rows:
        row.update(credit.tags(row))
    if os.path.exists(args.captures):
        captures = {c['label']: c for c in credit.read_lines(args.captures)}
    need(len({credit.canonical(c['identity']) for c in captures.values()}) <= 1, 'captures mix engines or axes')
    flips = study / 'flips.json'
    return SimpleNamespace(study=study, plan=json.loads(credit.read_private(study / 'plan.json')), rows=rows, captures=captures,
                           flips=json.loads(credit.read_private(flips)) if flips.exists() else [])


def captured(data, row):
    found = data.captures.get(label(row))
    need(found, f'{label(row)}: not captured yet')
    need(found['tokens'] == row['tokens'], f'{label(row)}: IDs changed since the capture')
    need(found.get('state') and found['state'] == row.get('live_dj'), f'{label(row)}: live D/J differ from the capture')
    return found


def check_planned(data):
    """No run may drop out unseen, for example because flips.json was replaced."""
    plan = data.plan
    known = {credit.sha(base_policy(plan['strength'], salt_of(plan, k), base_sign(plan, k))) for k in plan['roots']}
    known |= {f['policy'] for f in data.flips}
    for row in data.rows:
        need(row['policy'] in known, f'{label(row)}: ran no policy of this study')


def base_run(data, key):
    """(row, capture, thoughts that can affect something), or None before the run."""
    sign = base_sign(data.plan, key)
    policy = credit.sha(base_policy(data.plan['strength'], salt_of(data.plan, key), sign))
    found = [r for r in data.rows if r['policy'] == policy]
    if not found:
        return None
    need(len(found) == 1, f'{key}: more than one base run')
    row = found[0]
    need(f"{row['project']}/{row['root']}" == key, f'{label(row)}: ran the base policy of {key}')
    capture = captured(data, row)
    need(all(o['sign'] == sign for o in capture['actions']), f'{label(row)}: a base run left its sign')
    return row, capture, [o for o in capture['actions'] if o['after'] or o['turn'] + 1 < capture['turns']]


def difference(a, b, action):
    """Where two runs first differ before the decision row has acted, or None."""
    a, b, end = list(credit.sampled(a)), list(credit.sampled(b)), action['opening'] + FIRST
    for turn in range(action['turn'] + 1):
        if turn >= len(b):
            return f'turn {turn}: the run had ended'
        if a[turn][0] != b[turn][0]:
            return f'turn {turn}: prompt'
        size = end - len(a[turn][0]) if turn == action['turn'] else None
        if a[turn][1][:size] != b[turn][1][:size]:
            return f'turn {turn}: output'
    return None


def progress(row):
    """Checks passing before each turn, and at the end."""
    out = [row['checks0']]
    for turn in row['turns']:
        out.append(out[-1] if turn['checks'] is None else turn['checks'])
    return out


def verify(a, ca, b, cb, action, sign):
    """After an equal prefix: one flip, and nothing else unlike the base run."""
    name, at = label(b), ca['actions'].index(action)
    need([(o['turn'], o['opening'], o['x']) for o in ca['actions'][:at + 1]] ==
         [(o['turn'], o['opening'], o['x']) for o in cb['actions'][:at + 1]], f'{name}: equal IDs gave another x')
    need([o['sign'] for o in cb['actions']] == [-sign if i == at else sign for i in range(len(cb['actions']))],
         f'{name}: did not flip exactly one thought')
    turn = a['forced'] + action['turn']
    need(progress(a)[:turn + 1] == progress(b)[:turn + 1], f'{name}: equal IDs were graded differently')


def arms(a, b, action, sign, copies, slot=0):
    """The pair as two siblings that sampled one thought, for credit_option's learner.

    The shared turns become a copied prefix (forced), which excludes them from the
    returns. The run that began the flipped turn earlier is moved to the later
    start and loses what it did after the budget: the later one had no such time.
    The copies weigh the drawn thought for those that were not drawn.
    """
    turn, out = a['forced'] + action['turn'], []
    start = max(row['turns'][turn]['start_s'] for row in (a, b))
    for row, name, s in ((a, 'base', sign), (b, 'flip', -sign)):
        later = start - row['turns'][turn]['start_s']
        turns = [t | dict(start_s=t['start_s'] + later) for t in row['turns'][turn:]]
        end = row['elapsed_s'] + later
        if later:
            for t, done in zip(turns, [n['start_s'] for n in turns[1:]] + [end]):
                if done > row['budget_s']:
                    t['checks'] = None
        out.append(row | dict(
            root=f"{a['root']}#{slot}", rollout=name, forced=turn, turns=row['turns'][:turn] + turns, elapsed_s=end,
            delivered=row['delivered'] and end <= row['budget_s'],
            options=[dict(turn=0, opening=action['opening'], sign=s, after=1, x=action['x'])] * copies))
    return out


def settle(data, key, slot):
    """(status, rows for the learner, numbers for the report) of one planned pair."""
    run, sign, flips = base_run(data, key), base_sign(data.plan, key), data.plan['flips']
    if run is None:
        return 'missing', [], dict(reason='no base run')
    a, ca, usable = run
    chosen = targets(data.plan, key, usable)
    if slot >= len(chosen):
        # Fewer thoughts than flips: an empty slot keeps the average of a root
        # with n thoughts at n/flips times the sum of its drawn ones.
        empty = [a | dict(root=f"{a['root']}#{slot}", rollout=name, options=[]) for name in ('base', 'flip')]
        return 'no thoughts', empty, dict(actions=len(usable))
    action = chosen[slot]
    known = [f for f in data.flips if (f['root'], f['slot']) == (key, slot)]
    need(len(known) == 1 and known[0]['opening'] == action['opening'], f'{key}: run flip again')
    runs, reasons = [r for r in data.rows if r['policy'] == known[0]['policy']], []
    for i, b in enumerate(runs):
        need(f"{b['project']}/{b['root']}" == key, f'{label(b)}: ran a flip policy of {key}')
        need(a.get('exogenous') and a.get('grader'), f'{label(a)}: missing exogenous or grader')
        for k in PAIRED:
            need(a.get(k) == b.get(k), f'{label(b)}: another {k} than its base run')
        cb, reason = captured(data, b), difference(a, b, action)
        if reason:
            reasons.append(reason)
            continue
        need(i + 1 == len(runs), f'{key}: ran again after a valid pair')
        verify(a, ca, b, cb, action, sign)
        policy = (data.study / f"{b['policy']}.option").read_bytes()
        need(credit.sha(policy) == b['policy'], f'{label(b)}: policy file changed')
        nearest = check(label(b), policy, data.plan['strength'], salt_of(data.plan, key), sign, cb['actions'],
                        ca['actions'].index(action))
        turn = a['forced'] + action['turn']
        prefix = [row['turns'][turn]['start_s'] for row in (a, b)]
        same = list(credit.sampled(a)) == list(credit.sampled(b))
        if same:
            need(progress(a) == progress(b) and a['durable'] == b['durable'], f'{label(b)}: equal IDs were graded differently')
            b = a       # only the clock can differ
        pair = arms(a, b, action | dict(x=values(action)), sign, max(len(usable), flips), slot)
        outcome, speed = (sign * credit.advantages(pair, w)[0][0] for w in (OUTCOME, SPEED))
        won = [row['delivered'] and row['durable'] for row in pair]        # with equal time left
        return 'pair', pair, dict(actions=len(usable), turn=action['turn'], sign=sign, won=won, outcome=outcome, speed=speed,
                                  prefix_s=prefix, identical=same, nearest=nearest, earlier_attempts=reasons)
    return ('prefix', [], dict(reason=reasons)) if reasons else ('missing', [], dict(reason='no flip run'))


# ---- learner -----------------------------------------------------------------

def learn(rows):
    """(Logit, matched constant, report): credit_option's learner on paired rows.

    credit_option.fit is not used: its per-action null redraws the two opposite
    signs of a pair independently, which would be too optimistic.
    """
    items = option.pushes(rows)
    need(any(push for *_, push in items), 'no pair differs in outcome or time')
    logit, stats = option.policies_from(rows)['joint']
    constant, spread = option.matched(rows, logit)
    test = option.project_test(rows)
    primary = test and test['outcome']['within']
    return logit, constant, dict(
        projects=len({r['project'] for r in rows}), weights=credit.WEIGHTS, executed=stats | spread | dict(constant=constant),
        conditioning=option.conditioning(rows), project_test=test,
        supported=bool(primary and primary['value'] > 0 and primary['p'] <= 0.05))


# ---- commands ----------------------------------------------------------------

def plan_command(args):
    need(len(set(args.roots)) == len(args.roots) and all(len(k.split('/')) == 2 and all(k.split('/')) for k in args.roots),
         'roots are distinct PROJECT/ROOT names')
    need(0 < args.strength <= 1 and 1 <= args.flips <= 16, 'need 0 < strength <= 1 and 1..16 flips')
    out = Path(args.out)
    out.mkdir(mode=0o700, exist_ok=True)
    need(not (out / 'plan.json').exists(), 'this study has a plan: a second draw would be a choice')
    strength, = struct.unpack('<f', struct.pack('<f', args.strength))      # as the policy file holds it
    plan = dict(nonce=os.urandom(16).hex(), strength=strength, flips=args.flips, roots=args.roots)
    for key in args.roots:
        data = base_policy(strength, salt_of(plan, key), base_sign(plan, key))
        credit.save(out / f'{credit.sha(data)}.option', data)
        credit.tell('base', root=key, sign=base_sign(plan, key), policy=credit.sha(data))
    data = credit.canonical(plan)
    credit.save(out / 'plan.json', data)
    credit.tell('done', command='plan', sha256=credit.sha(data), roots=len(args.roots),
                most_runs=len(args.roots) * (1 + args.flips))


def capture_command(args):
    """credit_option's GO replay. Its own command needs two siblings per root."""
    rows, ids = credit.load_rollouts(args.rollouts, 'train'), credit.controls(args.model)
    identity = dict(engine=credit.sha(Path(args.engine).read_bytes()), steer=credit.sha(Path(args.steer).read_bytes()))
    done = {c['label']: c for c in credit.read_lines(args.captures)} if os.path.exists(args.captures) else {}
    need(all(c['identity'] == identity for c in done.values()), 'existing captures use another engine or axis')
    pending = []
    for row in rows:
        row.update(credit.tags(row))
        if label(row) in done:
            need(done[label(row)]['tokens'] == row['tokens'], f'{label(row)}: IDs changed since the capture')
            continue
        need(len(row['policy']) == 64 and not set(row['policy']) - set('0123456789abcdef'), 'policy is not a SHA-256')
        data = (Path(args.policies) / f"{row['policy']}.option").read_bytes()
        need(credit.sha(data) == row['policy'], f'{label(row)}: policy file changed')
        pending.append((row, data, list(option.actions(row, ids))))     # refuse bad data before loading a model
    if pending:
        with credit.Native(args) as native:
            for row, data, turns in pending:
                (_, salt, logit), found = option.read_policy(data), []
                native.install(data)
                for turn, (prompt, output, expected) in enumerate(turns):
                    native.prompt(prompt)
                    reply = native.call('GO ' + ' '.join(map(str, output)), ('O',))
                    n, late, count = map(int, reply[1:4])
                    need(n == len(output) and late == len(credit.steered(prompt, output, ids)), 'short or misplaced replay')
                    need(count == len(expected) and len(reply) == 4 + 3 * count, 'native and IDs disagree on the thoughts')
                    for opening, at, sign, x in zip(expected, reply[4::3], reply[5::3], reply[6::3]):
                        need(len(x) == 8 * WIDTH, 'short option input')
                        o = dict(turn=turn, opening=opening, sign=int(sign), x=x,
                                 after=len(prompt) + len(output) - opening - FIRST)
                        need((int(at), int(sign)) == (opening, option.sign(salt, opening, option.score(logit, values(o)))),
                             'native and policy disagree on a sign')
                        found.append(o)
                state = native.state()
                need(state == row['live_dj'], f'{label(row)}: replay differs from live D/J')
                done[label(row)] = dict(label=label(row), tokens=row['tokens'], identity=identity, state=state,
                                        turns=len(turns), actions=found)
                credit.save(args.captures, b''.join(credit.canonical(c) + b'\n' for c in done.values()))
                credit.tell('progress', command='capture', rollout=label(row), actions=len(found))
    credit.tell('done', command='capture', rollouts=len(done), captured_now=len(pending))


def flip_command(args):
    data, gain, flips = load(args), shortcut_gain(args.model), []
    for key in data.plan['roots']:
        run = base_run(data, key)
        if run is None:
            credit.tell('flip', root=key, waiting='no base run')
            continue
        _, capture, usable = run
        sign, salt = base_sign(data.plan, key), salt_of(data.plan, key)
        chosen = targets(data.plan, key, usable)
        if not chosen:
            credit.tell('flip', root=key, actions=0)
        for slot, action in enumerate(chosen):
            policy = flip_policy(data.plan['strength'], salt, sign, values(action), gain)
            nearest = check(key, policy, data.plan['strength'], salt, sign, capture['actions'], capture['actions'].index(action))
            sha = credit.sha(policy)
            credit.save(Path(args.study) / f'{sha}.option', policy)
            flips.append(dict(root=key, slot=slot, opening=action['opening'], policy=sha))
            credit.tell('flip', root=key, slot=slot, turn=action['turn'], actions=len(usable), nearest=nearest, policy=sha)
    credit.save(Path(args.study) / 'flips.json', credit.canonical(flips))
    credit.tell('done', command='flip', runs=len(flips))


def audit_command(args):
    data, counts = load(args), Counter()
    check_planned(data)
    for key in data.plan['roots']:
        for slot in range(data.plan['flips']):
            try:
                status, _, detail = settle(data, key, slot)
            except SystemExit as error:
                status, detail = 'broken', dict(reason=str(error))
            counts[status] += 1
            credit.tell('audit', root=key, slot=slot, status=status, **detail)
    credit.tell('done', command='audit', fit_ready=not (counts['missing'] or counts['broken']), pairs=dict(counts))


def fit_command(args):
    data, rows, counts, pairs = load(args), [], Counter(), []
    check_planned(data)
    for key in data.plan['roots']:
        for slot in range(data.plan['flips']):
            status, found, detail = settle(data, key, slot)
            need(status != 'missing', f"{key} slot {slot}: {detail.get('reason')}; every planned pair must be accounted for")
            counts[status] += 1
            rows += found
            pairs.append(dict(root=key, slot=slot, status=status, **detail))
    logit, constant, report = learn(rows)
    report.update(status=dict(counts), pairs=pairs, plan_sha256=credit.sha((Path(args.study) / 'plan.json').read_bytes()),
                  captures_sha256=credit.sha(Path(args.captures).read_bytes()),
                  rollouts_sha256=credit.sha(Path(args.rollouts).read_bytes()),     # the grades that were used
                  identity=next(iter(data.captures.values()))['identity'])
    credit.save(args.out, credit.canonical(dict(
        policy='P(+1)=sigmoid(clamp(offset+v.x,-limit,limit)) once per thought at age 65; lab only',
        strength=data.plan['strength'], offset=logit.offset, limit=logit.limit, v=list(logit.v), constant=constant,
        report=report)))
    credit.tell('done', command='fit', **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('roots', nargs='+', metavar='PROJECT/ROOT')
    p.add_argument('--out', required=True)
    p.add_argument('--strength', type=float, required=True)
    p.add_argument('--flips', type=int, default=2, help='flip runs per base run')
    for name, keys in (('capture', ('rollouts', 'captures', 'model', 'policies', 'engine', 'steer')),
                       ('flip', ('study', 'rollouts', 'captures', 'model')),
                       ('audit', ('study', 'rollouts', 'captures')),
                       ('fit', ('study', 'rollouts', 'captures', 'out'))):
        p = sub.add_parser(name)
        for key in keys:
            p.add_argument('--' + key, required=True)
    args = parser.parse_args()
    globals()[args.command + '_command'](args)


if __name__ == '__main__':
    main()
