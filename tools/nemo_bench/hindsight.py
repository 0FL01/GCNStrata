#!/usr/bin/env python3
"""Learn the NEMO_LOOP=hindsight adapter from the model's own finished sessions, or refuse to.

    audit TAPES.jsonl ENGINE... --out ROWS.jsonl        which turns were detours (state-test lab job)
    fit   ROWS.jsonl --out FILE [--without SESSION]     learn from them; no engine
    check TAPES.jsonl ROWS.jsonl ENGINE... --adapter FILE --session SESSION
                                                        the effect on a session FILE has not seen
    ENGINE is --engine BINARY --model GGUF --steering VECTOR [--ctx N] [--decode-plan mi50]

A tape is {"session": label, "ids": [...]}: the prompt of the last request of a complete t2 session
of this very model, with its reply. Only control IDs are looked at; no text, tool name or outcome.

audit. A turn runs from its [THINK] to EOS, its episode to the next [THINK], results included. An
episode is a detour if everything the model wrote later, turn by turn, is as probable without it:
no later turn may lose more than --peak nats, all of them no more than that or 1% of theirs.
Episodes are tried from the last to the first, each without the detours already found behind it, and
always against the original session. So of two equal checks the second is the detour, never both, and
the session without all of its detours still satisfies the bound. Nothing is sampled. The share of the
IDs in detours is the most that skipping them could save; exit status 1 if it is below 15%.
That is about likelihood only: a check that passed may count although it was sensible to make.

fit. Two questions, both across sessions, never within one:
  read   does the mean residual of the first 32 rows tell detours from needed turns of the same
         session, by a ridge fit on the other sessions? p <= .05 with labels exchanged within
         sessions, and an AUC at least .05 above the position in the session, taken in its better sense.
         The gate opens where at most 10% of the held-out turns above it were needed; these must hold
         20% of the IDs in detours, from half of the sessions.
  write  does the residual of the direct continuation (the next needed turn, put where the detour was)
         differ from the detour's, at equal ages, in the same way in every session? p <= .05 with
         the signs of whole sessions exchanged (six sessions at least), all but one positive.
Otherwise nothing is written. FILE is read, write, bias. Next to it, with the same gate:
  FILE.minus   the opposite step, the control
  FILE.shadow  no step: exactly t2, but L and A show the gate
and FILE.open, the step in every turn, which is for check only.

check. With FILE.shadow and FILE.open on one session: the gate must leave needed turns alone, and the
step must favour the direct continuation over the detour. Neither shows that a session gets shorter.
"""

import argparse
import base64
import hashlib
import json
import math
import os
import random
import struct
import sys
from collections import defaultdict, namedtuple
from contextlib import closing
from operator import mul
from pathlib import Path

WIDTH = 9216
OVERTURE = 32       # loop.hpp
MOST, LEAST = 64, 16  # rows compared behind it
SPANS = 4096        # spans.hpp
SHARE = .01
WORTH = .15
DRAWS = 999

Controls = namedtuple('Controls', 'eos think tools args result request')
# start..stop: the model's rows with EOS; ..end: what followed; pre: rows before the first [ARGS].
Turn = namedtuple('Turn', 'start stop end pre calls answered')


def dot(a, b):
    return sum(map(mul, a, b))


def turns(ids, c):
    """As loop.hpp proceed. The last turn must be a finished answer."""
    if not ids or ids[-1] != c.eos:
        raise ValueError('session does not end with EOS')
    starts, inside = [], False
    for i, token in enumerate(ids):
        if token == c.eos:
            inside = False
        elif token == c.think and not inside:
            inside = True
            starts.append(i)
    if not starts or not starts[0]:
        raise ValueError('no turn with a thought')
    out = []
    for start, end in zip(starts, [*starts[1:], len(ids)]):
        stop = ids.index(c.eos, start) + 1
        own, rest = ids[start:stop], ids[stop:end]
        first = next((t for t in rest if t in (c.result, c.request)), None)
        out.append(Turn(start, stop, end, own.index(c.args) if c.args in own else len(own) - 1, c.tools in own,
                        # An action without a thought behind the results is not part of the episode.
                        first == c.result and c.tools not in rest))
    if out[-1].calls or out[-1].stop != len(ids):
        raise ValueError('session does not end with an answer')
    return out


def compared(a, b=None):
    """Rows behind the overture that both turns have, up to their first [ARGS] or EOS."""
    count = min(MOST, a.pre - OVERTURE, *(() if b is None else (b.pre - OVERTURE,)))
    return count if count >= LEAST else 0


class Reader:
    """Spans (lo, hi, kind) of a prompt, kind 0 nats and 1 the mean residual behind block 21."""

    def __init__(self, engine):
        self.engine = engine
        self.computed = 0

    def ask(self, spans):
        command = 'G' + ''.join(f' {lo} {hi} {kind}' for lo, hi, kind in spans)
        head, *parts = self.engine._round_trip((command + '\n').encode('ascii'), 300).strip().split(' | ')
        if head.split() != ['SPANS', str(len(parts))]:
            raise ValueError('unexpected reply to G')
        return [part.split() for part in parts]

    def reset(self):
        if self.engine._round_trip(b'R\n', 300) != 'OK\n':
            raise ValueError('reset failed')
        self.engine._reset_prompt()

    def read(self, ids, spans):
        if not 0 < len(spans) <= SPANS:
            raise ValueError('unexpected number of spans')
        for again in (False, True):
            if again:  # some of it was reused
                self.reset()
            self.ask(spans)
            self.computed += len(ids) - self.engine.prefill(ids, lambda: None)
            parts = self.ask(())
            if len(parts) != len(spans):
                raise ValueError('unexpected reply to G')
            if all((int(p[0]), int(p[1])) == (lo, hi - lo) for p, (lo, hi, _) in zip(parts, spans)):
                break
        else:
            raise ValueError('incomplete spans')
        out = []
        for part, (_, _, kind) in zip(parts, spans):
            values = [float(v) for v in part[3:]]
            if len(values) != (WIDTH if kind else 0) or not all(map(math.isfinite, values)):
                raise ValueError('unexpected residual')
            out.append(values if kind else int(part[2]) / 1000)
        return out

    def gates(self):
        """Position of each turn read since the last prompt -> reading, gate."""
        head, *parts = self.engine._round_trip(b'A\n', 300).strip().split(' | ')
        if head.split() != ['HINDSIGHT', str(len(parts))]:
            raise ValueError('unexpected reply to A')
        fields = (list(map(int, part.split())) for part in parts)
        return {start: (reading / 1e6, gate / 1e6) for start, _, _, reading, gate in fields}


def pack(values):
    """Little-endian FP32, as the engine reads it; a value out of range raises."""
    return struct.pack(f'<{len(values)}f', *values)


def unpack(text):
    data = base64.b64decode(text, validate=True)
    if len(data) != 4 * WIDTH:
        raise ValueError('unexpected residual size')
    values = struct.unpack(f'<{WIDTH}f', data)
    if not all(map(math.isfinite, values)):
        raise ValueError('nonfinite residual')
    return values


def audit(reader, ids, all_turns, peak):
    """Per turn, in order: is it a detour (None: not a question), and the nats that later text loses."""
    full = reader.read(ids, [(t.start, t.stop, 0) for t in all_turns])
    kept, verdicts = [], [(None, None, None)] * len(all_turns)
    for j in range(len(all_turns) - 1, -1, -1):
        turn = all_turns[j]
        if kept and turn.calls and turn.answered:
            shorter, spans = ids[:turn.start], []
            for k in kept:
                later = all_turns[k]
                spans.append((len(shorter), len(shorter) + later.stop - later.start, 0))
                shorter = shorter + ids[later.start:later.end]
            lost = [a - full[k] for a, k in zip(reader.read(shorter, spans), kept)]
            worst, total = max(lost), sum(lost)
            detour = worst <= peak and total <= max(peak, SHARE * sum(full[k] for k in kept))
            verdicts[j] = detour, worst, total
            if detour:
                continue
        kept.insert(0, j)
    return verdicts, kept


def measure(reader, ids, all_turns, verdicts, kept):
    """The residuals that fit needs: (first, step, rows, next needed turn) per turn, None if too short."""
    out = []
    for j, turn in enumerate(all_turns):
        first = step = follows = None
        count = 0
        if verdicts[j][0] is not None and turn.pre >= OVERTURE:
            spans = [(turn.start, turn.start + OVERTURE, 1)]
            if verdicts[j][0]:
                follows = next(k for k in kept if k > j)
                count = compared(turn, all_turns[follows])
            behind = turn.start + OVERTURE, turn.start + OVERTURE + count, 1
            if count:
                spans.append(behind)
            first, *rest = reader.read(ids[:spans[-1][1]], spans)
            if count:
                direct = all_turns[follows].start
                other, = reader.read(ids[:turn.start] + ids[direct:direct + OVERTURE + count], [behind])
                step = [a - b for a, b in zip(other, rest[0])]
        out.append((first, step, count, follows))
    return out


def bound(rows):
    """What the detours hold: IDs written and brought in, and turns, as shares of all."""
    def share(key):
        return sum(key(r) for r in rows if r['detour']) / max(1, sum(map(key, rows)))
    return dict(turns=len(rows), judged=sum(r['detour'] is not None for r in rows), detours=sum(bool(r['detour']) for r in rows),
                turn_share=share(lambda r: 1), written_share=share(lambda r: r['written']),
                brought_share=share(lambda r: r['brought']))


def load_tapes(lines):
    tapes = {}
    for line in lines:
        if line.strip():
            row = json.loads(line)
            name, ids = row['session'], row['ids']
            if type(name) is not str or name in tapes or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError('expected distinct sessions with token IDs')
            tapes[name] = ids
    if not tapes:
        raise ValueError('no session')
    return tapes


def load_rows(lines):
    rows = []
    for line in lines:
        if line.strip():
            row = json.loads(line)
            for key in ('first', 'step'):
                if row[key] is not None:
                    row[key] = unpack(row[key])
            if type(row['session']) is not str or row['detour'] not in (True, False, None) or row['written'] < 1:
                raise ValueError('unexpected row')
            rows.append(row)
    return rows


def factor(matrix):
    """Cholesky, lower."""
    low = []
    for i, line in enumerate(matrix):
        row = []
        for j in range(i):
            row.append((line[j] - dot(row, low[j])) / low[j][j])  # row is shorter: stops at j
        rest = line[i] - dot(row, row)
        if not rest > 0:
            raise ValueError('singular fit')
        low.append([*row, math.sqrt(rest)])
    return low


def solve(low, b):
    x = []
    for line, value in zip(low, b):
        x.append((value - dot(line, x)) / line[-1])
    for i in range(len(x) - 1, -1, -1):
        x[i] = (x[i] - sum(low[k][i] * x[k] for k in range(i + 1, len(x)))) / low[i][i]
    return x


def ridge(gram, train):
    """The penalty is the mean variance over the training turns; nothing is tuned."""
    count = len(train)
    mean = [sum(gram[i][j] for j in train) / count for i in range(len(gram))]
    grand = sum(mean[i] for i in train) / count
    kernel = [[gram[i][j] - mean[i] - mean[j] + grand for j in train] for i in train]
    penalty = sum(kernel[i][i] for i in range(count)) / count
    if not penalty > 0:
        raise ValueError('equal residuals')
    for i in range(count):
        kernel[i][i] += penalty
    return factor(kernel), mean, grand


def smoother(gram, sessions):
    """guess = S y: each turn from the other sessions alone."""
    out = [None] * len(gram)
    for name in sorted(set(sessions)):
        train = [i for i, s in enumerate(sessions) if s != name]
        low, mean, grand = ridge(gram, train)
        for i, s in enumerate(sessions):
            if s == name:
                x = solve(low, [gram[i][j] - mean[i] - mean[j] + grand for j in train])
                rest = (1 - sum(x)) / len(train)  # the mean label of the training turns
                out[i] = [0.] * len(gram)
                for j, value in zip(train, x):
                    out[i][j] = value + rest
    return out


def auc(guess, labels, groups):
    """Detours above needed turns of the same session, ties one half."""
    won = pairs = 0
    for index in groups:
        high, low = ([guess[i] for i in index if labels[i] == v] for v in (1, 0))
        pairs += len(high) * len(low)
        won += sum((a > b) + .5 * (a == b) for a in high for b in low)
    return won / pairs if pairs else .5


def opening(guess, labels):
    """The lowest cut with at most 10% needed turns above it, and the level of a full step."""
    order = sorted(range(len(guess)), key=lambda i: -guess[i])
    best, needed = None, 0
    for n, i in enumerate(order, 1):
        needed += not labels[i]
        below = guess[order[n]] if n < len(order) else None
        if below is None or below == guess[i] or needed > .1 * n:
            continue
        best = (guess[i] + below) / 2, guess[order[(n - 1) // 2]], order[:n]
    return best


def signs(steps):
    """One-sided p that sessions agree: the sum of products between them, signs exchanged."""
    gram = [[dot(a, b) for b in steps] for a in steps]
    count = len(steps)

    def score(flips):
        return sum(flips[i] * flips[j] * gram[i][j] for i in range(count) for j in range(i))
    observed = score([1] * count) - 1e-9
    if count <= 12:  # a common sign changes nothing
        every = [score([1, *(1 - 2 * (bits >> k & 1) for k in range(count - 1))]) for bits in range(1 << count - 1)]
        return sum(s >= observed for s in every) / len(every), gram
    rng = random.Random(0)
    above = sum(score([rng.choice((1, -1)) for _ in range(count)]) >= observed for _ in range(DRAWS))
    return (1 + above) / (1 + DRAWS), gram


def fit(rows):
    """Report, and read + write + [bias] if everything holds."""
    report = dict(bound=bound(rows))
    known = [r for r in rows if r['detour'] is not None and r['first'] is not None]
    labels = [int(r['detour']) for r in known]
    sessions = [r['session'] for r in known]
    names = sorted(set(sessions))
    stepped = defaultdict(list)
    for r in known:
        if r['step'] is not None:
            stepped[r['session']].append(r['step'])
    report.update(sessions=len(names), sessions_with_steps=len(stepped), turns=len(known), detours=sum(labels), passed=False)
    if len(stepped) < 6 or len(set(labels)) < 2:
        return report | dict(reason='too few sessions'), None

    base = [sum(column) / len(known) for column in zip(*(r['first'] for r in known))]
    shift = [[a - b for a, b in zip(r['first'], base)] for r in known]
    gram = [[0.] * len(known) for _ in known]
    for i, a in enumerate(shift):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = dot(a, shift[j])
    smooth = smoother(gram, sessions)
    groups = [[i for i, s in enumerate(sessions) if s == name] for name in names]
    guess = [dot(line, labels) for line in smooth]
    score = auc(guess, labels, groups)
    place = auc([r['turn'] for r in known], labels, groups)
    rng, above = random.Random(0), 0
    for _ in range(DRAWS):
        mixed = labels[:]
        for index in groups:
            for i, value in zip(index, rng.sample([labels[i] for i in index], len(index))):
                mixed[i] = value
        above += auc([dot(line, mixed) for line in smooth], mixed, groups) >= score - 1e-12
    report['read'] = read = dict(auc=score, auc_position=max(place, 1 - place), p=(1 + above) / (1 + DRAWS))
    cut = opening(guess, labels)
    if cut:
        held = [i for i in cut[2] if labels[i]]
        weight = [r['written'] for r in known]
        read.update(opened=len(cut[2]), needed=len(cut[2]) - len(held), opened_sessions=len({sessions[i] for i in held}),
                    recalled=sum(weight[i] for i in held) / sum(w for w, v in zip(weight, labels) if v))

    means = [[sum(column) / len(steps) for column in zip(*steps)] for _, steps in sorted(stepped.items())]
    sizes = [math.sqrt(dot(m, m)) for m in means]
    if not all(sizes):
        return report | dict(reason='empty step'), None
    p, agree = signs([[a / size for a in m] for m, size in zip(means, sizes)])
    positive = sum(sum(line) - line[i] > 0 for i, line in enumerate(agree))
    write = [sum(column) / len(means) for column in zip(*means)]
    report['write'] = dict(p=p, positive_sessions=positive, size=math.sqrt(dot(write, write)),
                           session_sizes=sizes, steps=sum(map(len, stepped.values())))
    report['passed'] = bool(
        report['bound']['written_share'] >= WORTH and read['p'] <= .05 and score >= read['auc_position'] + .05 and
        cut and read['opened'] >= 8 and read['recalled'] >= .2 and 2 * read['opened_sessions'] >= len(names) and
        p <= .05 and positive >= len(means) - 1)
    if not report['passed']:
        return report, None

    low, mean, _ = ridge(gram, range(len(known)))
    level = sum(labels) / len(labels)
    alpha = solve(low, [v - level for v in labels])
    alpha = [a - sum(alpha) / len(alpha) for a in alpha]  # as centred features have it
    vector = [dot(alpha, column) for column in zip(*shift)]
    bias = level - dot(alpha, mean) - dot(vector, base)   # mean: that of the shifts, zero up to rounding
    bottom, top, _ = cut
    scale = top - bottom
    return report, ([a / scale for a in vector], write, (bias - bottom) / scale)


def files(adapter):
    read, write, bias = adapter
    zero = [0.] * WIDTH
    return {'': [*read, *write, bias], '.minus': [*read, *(-a for a in write), bias], '.shadow': [*read, *zero, bias],
            '.open': [*zero, *write, 1.]}


def replay(reader, ids, all_turns, rows):
    """Nats of the first rows behind each overture that a step could reach: the turn's own, and for
    a detour those of the direct continuation in its place. And the gates."""
    def behind(start, count):
        # The step on the first row behind the overture is first seen by the ID after that row.
        return start + OVERTURE + 1, start + OVERTURE + 1 + count, 0
    reader.reset()
    whole = [(r, all_turns[r['turn']]) for r in rows if r['first'] is not None]
    whole = [(r, t, compared(t) if r['follows'] is None else compared(t, all_turns[r['follows']])) for r, t in whole]
    whole = [(r, t, count) for r, t, count in whole if count]
    if not whole:
        raise ValueError('no turn to compare')
    own = reader.read(ids, [behind(t.start, count) for _, t, count in whole])
    gates = reader.gates()
    out = {}
    for (r, t, count), nats in zip(whole, own):
        direct = None
        if r['detour']:
            other, span = all_turns[r['follows']].start, behind(t.start, count)
            direct, = reader.read(ids[:t.start] + ids[other:other + span[1] - t.start], [span])
        out[r['turn']] = dict(detour=r['detour'], own=nats, direct=direct, gate=gates[t.start][1], reading=gates[t.start][0])
    return out


def judge(shadow, opened):
    """The step's gain for the direct continuation, less its gain for the detour, in nats."""
    if shadow.keys() != opened.keys():
        raise ValueError('different turns')
    gains = [(a['direct'] - b['direct']) - (a['own'] - b['own'])
             for a, b in ((shadow[k], opened[k]) for k in sorted(shadow)) if a['detour']]
    needed = [a['gate'] > 0 for a in shadow.values() if not a['detour']]
    detours = [a['gate'] > 0 for a in shadow.values() if a['detour']]
    out = dict(needed=len(needed), needed_opened=sum(needed), detours=len(detours), detours_opened=sum(detours),
               gain_mean=sum(gains) / max(1, len(gains)), gain_positive=sum(g > 0 for g in gains), gains=gains)
    out['passed'] = bool(gains and out['gain_mean'] > 0 and 3 * out['gain_positive'] >= 2 * len(gains) and
                         any(detours) and sum(needed) <= .1 * len(needed))
    return out


def start(args, adapter=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from serve.nemo.engine import Engine
    os.environ.update(NEMO_STATE_TEST='1', NEMO_MTP='1')
    for key in ('NEMO_LOOP', 'NEMO_LOOP_ADAPTER', 'NEMO_LOOP_ADAPTER_SHA256'):
        os.environ.pop(key, None)
    if adapter is not None:
        os.environ.update(NEMO_LOOP='hindsight', NEMO_LOOP_ADAPTER=str(adapter),
                          NEMO_LOOP_ADAPTER_SHA256=hashlib.sha256(adapter.read_bytes()).hexdigest())
    return closing(Engine(args.engine, args.model, args.ctx, profile='t2', steering=args.steering,
                          decode_plan=args.decode_plan))


def controls(model):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from serve.nemo.tekken import Tekken
    tok = Tekken(model)
    return Controls(tok.eos, *(tok.special[f'[{name}]'] for name in ('THINK', 'TOOL_CALLS', 'ARGS', 'TOOL_RESULTS', 'INST')))


def run_audit(args):
    c = controls(args.model)
    tapes = {name: (ids, turns(ids, c)) for name, ids in load_tapes(args.tapes.open(encoding='utf-8')).items()}
    everything = []
    with args.out.open('x', encoding='utf-8') as file, start(args) as engine:
        reader = Reader(engine)
        for name, (ids, all_turns) in tapes.items():
            verdicts, kept = audit(reader, ids, all_turns, args.peak)
            rows = []
            for j, (turn, (detour, worst, total), (first, step, count, follows)) in enumerate(
                    zip(all_turns, verdicts, measure(reader, ids, all_turns, verdicts, kept))):
                rows.append(dict(session=name, turn=j, detour=detour, worst=worst, total=total, follows=follows,
                                 written=turn.stop - turn.start, brought=turn.end - turn.stop, compared=count,
                                 first=first and base64.b64encode(pack(first)).decode(),
                                 step=step and base64.b64encode(pack(step)).decode()))
            for row in rows:
                print(json.dumps(row), file=file, flush=True)
            everything += rows
            print(json.dumps(dict(session=name, **bound(rows), rows_computed=reader.computed)), flush=True)
    total = bound(everything)
    print(json.dumps(dict(total, passed=total['written_share'] >= WORTH)))
    return 0 if total['written_share'] >= WORTH else 1


def run_fit(args):
    outputs = {suffix: Path(f'{args.out}{suffix}') for suffix in ('', '.minus', '.shadow', '.open')}
    if any(path.exists() for path in outputs.values()):
        raise ValueError('output exists')
    with args.rows.open(encoding='utf-8') as file:
        rows = load_rows(file)
    if args.without is not None:  # neither the fit nor the decision sees it
        count = len(rows)
        rows = [r for r in rows if r['session'] != args.without]
        if len(rows) == count:
            raise ValueError('unknown session')
    report, adapter = fit(rows)
    if adapter:
        report.update(without=args.without, files={})
        packed = {outputs[suffix]: pack(values) for suffix, values in files(adapter).items()}
        for path, data in packed.items():
            with path.open('xb') as file:
                file.write(data)
            report['files'][str(path)] = hashlib.sha256(data).hexdigest()
    print(json.dumps(report, indent=1))
    return 0 if adapter else 1


def run_check(args):
    ids = load_tapes(args.tapes.open(encoding='utf-8'))[args.session]
    all_turns = turns(ids, controls(args.model))
    with args.rows.open(encoding='utf-8') as file:
        rows = [r for r in load_rows(file) if r['session'] == args.session]
    if len(rows) != len(all_turns):
        raise ValueError('rows of another tape')
    found = []
    for suffix in ('.shadow', '.open'):
        with start(args, Path(f'{args.adapter}{suffix}')) as engine:
            found.append(replay(Reader(engine), ids, all_turns, rows))
    report = judge(*found)
    print(json.dumps(report, indent=1))
    return 0 if report['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, run, inputs in (('audit', run_audit, ['tapes']), ('fit', run_fit, ['rows']),
                              ('check', run_check, ['tapes', 'rows'])):
        command = commands.add_parser(name)
        command.set_defaults(run=run)
        for value in inputs:
            command.add_argument(value, type=Path)
        if name != 'fit':
            for option in ('--engine', '--model', '--steering'):
                command.add_argument(option, required=True)
            command.add_argument('--ctx', type=int, default=500000)
            command.add_argument('--decode-plan', default='stock')
        if name != 'check':
            command.add_argument('--out', type=Path, required=True)
        if name == 'audit':
            command.add_argument('--peak', type=float, default=8.)
        if name == 'fit':
            command.add_argument('--without')
        if name == 'check':
            command.add_argument('--adapter', type=Path, required=True)
            command.add_argument('--session', required=True)
    args = parser.parse_args()
    return args.run(args)


if __name__ == '__main__':
    sys.exit(main())
