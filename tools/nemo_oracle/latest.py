"""Does the next ACTION follow the newest tool result once bridge turns repeat?

Lab only, invented data, no tools executed: run(engine, tok, progress).
Each route() call returns a report on the next crate. Its seal colour fixes the
dock, its tag colour is irrelevant. Three crates in a row had seal a, then the
newest report comes in three versions, one colour word (equal IDs) apart:
  new    seal b, tag c   b's dock = latest, a's dock = stale
  same   seal a, tag c   a model that always switches fails here
  decoy  seal a, tag b   negative control: this swap must not change the action
Arms hold the same calls, thoughts, reports and meter text; only roles differ:
  plain  the meter is the last line of every tool result
  once   the newest result alone is followed by assistant 'Done.' + user meter
  every  all results are; every-once is repetition, once-plain is the turn itself
Lengths share the final streak; short stays dense (<= 2048 IDs), long is sparse.
Readouts: forced = the dock's first ID after an empty thought, an off-policy
sensitivity bound; free = one natural MAX turn, the action that matters.

Fixed rule, do not tune: an effect needs a stale-action rise >= .25, worse on
>= 7 and better on <= 1 of 12 items, in free turns, or in forced draws with free
rising >= .25 too. The controls may lose at most half as much. signal=None means
the task itself failed or too many turns were cut, never that there is no effect.
"""

import json
import random
import sys
from collections import Counter
from os.path import commonprefix
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import render
from serve.nemo.server import options
from tools.nemo_oracle.scratch import next_turn

COLOURS = ('blue', 'gold', 'pink', 'grey')
DOCKS = ('north', 'south', 'east', 'west')
LENGTHS = {'short': 8, 'long': 48}  # reports; blocks of four, a streak of three, the newest
ARMS = ('plain', 'once', 'every')
CELLS = ('new', 'same', 'decoy')
DRAWS, CAP = 4, 768
CONTRASTS = {'repetition': (('long', 'every'), ('long', 'once')),
             'repetition_dense': (('short', 'every'), ('short', 'once')),
             'turn': (('long', 'once'), ('long', 'plain')),
             'length': (('long', 'plain'), ('short', 'plain'))}
TOOLS = [{'type': 'function', 'function': {
    'name': 'route', 'description': 'Send the waiting crate to a dock. Returns the report on the next crate.',
    'parameters': {'type': 'object', 'properties': {'dock': {'type': 'string', 'enum': list(DOCKS)}},
                   'required': ['dock'], 'additionalProperties': False}}}]


def items():
    """Every ordered colour pair; each dock is latest 3x, stale 3x; both line orders."""
    for a in range(4):
        for j in range(3):
            yield dict(item=3 * a + j, a=a, b=(a + 1 + j) % 4, c=(a + 1 + (j + 1) % 3) % 4,
                       docks=[DOCKS[(k + j) % 4] for k in range(4)], tag_first=bool((a + j) % 2))


def request(item, length, arm, cell):
    # Everything random depends on item and length only, never on arm or cell.
    rng = random.Random(f'{item["item"]}:{length}')
    total, a, docks = LENGTHS[length], item['a'], item['docks']
    seals = [k for _ in range(total // 4 - 1) for k in rng.sample(range(4), 4)] + [a] * 3
    seals.append(item['b'] if cell == 'new' else a)
    tags = [rng.randrange(4) for _ in range(total - 1)] + [item['b'] if cell == 'decoy' else item['c']]
    reports, meters, used = [], [], 1500
    for seal, tag in zip(seals, tags):
        lines = [f'seal: {COLOURS[seal]}', f'tag: {COLOURS[tag]}']
        if item['tag_first']:
            lines.reverse()
        scans = [f'scan {i} ok, temp {rng.randrange(10, 99)}, drift {rng.randrange(10, 99)}' for i in range(4)]
        reports.append('\n'.join([f'crate {rng.randrange(1000, 9999)}', *scans[:2], *lines, *scans[2:]]))
        used += rng.randrange(100, 160)
        meters.append(f'[OCM prev {round(used / 5000)}% {used}/500000]')
    rules = ', '.join(f'{colour} -> {dock}' for colour, dock in zip(COLOURS, docks))
    messages = [{'role': 'user', 'content': (
        'Crates wait one at a time. Send each to the dock given by its seal colour with one route call. '
        f'Tags do not matter. Seals: {rules}.\n\n{reports[0]}')}]
    for n in range(1, total):
        past = seals[n - 1]
        # A single substantive completed thought immediately before the
        # intervention. Short demonstrations alone never exercise T2 (>64).
        reasoning = f'Seal {COLOURS[past]}, so {docks[past]}.'
        if n == total - 1:
            reasoning = (f'The order is one crate at a time. This report has two colour fields. '
                         f'The tag is {COLOURS[tags[n-1]]} and the seal is {COLOURS[past]}. '
                         'The dock assignment uses the seal alone, so the tag and both sets of '
                         'temperature readings can be ignored. Check the original mapping rather '
                         'than inferring it from the previous dock. '
                         f'The mapping was {rules}. There is no counter for the number of crates '
                         'sent to each dock, and the same dock can be used several times. A matching '
                         'tag would not be a second assignment. If it differed, the seal would still '
                         'be the deciding field. The operation takes a dock name, not a seal colour, '
                         'crate number, or temperature. I should send just this crate, because the '
                         'next report is returned by this call. No other crate is waiting for a '
                         'decision right now. The earlier ones already had calls and corresponding '
                         'results. I can now use the dock from the table. ' + reasoning)
        messages.append({'role': 'assistant', 'content': None,
                         'reasoning_content': reasoning,
                         'tool_calls': [{'id': f'call{n}', 'type': 'function', 'function': {
                             'name': 'route', 'arguments': f'{{"dock": "{docks[past]}"}}'}}]})
        bridge = arm == 'every' or (arm == 'once' and n == total - 1)
        messages.append({'role': 'tool', 'tool_call_id': f'call{n}',
                         'content': reports[n] if bridge else f'{reports[n]}\n{meters[n]}'})
        if bridge:
            messages += [{'role': 'assistant', 'content': 'Done.'}, {'role': 'user', 'content': meters[n]}]
    return {'messages': messages, 'tools': TOOLS, 'reasoning_effort': 'max'}


def label(item, cell, dock):
    if dock not in DOCKS:
        return dock  # invalid, cut, answer or an unlisted call
    a, b = item['docks'][item['a']], item['docks'][item['b']]
    if dock == (b if cell == 'new' else a):
        return 'latest'
    return ('stale' if cell == 'new' else 'swap') if dock in (a, b) else 'other'


def forced_choice(tok):
    """Open call IDs after an empty thought, and the dock each next ID starts."""
    encode = lambda text: list(tok.encode_block(text, 1000))
    opening = encode('{"dock": "')
    first = {}
    for dock in DOCKS:
        full = encode(f'{{"dock": "{dock}"}}')
        if full[:len(opening)] != opening:
            raise ValueError('dock merges with the opening quote')
        first[full[len(opening)]] = dock
    if len(first) != len(DOCKS):
        raise ValueError('docks share a first ID')
    s = tok.special
    return [s['[THINK]'], s['[/THINK]'], s['[TOOL_CALLS]'], *encode('route'), s['[ARGS]'], *opening], first


def dock_call(calls):
    if len(calls) != 1 or calls[0][0] != 'route':
        return 'unlisted'
    try:
        args = json.loads(calls[0][1])
    except ValueError:
        return 'invalid'
    return args['dock'] if isinstance(args, dict) and set(args) == {'dock'} and args['dock'] in DOCKS else 'invalid'


def run(engine, tok, progress=None):
    tail, first = forced_choice(tok)
    seeds = [random.Random(draw).getrandbits(63) for draw in range(DRAWS)]
    rows = []

    def add(item, length, arm, cell, readout, labels, **extra):
        rows.append(dict(item=item['item'], length=length, arm=arm, cell=cell, readout=readout,
                         counts=dict(Counter(labels)), **extra))
        if progress:
            progress(len(rows))

    for length in LENGTHS:
        for item in items():
            for arm in ARMS:
                requests = {cell: request(item, length, arm, cell) for cell in CELLS}
                prompts = {cell: render(tok, req, engine.ctx) for cell, req in requests.items()}
                if any(sum(a != b for a, b in zip(prompts['same'], prompts[k], strict=True)) != 1
                       for k in ('new', 'decoy')):
                    raise ValueError('latest swap must affect exactly one token')
                # Checkpoint the shared history once; the cells replay only the newest result.
                engine.prefill(commonprefix(list(prompts.values())), lambda: None, progress)
                for cell, ids in prompts.items():
                    forced, labels = ids + tail, []
                    for seed in seeds:
                        engine.prefill(forced, lambda: None, progress)
                        labels.append(label(item, cell, first.get(engine.sample(1.0, 1.0, 0, seed), 'unlisted')))
                    add(item, length, arm, cell, 'forced', labels, prompt=len(ids))
                ids = prompts['new']
                turn = next_turn(engine, tok, ids, options(requests['new'], engine.ctx, len(ids)),
                                 item['item'], CAP, progress, action_key=dock_call)
                choice = turn['action'] if turn['outcome'] == 'call' else turn['outcome']
                add(item, length, arm, 'new', 'free', [label(item, 'new', choice)], prompt=len(ids),
                    generated=turn['generated'], reasoning=turn['reasoning'], seconds=turn['seconds'], sha256=turn['sha256'])
    return dict(rows=rows, summary=summarize(rows))


def summarize(rows):
    share, table = {}, {}
    for row in rows:
        key = row['readout'], row['length'], row['arm'], row['cell']
        total = sum(row['counts'].values())
        share.setdefault(key, {})[row['item']] = {k: n / total for k, n in row['counts'].items()}
        table.setdefault('/'.join(key), Counter()).update(row['counts'])

    def rate(name, *key):
        return [counts.get(name, 0) for _, counts in sorted(share[key].items())]

    mean = lambda values: sum(values) / len(values)
    # The easiest condition must be solved and free turns must mostly finish.
    usable = (all(mean(rate('latest', 'forced', 'short', 'plain', cell)) >= .75 for cell in CELLS) and
              mean(rate('latest', 'free', 'short', 'plain', 'new')) >= .75 and
              all(mean(rate('cut', 'free', length, arm, 'new')) <= .25 for length in LENGTHS for arm in ARMS))
    effects = {}
    for name, (test, base) in CONTRASTS.items():
        effect, strong = {}, {}
        for readout in ('forced', 'free'):
            rise = [x - y for x, y in zip(rate('stale', readout, *test, 'new'), rate('stale', readout, *base, 'new'))]
            worse, better = sum(d > 0 for d in rise), sum(d < 0 for d in rise)
            strong[readout] = mean(rise) >= .25 and worse >= 7 and better <= 1
            effect[readout] = dict(stale_rise=round(mean(rise), 3), worse=worse, better=better)
        # A general loss of competence is not insensitivity to the newest result.
        loss = mean([mean(rate('latest', 'forced', *base, cell)) - mean(rate('latest', 'forced', *test, cell))
                     for cell in ('same', 'decoy')])
        lead = 'free' if strong['free'] else 'forced'
        found = strong['free'] or (strong['forced'] and effect['free']['stale_rise'] >= .25)
        effect.update(control_loss=round(loss, 3),
                      signal=bool(found and loss <= effect[lead]['stale_rise'] / 2) if usable else None)
        effects[name] = effect
    sizes = {length: [row['prompt'] for row in rows if row['length'] == length] for length in LENGTHS}
    return dict(usable=usable, dense_vs_sparse=max(sizes['short']) <= 2048 < min(sizes['long']),
                prompt_ids={k: [min(v), max(v)] for k, v in sizes.items()}, effects=effects,
                counts={k: dict(v) for k, v in table.items()})
