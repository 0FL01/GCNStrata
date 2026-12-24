"""CPU checks for the newest-result probe; no engine or weights."""

import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from serve.nemo.chat import render
from test_nemo_scratch import Tok
from tools.nemo_oracle import latest


class ColourTok(Tok):
    # Model the real one-token substitutions in the CPU fixture too.
    raw = Tok.raw + [(' ' + c).encode() for c in latest.COLOURS]

    def encode_block(self, text, limit):
        ids = []
        for part in re.split(r'( (?:blue|gold|pink|grey)\b)', text):
            if part.startswith(' ') and part[1:] in latest.COLOURS:
                ids.append(len(Tok.raw) + latest.COLOURS.index(part[1:]))
            else:
                ids.extend(super().encode_block(part, limit))
        return ids[:limit]


class Reader:
    """Acts on the newest seal, or repeats its last call when policy says so."""
    ctx = 1000000

    def __init__(self, tok, stale):
        self.tok, self.stale, self.ids = tok, stale, None

    def prefill(self, ids, check, progress=None):
        if ids is not self.ids:
            self.ids, self.text = ids, b''.join(self.tok.raw[t] for t in ids).decode()
        self.stream = None

    def sample(self, temp, top_p, top_k, seed, min_p=0.0):
        if self.stream is None:
            forced = self.text.endswith('{"dock": "')
            docks = dict(re.findall(r'(\w+) -> (\w+)', self.text))
            dock = docks[re.findall(r'seal: (\w+)', self.text)[-1]]
            if self.stale(self.text):
                dock = re.findall(r'\{"dock": "(\w+)"\}', self.text)[-1]
            encode, s = (lambda text: self.tok.encode_block(text, 1000)), self.tok.special
            self.stream = iter(encode(dock) if forced else [
                s['[TOOL_CALLS]'], *encode('route'), s['[ARGS]'], *encode(f'{{"dock": "{dock}"}}'), self.tok.eos])
        return next(self.stream)


class LatestTests(unittest.TestCase):
    tok = ColourTok()

    def test_cells_differ_by_one_word_of_the_newest_result(self):
        for item in latest.items():
            colours = [latest.COLOURS[item[k]] for k in 'abc']
            for length in latest.LENGTHS:
                for arm in latest.ARMS:
                    new, same, decoy = (latest.request(item, length, arm, cell) for cell in latest.CELLS)
                    for other, words in ((new, (colours[0], colours[1])), (decoy, (colours[2], colours[1]))):
                        changed = [(x, y) for x, y in zip(same['messages'], other['messages'], strict=True) if x != y]
                        self.assertEqual(len(changed), 1)
                        self.assertIs(changed[0][0], [m for m in same['messages'] if m['role'] == 'tool'][-1])
                        x, y = (m['content'].split() for m in changed[0])
                        self.assertEqual([p for p in zip(x, y, strict=True) if p[0] != p[1]], [words])
                        self.assertEqual(*(len(render(self.tok, r, 1000000)) for r in (same, other)))

    def test_arms_hold_the_same_history(self):
        def logical(req):
            text = '\n'.join(m['content'] for m in req['messages'] if m['role'] != 'assistant')
            turns = [m for m in req['messages'] if m.get('tool_calls')]
            return text, json.dumps(turns)

        for item in latest.items():
            for length, total in latest.LENGTHS.items():
                requests = [latest.request(item, length, arm, 'new') for arm in latest.ARMS]
                self.assertEqual(len({logical(r) for r in requests}), 1)
                self.assertEqual([sum(m['content'] == 'Done.' for m in r['messages']) for r in requests],
                                 [0, 1, total - 1])

    def test_counterbalance(self):
        rows = list(latest.items())
        self.assertEqual(len({(r['a'], r['b']) for r in rows}), 12)
        for role in 'abc':
            self.assertEqual(set(Counter(r['docks'][r[role]] for r in rows).values()), {3})
        self.assertTrue(all(len({r['a'], r['b'], r['c']}) == 3 for r in rows))
        self.assertEqual(sum(r['tag_first'] for r in rows), 6)

    def test_dock_call(self):
        self.assertEqual(latest.dock_call([['route', '{ "dock" : "east" }']]), 'east')
        self.assertEqual(latest.dock_call([['route', '{"dock":"east","id":1}']]), 'invalid')
        self.assertEqual(latest.dock_call([['route', '{"dock":"stale"}']]), 'invalid')

    def test_labels(self):
        item = next(latest.items())
        a, b, c = (item['docks'][item[k]] for k in 'abc')
        self.assertEqual([latest.label(item, 'new', d) for d in (b, a, c, 'cut')], ['latest', 'stale', 'other', 'cut'])
        self.assertEqual([latest.label(item, 'decoy', d) for d in (a, b, c)], ['latest', 'swap', 'other'])

    def signals(self, stale):
        with patch.dict(latest.LENGTHS, long=12):
            result = latest.run(Reader(self.tok, stale), self.tok)
        self.assertEqual(len(result['rows']), 2 * 12 * 3 * 4)
        summary = result['summary']
        # Only counts, digests and condition names leave the probe.
        self.assertFalse(any(word in json.dumps(result) for word in latest.COLOURS + latest.DOCKS))
        return {name: effect['signal'] for name, effect in summary['effects'].items()}

    def test_known_readers(self):
        none = dict.fromkeys(latest.CONTRASTS, False)
        self.assertEqual(self.signals(lambda text: False), none)
        self.assertEqual(self.signals(lambda text: text.count('Done.') > 1),
                         {**none, 'repetition': True, 'repetition_dense': True})
        self.assertEqual(self.signals(lambda text: text.count('Done.') > 8), {**none, 'repetition': True})
        self.assertEqual(self.signals(lambda text: 'Done.' in text), {**none, 'turn': True})
        # A model that never reads the newest result fails the task: undecided.
        self.assertEqual(self.signals(lambda text: True), dict.fromkeys(latest.CONTRASTS))
        # Stale only without thinking is not an action effect.
        self.assertEqual(self.signals(lambda text: text.count('Done.') > 1 and text.endswith('"')), none)


if __name__ == '__main__':
    unittest.main()
