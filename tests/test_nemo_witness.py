"""CPU only: invented history, scripted engine, no tokenizer file or weights."""
import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle'))
import witness

COMMAND = 'run é --all'
GHOST = '/workspace/ghost'


class Tok:
    count = 40
    special = {'</s>': 2, '[TOOL_CALLS]': 9, '[ARGS]': 32, '[/THINK]': 35}
    raw = [b''] * 40 + [bytes([i]) for i in range(256)] + [b'":"/']

    def encode(self, text):
        ids, data = [], text.encode()
        while data:
            merged = data.startswith(self.raw[-1])
            ids.append(len(self.raw) - 1 if merged else self.count + data[0])
            data = data[4 if merged else 1:]
        return ids


TOK = Tok()


def call(key, **arguments):
    return {'role': 'assistant', 'tool_calls': [
        {'id': key, 'type': 'function', 'function': {'name': 'shell', 'arguments': json.dumps(arguments)}}]}


def result(key, text):
    return {'role': 'tool', 'tool_call_id': key, 'content': text}


def history(value=GHOST, error=None):
    return [{'role': 'system', 'content': 'Directory: /workspace'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'See /workspace/docs/a.md.'}]},
            call('a', filePath='ghost/x'), result('a', 'File not found: /workspace/ghost/x'),
            call('b', command=COMMAND, workdir=value),
            result('b', witness.ERROR + COMMAND if error is None else error)]


def tape(value=GHOST, think='Plan.', compact=True, copies=1, marker=True):
    text = json.dumps({'command': COMMAND, 'workdir': value, 'n': 1}, ensure_ascii=False,
                      separators=(',', ':') if compact else None)
    one = [9, *TOK.encode('shell'), *([32] if marker else []), *TOK.encode(text)]
    prompt = [1, *TOK.encode('prompt ' + text)]
    return prompt + [*TOK.encode(think), 35, *one * copies, 2], len(prompt)


class Engine:
    def __init__(self, scripts=()):
        self.scripts, self.prompts, self.seeds = list(scripts), [], []

    def prefill(self, ids, check, progress=None):
        self.prompts.append(list(ids))
        self.script = iter(self.scripts.pop(0))
        self.seeds.append([])

    def sample(self, temperature, top_p, top_k, seed):
        assert (temperature, top_p, top_k) == (1, 1, 0)
        self.seeds[-1].append(seed)
        return next(self.script)


class Witness(unittest.TestCase):
    def case(self, value=GHOST, messages=None, **kw):
        ids, n = tape(value, **kw)
        case = witness.capture(messages or history(value), ids, TOK, n)
        self.assertIsNotNone(case)
        self.assertEqual(case.ids + case.natural, ids[:len(case.ids) + len(case.natural)])
        self.assertEqual(case.skip, len(case.ids) - n)
        return case

    def test_installed_shape(self):
        error=json.dumps({'error': {'type': 'unknown', 'message': witness.ERROR+COMMAND}, 'content': []})
        bridge=[dict(role='assistant',content='Done.'),dict(role='user',content='status')]
        self.case(messages=history(error=error)+bridge)
        ids,n=tape()
        self.assertIsNone(witness.capture(history(error=witness.ERROR+COMMAND+' more')+bridge,ids,TOK,n))

    def test_boundary(self):
        for kw, forced in [({}, b'/'), ({'compact': False}, b''), ({'marker': False}, b'/')]:
            case = self.case(**kw)
            self.assertEqual(case.forced, forced)
            self.assertEqual(case.forced + b''.join(TOK.raw[t] for t in case.natural), GHOST.encode() + b'"')

    def test_facts(self):
        facts = self.case().facts
        self.assertEqual(facts | dict(observed=0, echo_only=1, root=0, under_root=1, relative=0, depth=2,
                                      matched_depth=1, next_name_seen=0, in_reply=0, prior_calls=0,
                                      forced_bytes=1), facts)
        self.assertEqual(self.case(think=f'Use {GHOST}.').facts['in_reply'], 1)
        for value, wanted in [('/workspace/docs', dict(observed=1)), ('/workspace/doc', dict(observed=0)),
                              ('docs', dict(observed=1, relative=1)), ('.', dict(root=1, relative=1)),
                              ('/other/docs', dict(matched_depth=0, under_root=0, observed=0))]:
            facts = self.case(value).facts
            self.assertEqual(facts | wanted, facts)

    def test_evidence(self):
        # Paths below the named one are observations; repeated calls and errors are not.
        old = [call('c', command='x', workdir=GHOST), result('c', witness.ERROR + 'x ' + GHOST)]
        base = history()
        facts = self.case(messages=base[:4] + old + base[4:]).facts
        self.assertEqual((facts['observed'], facts['prior_calls']), (0, 1))
        old = [call('c', path=GHOST), result('c', GHOST + '/file')]
        self.assertEqual(self.case(messages=base[:4] + old + base[4:]).facts['observed'], 1)
        old = [call('c', path='.'), result('c', 'docs\nghost\n')]
        facts = self.case(messages=base[:4] + old + base[4:]).facts
        self.assertEqual((facts['observed'], facts['next_name_seen']), (0, 1))

    def test_inconclusive(self):
        ids, n = tape()
        self.assertIsNone(witness.capture(history(error='exit 1'), ids, TOK, n))
        self.assertIsNone(witness.capture(history('/workspace/else'), ids, TOK, n))
        self.assertIsNone(witness.capture(history(), *tape(copies=2)[:1], TOK, n))
        self.assertIsNone(witness.capture(history(), ids[:n], TOK, n))
        self.assertIsNone(witness.capture(history()[:-1], ids, TOK, n))
        self.assertIsNone(witness.capture([], ids, TOK, n))
        self.assertIsNone(witness.capture([{'role': 'assistant', 'tool_calls': 3}], ids, TOK, n))

    def test_probe(self):
        text = ['workspace/ghost"', 'workspace/ghost/",', 'workspace"', 'workspace/docs"',
                'workspace/new"', 'x' * 80, 'bad\n"' + 'x' * 80]
        engine = Engine([*map(TOK.encode, text), [*TOK.encode('work'), 2]])
        case = self.case()
        out = witness.probe(case, engine, TOK)
        wanted = dict(repeated=2, root_alternative=1, observed_alternative=1, unobserved_alternative=1,
                      incomplete=2, invalid=1, samples=8, distinct_alternatives=3)
        self.assertEqual(out | wanted, out)
        self.assertEqual(out['draws'], sum(map(len, engine.seeds)))
        self.assertEqual(max(map(len, engine.seeds)), witness.LIMIT)
        self.assertTrue(all(p == case.ids for p in engine.prompts))
        self.assertEqual([s[0] for s in engine.seeds], [random.Random(i).getrandbits(63) for i in range(8)])
        self.assertTrue(all(type(v) is int for v in out.values()))
        self.assertEqual(repr(case), 'Case()')

    def test_replay(self):
        case = self.case()
        ids, n = tape()
        rng = random.Random(5)
        draws = {rng.getrandbits(63): token for token in ids[n:]}

        class Seeded(Engine):
            def sample(self, *args):
                return draws.get(args[3], -1)

        for seed, equal in [(5, len(case.natural)), (6, 0)]:
            self.assertEqual(witness.replay(case, Seeded([()]), random.Random(seed)),
                             dict(expected=len(case.natural), equal=equal))


if __name__ == '__main__':
    unittest.main()
