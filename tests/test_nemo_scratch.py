"""CPU checks for the past-thought discriminator; no engine or weights."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle'))
from scratch import boundaries, next_turn, summarize, without_thoughts
from serve.nemo.chat import render
from serve.nemo.server import options

CONTROLS = ('<s> </s> [INST] [/INST] [THINK] [/THINK] [TOOL_CALLS] [ARGS] [TOOL_RESULTS] [/TOOL_RESULTS] '
            '[MODEL_SETTINGS] [/MODEL_SETTINGS] [AVAILABLE_TOOLS] [/AVAILABLE_TOOLS] '
            '[SYSTEM_PROMPT] [/SYSTEM_PROMPT]').split()


class Tok:
    """One ID per byte."""
    count = 1000
    special = {name: i for i, name in enumerate(CONTROLS, 1)}
    bos, eos = special['<s>'], special['</s>']
    raw = [b''] * count + [bytes([i]) for i in range(256)]

    def encode_block(self, text, limit):
        return tuple(self.count + b for b in text.encode())[:limit]


def request(turns):
    messages = [{'role': 'user', 'content': 'task'}]
    for i in range(turns):
        messages += [
            {'role': 'assistant', 'content': None, 'reasoning_content': f'thought {i}', 'tool_calls': [
                {'id': f'call{i}', 'type': 'function', 'function': {'name': 'read', 'arguments': json.dumps({'n': i})}}]},
            {'role': 'tool', 'tool_call_id': f'call{i}', 'content': f'result {i}'}]
    return {'messages': messages, 'reasoning_effort': 'max',
            'tools': [{'type': 'function', 'function': {'name': 'read'}}]}


class Engine:
    def __init__(self, tokens):
        self.tokens = tokens
        self.seeds = []

    def prefill(self, ids, check):
        self.stream = iter(self.tokens)

    def sample(self, temp, top_p, top_k, seed, min_p):
        self.seeds.append(seed)
        return next(self.stream)


class ScratchTests(unittest.TestCase):
    tok = Tok()

    def test_drop_equals_tool_only_history(self):
        kept = request(3)
        ids = render(self.tok, kept, 4096)
        plain = json.loads(json.dumps(kept))
        for message in plain['messages']:
            message.pop('reasoning_content', None)
        self.assertEqual(without_thoughts(ids, self.tok), render(self.tok, plain, 4096))
        self.assertNotEqual(without_thoughts(ids, self.tok), ids)
        # Text beside a thought, the call and its result all survive.
        kept['messages'][1]['content'] = 'visible'
        out = bytes(t - 1000 for t in without_thoughts(render(self.tok, kept, 4096), self.tok) if t >= 1000)
        for text in (b'visible', b'read{"n": 0}', b'result 2'):
            self.assertIn(text, out)
        self.assertNotIn(b'thought', out)

    def test_unusual_terminators(self):
        s = self.tok.special
        think, close, call, eos = s['[THINK]'], s['[/THINK]'], s['[TOOL_CALLS]'], s['</s>']
        self.assertEqual(without_thoughts([think, 1001, call, 1002, eos, think, 1003, eos, 1004], self.tok),
                         [call, 1002, eos, eos, 1004])
        self.assertEqual(without_thoughts([1001, think, close, 1002], self.tok), [1001, 1002])
        with self.assertRaises(ValueError):
            without_thoughts([1001, think, 1002], self.tok)

    def test_boundaries(self):
        messages = request(10)['messages']
        points = boundaries(messages, 100)
        self.assertEqual(points, list(range(5, 22, 2)))
        self.assertTrue(all(messages[p - 1]['role'] == 'tool' for p in points))
        chosen = boundaries(messages, 4)
        self.assertEqual(len(set(chosen)), 4)
        self.assertLessEqual(set(chosen), set(points))
        self.assertEqual(boundaries(request(1)['messages'], 4), [])

    def turn(self, tokens, cap=100):
        req = request(2)
        ids = render(self.tok, req, 4096)
        engine = Engine(tokens)
        return next_turn(engine, self.tok, ids, options(req, 4096, len(ids)), 7, cap), engine

    def test_next_turn(self):
        s = self.tok.special
        text = lambda value: list(self.tok.encode_block(value, 1000))
        thought = [s['[THINK]'], *text('abc'), s['[/THINK]']]
        call = [s['[TOOL_CALLS]'], *text('read'), s['[ARGS]'], *text('{"n": 1}'), s['</s>']]
        row, first = self.turn(thought + call)
        self.assertEqual((row['outcome'], row['reasoning'], row['generated']), ('call', 3, len(thought + call)))
        self.assertIsNotNone(row['action'])
        _, second = self.turn(thought + call)
        self.assertEqual(first.seeds, second.seeds)
        self.assertEqual(self.turn(thought + text('done') + [s['</s>']])[0]['outcome'], 'answer')
        self.assertEqual(self.turn(thought + call, cap=4)[0]['outcome'], 'cut')
        for bad in (['write', '{}'], ['read', '{"n":']):
            tokens = [s['[TOOL_CALLS]'], *text(bad[0]), s['[ARGS]'], *text(bad[1]), s['</s>']]
            self.assertEqual(self.turn(tokens)[0]['outcome'], 'invalid')

    def rows(self, pairs, **outcomes):
        return [dict(history=0, boundary=i, arm=arm, generated=n, outcome=outcomes.get(arm, 'call'))
                for i, pair in enumerate(pairs) for arm, n in zip(('keep', 'drop'), pair)]

    def test_rule(self):
        better = [(100, 50)] * 4
        self.assertTrue(summarize(self.rows(better))['supported'])
        self.assertFalse(summarize(self.rows([(100, 95)] * 4))['supported'])
        # One long tail must not carry the decision.
        self.assertFalse(summarize(self.rows([(30000, 100), (100, 110), (100, 110), (100, 110)]))['supported'])
        self.assertFalse(summarize(self.rows(better, drop='cut'))['supported'])
        self.assertFalse(summarize([])['supported'])


if __name__ == '__main__':
    unittest.main()
