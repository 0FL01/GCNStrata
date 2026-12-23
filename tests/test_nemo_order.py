"""Service order by lineage: policy on a fake clock, then the HTTP queue. No weights."""

import json
import os
import time
import unittest
from unittest.mock import patch

from serve.nemo.__main__ import parse_args
from serve.nemo.chat import render
from serve.nemo.order import GRACE_S, HOLD_S, Order, Visit, delegates, outline
from tests import test_nemo_serve as fixtures


GOAL = 'fix it'
TASK = 'Review the parser changes?'
NESTED = 'List every caller of the lexer'


def parent(text=GOAL, prompt=TASK, **kw):
    call = {'id': 'c1', 'function': {'name': 'any', 'arguments': json.dumps({'x': prompt})}}
    return {'messages': [{'role': 'user', 'content': text},
                         {'role': 'assistant', 'content': None, 'tool_calls': [call]},
                         {'role': 'tool', 'tool_call_id': 'c1', 'content': 'started'}], **kw}


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.order = Order('observe', lambda: self.now)

    def arrive(self, text, *args, space=b'a'):
        return Visit(self.order, space, (text, args), None).__enter__()

    def serve(self, visit, more=True):
        visit.start()
        self.now += 1
        visit.open = more
        visit.end()

    def next(self):
        return self.order._next(self.now)

    def test_parent_waits_for_the_return(self):
        self.serve(self.arrive(GOAL))
        main = self.arrive(GOAL, TASK)
        self.assertIs(self.next(), main)  # The child has not been seen yet.
        child = self.arrive(TASK + '\n\nnote')
        self.assertIs(self.next(), child)
        self.serve(child)
        self.assertIsNone(self.next())  # Its tool is running.
        self.now += GRACE_S / 2
        child = self.arrive(TASK + '\n\nnote')
        self.assertIs(self.next(), child)
        self.serve(child, more=False)
        self.assertIs(self.next(), main)
        self.serve(main)
        self.assertFalse(self.arrive(GOAL, TASK).blind)
        report = self.order.report()
        self.assertEqual([report[k] for k in ('talks', 'delegated', 'turns', 'blind', 'held', 'expired')],
                         [2, 1, 4, 1, 1, 0])
        self.assertEqual((report['turn_s'], report['blind_s']), (4, 1))

    def test_long_tool_releases_the_parent(self):
        self.serve(self.arrive(GOAL))
        self.serve(self.arrive(TASK))
        main = self.arrive(GOAL, TASK)
        self.assertIsNone(self.next())
        self.now += GRACE_S
        self.assertIs(self.next(), main)

    def test_grandchild_of_a_stopped_child(self):
        self.serve(self.arrive(GOAL))
        self.serve(self.arrive(TASK))
        nested = self.arrive(NESTED)
        self.serve(self.arrive(TASK, NESTED), more=False)
        nested.start()
        main = self.arrive(GOAL, TASK)
        self.assertIsNone(self.next())
        nested.end()
        self.assertIs(self.next(), main)

    def test_hold_is_bounded(self):
        self.serve(self.arrive(GOAL))
        self.arrive(TASK).start()
        main = self.arrive(GOAL, TASK)
        self.now += HOLD_S - 1
        self.assertIsNone(self.next())
        self.now += 1
        self.assertIs(self.next(), main)
        main.start()
        self.assertEqual(self.order.report()['expired'], 1)

    def test_unrelated_requests_are_not_held(self):
        self.serve(self.arrive(GOAL))
        self.arrive(TASK, space=b'b').start()
        main = self.arrive(GOAL, TASK)
        self.assertIs(self.next(), main)
        self.assertFalse(main.blind)

    def test_mutual_quotes_do_not_deadlock(self):
        self.arrive(TASK, NESTED)
        later = self.arrive(NESTED, TASK)
        self.assertIs(self.next(), later)

    def test_cancelled_child_releases_the_parent(self):
        self.serve(self.arrive(GOAL))
        child = self.arrive(TASK)
        main = self.arrive(GOAL, TASK)
        child.end()
        child.end()
        self.assertIs(self.next(), main)

    def test_lineage_is_content(self):
        self.assertEqual(outline(parent()), (GOAL, (TASK,)))
        body = parent([{'type': 'text', 'text': GOAL}, {'type': 'text', 'text': 'note'}])
        call = body['messages'][1]['tool_calls'][0]['function']
        call['arguments'] = {'a': [{'b': TASK}], 'short': 'ls', 'n': 1}
        self.assertEqual(outline(body), (GOAL + '\nnote', (TASK,)))
        call['arguments'] = '{"x": '
        self.assertEqual(outline(body)[1], ())
        self.assertTrue(delegates(TASK, 'x' * len(TASK) + TASK))
        self.assertTrue(delegates(TASK, TASK + 'x' * 1000))
        self.assertFalse(delegates(TASK, 'x' * 1000 + TASK))


class QueueTests(fixtures.HttpFixture):
    def setUp(self):
        super().setUp()
        self.start_server()

    def until(self, condition):
        deadline = time.monotonic() + 3
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)

    def cancel(self, response):
        self.assertEqual(self.request({'id': response.getheader('X-Request-Id')}, '/v1/cancel').status, 200)
        self.assertIn(b'request cancelled', response.read())

    def test_child_is_served_first(self):
        order = self.server.order = Order('returns')
        self.assertEqual(self.request(fixtures.chat(GOAL, max_tokens=1)).status, 200)
        engine = self.server.engine
        prefill, served = engine.prefill, []

        def record(ids, *args):
            served.append(list(ids))
            return prefill(ids, *args)

        child = fixtures.chat(TASK + ' Now.', stream=True, max_tokens=1)
        main = parent(prompt=TASK + ' Now.', stream=True, max_tokens=1)
        with patch.object(engine, 'prefill', side_effect=record):
            blocker = self.request(fixtures.chat('?', stream=True))
            self.until(lambda: served)
            first = self.request(main)
            self.until(lambda: len(order.waiting) == 1)
            second = self.request(child)
            self.until(lambda: len(order.waiting) == 2)
            self.cancel(blocker)
            self.assertIn(b'[DONE]', first.read())
            self.assertIn(b'[DONE]', second.read())
        self.assertEqual(served[1:], [render(self.tok, body, 512) for body in (child, main)])
        report = json.load(self.request(path='/metrics'))['order']
        self.assertEqual([report[k] for k in ('mode', 'delegated', 'turns', 'blind', 'held')],
                         ['returns', 1, 4, 1, 1])

    def test_cancel_while_held(self):
        order = self.server.order = Order('returns')
        self.assertEqual(self.request(fixtures.chat(GOAL, max_tokens=1)).status, 200)
        child = self.request(fixtures.chat(TASK, stream=True))
        self.until(lambda: order.running)
        held = self.request(parent(stream=True))
        self.until(lambda: order.waiting)
        self.cancel(held)
        self.assertFalse(order.waiting)
        self.cancel(child)
        self.assertEqual(self.request(fixtures.chat()).status, 200)

    def test_opt_in(self):
        self.assertEqual(self.request(fixtures.chat()).status, 200)
        self.assertNotIn('order', json.load(self.request(path='/metrics')))
        self.server.order = Order('observe')
        self.assertEqual(self.request(parent(max_tokens=1)).status, 200)
        report = json.load(self.request(path='/metrics'))['order']
        self.assertEqual((report['mode'], report['turns'], report['held']), ('observe', 1, 0))
        argv = ['--model', 'm', '--engine', 'e']
        for mode, valid in (('observe', True), ('returns', True), ('', False), ('lifo', False)):
            with self.subTest(mode=mode), patch.dict(os.environ, {'NEMO_ORDER': mode}, clear=True):
                if valid:
                    parse_args(argv)
                else:
                    with patch('sys.stderr'), self.assertRaises(SystemExit):
                        parse_args(argv)


if __name__ == '__main__':
    unittest.main()
