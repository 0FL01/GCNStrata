"""python3 -B -m unittest tests.test_nemo_recovery   (CPU, synthetic IDs)"""

import json
from array import array

from serve.nemo.chat import render
from tests.test_nemo_serve import Fixture, byte_ids, chat
from tools.nemo_oracle.recovery import recovery

THINK, CLOSE, CALL, ARGS, EOS = 34, 35, 9, 32, 2
FILE = ['import os, sys, json', 'total = 0 + 0 + 1']
CODE = ['def scale(values, factor):', '    return [v * factor for v in values]', 'total = sum(scale([1, 2], 3))']
OTHER = ['class Scaler(object):', '    def apply(self, item, by):', '        yield item * by + self.offset']
WHY = 'first check whether the caller expects a list or a lazy iterator here'
NEW = 'maybe that program is simply not installed so another way must be found'


def patch(added):
    return '\n'.join(["apply_patch <<'PATCH'", '*** Begin Patch', '*** Update File: a.py', '@@', ' ' + FILE[0],
                      '-' + FILE[1], *('+' + x for x in added), '*** End Patch', 'PATCH'])


def turn(thought, command, cut=None):
    return [THINK, *byte_ids(thought), CLOSE, CALL, *byte_ids('shell'), ARGS,
            *byte_ids(json.dumps({'command': command})[:cut])] + ([] if cut else [EOS])


def result(text):
    return [7, *byte_ids(text), 8]


class RecoveryTests(Fixture):
    def setUp(self):
        super().setUp()
        self.prompt = render(self.tok, chat('\n'.join(['edit', *FILE])), 4096)
        self.failed = turn('\n'.join([WHY, *CODE]), patch(CODE)), result('not found')

    def run_turns(self, *turns):
        return recovery(self.tok, self.prompt, [self.failed, *((reply, []) for reply in turns)])

    def later(self, thought, command, **kw):
        return self.run_turns(turn(thought, command, **kw))['later'][0]

    def test_failed_call(self):
        failed = self.run_turns()['failed']
        # Context, removed lines, envelope and shell are no payload.
        self.assertEqual(failed, dict(think=len('\n'.join([WHY, *CODE])), action=len(self.failed[0]) - failed['think'],
                                      patch=True, payload=8 + 10 + 15, drafted=1))

    def test_same_content_by_other_means(self):
        text = '\n'.join(CODE)
        for command, options in (
                ('\n'.join(["cat > a.py <<'EOF'", FILE[0], *CODE, 'EOF']), {}),
                (f"python3 -c \"open('a.py', 'a').write({json.dumps(text)})\"", {}),
                (f'cat >> a.py <<EOF\n{text}\nEOF', {'cut': -2}),  # arguments that never closed
                (patch(CODE), {})):
            with self.subTest(command=command):
                seen = self.later(NEW, command, **options)
                self.assertEqual((seen['kept'], seen['kept_so_far'], seen['restated']), (1, 1, 0))
                self.assertEqual(seen['thought'], {'new': 1})
                self.assertEqual(seen['patch'], command == patch(CODE))
                self.assertGreaterEqual(seen['sources'].get('failed call', 0) + seen['sources'].get('nowhere', 0), .8)

    def test_same_wrapping_around_other_content(self):
        seen = self.later('\n'.join(OTHER), patch(OTHER))
        self.assertEqual((seen['patch'], seen['kept'], seen['sources']), (True, 0, {'thoughts since': 1}))
        self.assertEqual(self.later(NEW, patch(OTHER))['sources'], {'nowhere': 1})

    def test_partial_attempts_add_up(self):
        first, second = (turn(NEW, '\n'.join(['tee a.py <<X', *part, 'X'])) for part in (CODE[:1], CODE[1:]))
        a, b = self.run_turns(first, second)['later']
        self.assertEqual((a['kept'], a['kept_so_far']), (round(8 / 33, 4),) * 2)
        self.assertEqual((b['kept'], b['kept_so_far']), (round(25 / 33, 4), 1))
        self.assertEqual(b['thought'], {'earlier thoughts': 1})

    def test_thought_that_copies_the_payload_is_not_a_repeated_thought(self):
        # It stood in the earlier thought as well. The call takes precedence.
        seen = self.later('\n'.join(CODE), 'ls')
        self.assertEqual((seen['thought'], seen['restated'], seen['kept']), ({'calls': 1}, 1, 0))
        self.assertEqual(self.later(WHY, 'ls')['thought'], {'earlier thoughts': 1})
        self.assertEqual(self.later('\n'.join(FILE), 'ls')['thought'], {'prompt and results': 1})
        self.assertEqual(self.later('\n'.join([NEW] * 3), 'ls')['thought'], {'itself': .6667, 'new': .3333})
        self.assertIsNone(self.later('go on', 'ls')['thought'])

    def test_content_read_back_from_a_result(self):
        look = turn(NEW, 'ls'), result('\n'.join(OTHER))
        seen = recovery(self.tok, self.prompt, [self.failed, look, (turn(NEW, patch(OTHER)), [])])['later'][1]
        self.assertEqual((seen['kept'], seen['sources']), (0, {'results since': 1}))

    def test_nothing_to_compare(self):
        seen = recovery(self.tok, self.prompt, [(turn(NEW, 'ls'), []), (turn(NEW, 'ls'), [])])
        self.assertEqual((seen['failed']['payload'], seen['failed']['drafted'], seen['later'][0]['kept']), (0, None, None))

    def test_arrays_and_no_content_in_the_result(self):
        turns = [self.failed, (turn(NEW, patch(OTHER)), result('ok'))]
        seen = recovery(self.tok, self.prompt, turns)
        packed = [tuple(array('i', [7, *x, 7])[1:-1] for x in pair) for pair in turns]
        self.assertEqual(recovery(self.tok, array('i', self.prompt), packed), seen)
        text = json.dumps(seen)
        for word in ('scale', 'Scaler', 'apply', 'shell', 'a.py', 'installed'):
            self.assertNotIn(word, text)
