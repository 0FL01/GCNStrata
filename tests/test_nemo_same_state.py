"""What the model sampled against what the next request holds. CPU only, synthetic IDs."""

import hashlib
import json
import random
from array import array
from unittest.mock import patch

from serve.nemo.chat import Output, render
from serve.nemo.engine import Cancelled, common_prefix
from tests.test_nemo_serve import Fixture, byte_ids, chat
from tools.nemo_oracle import same_state

THINK, CLOSE, CALL, ARGS, EOS = 34, 35, 9, 32, 2


def call(args='{}', name='f'):
    return [CALL, *byte_ids(name), ARGS, *byte_ids(args)]


def thought(text='why'):
    return [THINK, *byte_ids(text), CLOSE]


class PairFixture(Fixture):
    def pair(self, reply, result='out', arguments=None, ending=()):
        """Through the real adapter and an OpenCode-shaped client (compact arguments)."""
        request = chat('task')
        prompt = render(self.tok, request, 4096)
        output = Output(self.tok, [], prompt=prompt)
        deltas = [d for t in reply for d in output.feed(t)]
        if not output.done:
            deltas += output.finish()
        message = {'role': 'assistant', 'content': ''.join(d.get('content', '') for d in deltas),
                   'reasoning_content': ''.join(d.get('reasoning_content', '') for d in deltas)}
        calls = []
        for delta in (d['tool_calls'][0] for d in deltas if 'tool_calls' in d):
            if 'id' in delta:
                calls.append({'id': delta['id'], 'function': dict(delta['function'])})
            else:
                calls[-1]['function']['arguments'] += delta['function']['arguments']
        for c in calls:
            c['function']['arguments'] = arguments or json.dumps(json.loads(c['function']['arguments']),
                                                                 separators=(',', ':'))
        if calls:
            message['tool_calls'] = calls
        request['messages'].append(message)
        request['messages'] += [{'role': 'tool', 'tool_call_id': c['id'], 'content': result} for c in calls]
        if not calls:
            request['messages'].append({'role': 'user', 'content': 'go on'})
        request['messages'] += [{'role': role, 'content': text} for role, text in ending]
        return prompt, reply, render(self.tok, request, 4096)


class AuditTests(PairFixture):
    def audit(self, *args, **kw):
        return same_state.audit(self.tok, *self.pair(*args, **kw))

    def check(self, seen, turn, *labels):
        self.assertEqual((seen['history'], seen['turn'], sorted(seen['labels'])), ('same', turn, sorted(labels)))

    def test_ordinary_turns(self):
        self.check(self.audit([*thought(), *byte_ids('text'), *call('{"x":1}'), EOS]), 'exact')
        self.check(self.audit([*thought(), *byte_ids('done'), EOS]), 'exact')
        seen = self.audit([*thought(), *call(), *call(), EOS])
        self.check(seen, 'exact')
        self.assertEqual((seen['calls'], seen['results'], seen['empty_results'], seen['result_ids'], seen['then']),
                         (2, 2, 0, 6, []))
        self.assertEqual(seen['evidence_end'], seen['following'])
        self.assertEqual(self.audit([*thought(), *call(), EOS], result='')['empty_results'], 1)

    def test_known_formatting(self):
        for reply, labels in (
                ([*thought('why\n'), *call('{"x": 1.0}'), EOS], ['think trimmed', 'args reformatted']),
                ([*thought(), *byte_ids('\n'), *call(name=' f'), EOS], ['blank text dropped', 'name trimmed']),
                ([THINK, *byte_ids('why'), *call(), EOS], ['added [/THINK]']),
                ([THINK, *byte_ids('why'), EOS], ['added [/THINK]']),
                ([*thought(), *byte_ids('done')], ['added </s>']),
                ([*thought(''), *byte_ids('done'), EOS], ['empty thought dropped']),
                ([*thought(), CALL, *byte_ids('f{}'), EOS], ['added [ARGS]'])):
            with self.subTest(labels=labels):
                self.check(self.audit(reply), 'equivalent', *labels)

    def test_other_tokens_same_text(self):
        prompt, reply, following = self.pair([*thought(), 1000 + ord('a'), 1000 + ord('b'), EOS])
        self.assertIn(1257, following)  # 'ab' is one token in the canonical history
        self.check(same_state.audit(self.tok, prompt, reply, following), 'equivalent', 'other token IDs')

    def test_argument_meaning(self):
        for sampled, sent, same in (
                ('{"x":true}', '{"x":1}', False), ('{"x":1}', '{"x":"1"}', False), ('{"x":null}', '{}', False),
                ('{"x":"a b"}', '{"x":"a  b"}', False), ('{"x":"a\\n"}', '{"x":"a"}', False),
                ('{"x":12345678901234567891}', '{"x":12345678901234567000}', False),
                ('{"x":1,"x":2}', '{"x":2}', False), ('{"x":[1,2]}', '{"x":[2,1]}', False),
                ('{"x": 100}', '{"x":1e2}', True), ('{"x":1, "y":[ ]}', '{"y":[],"x":1}', True),
                ('{"x":"\\u0041"}', '{"x":"A"}', True)):
            with self.subTest(sampled=sampled, sent=sent):
                seen = self.audit([*thought(), *call(sampled), EOS], arguments=sent)
                if same:
                    self.check(seen, 'equivalent', 'args reformatted')
                else:
                    self.check(seen, 'changed', 'args differs')
        # Not JSON: only the same bytes are the same arguments.
        self.assertNotEqual(same_state.meaning(('args', b'{"x": ')), same_state.meaning(('args', b'{"x":')))

    def test_controls_and_text(self):
        prompt, reply, following = self.pair([*thought(), *byte_ids('done'), EOS])
        size = len(prompt)

        def seen(turn):
            return same_state.audit(self.tok, prompt, reply, prompt + turn + following[size + len(reply):])

        self.check(seen([THINK, *byte_ids('whydone'), EOS]), 'changed',
                   'missing [/THINK]', 'missing think', 'missing text', 'added think')
        self.check(seen([*reply[:-1], *call(), EOS]), 'changed',
                   'added [TOOL_CALLS]', 'added name', 'added [ARGS]', 'added args')
        self.check(seen([*thought(), *byte_ids('done '), EOS]), 'changed', 'text differs')
        self.check(seen([*thought('Why'), *byte_ids('done'), EOS]), 'changed', 'think differs')
        self.check(seen([*byte_ids('done'), *thought(), EOS]), 'changed', 'order differs')
        self.check(seen([]), 'absent')
        self.assertEqual([x['kind'] for x in seen(reply + [3, 4] + reply)['then']], ['user', 'assistant', 'user'])

    def test_assistant_turn_nobody_sampled(self):
        reply = [*thought(), *call(), EOS]
        ids = self.pair(reply, ending=[('assistant', 'Done.'), ('user', 'meter')])
        text = [*byte_ids('Done.'), EOS]
        for generated, origin in ((None, 'unknown'), ([], 'matches no reply'), ([reply], 'matches no reply'),
                                  ([reply, text], 'matches a reply')):  # same words, but sampled
            with self.subTest(generated=generated):
                seen = same_state.audit(self.tok, *ids, generated)
                self.check(seen, 'exact')
                self.assertEqual((seen['calls'], seen['results'], seen['result_ids']), (1, 1, 3))
                self.assertEqual(seen['then'], [
                    dict(kind='assistant', ids=6, finish='answer', think=False, origin=origin), dict(kind='user', ids=7)])
        # What precedes it is, ID for ID, the prompt of a client that adds nothing.
        self.assertEqual(ids[2][:seen['evidence_end']], self.pair(reply)[2])

    def test_real_continuation_keeps_its_own_results(self):
        reply, second = [*thought(), *call(), EOS], [*thought('next'), *call(), *call(), EOS]
        prompt, _, following = self.pair(reply)
        following += [*second, 7, *byte_ids('x'), 8, 7, 8]
        for generated, origins in (([second], ['matches a reply']), ([], ['matches no reply'])):
            seen = same_state.audit(self.tok, prompt, reply, following, generated)
            self.assertEqual((seen['results'], seen['empty_results']), (1, 0))
            self.assertEqual([x['kind'] for x in seen['then']], ['assistant', 'result', 'result'])
            turn = seen['then'][0]
            self.assertEqual((turn['finish'], turn['think'], [turn['origin']]), ('call', True, origins))
        # One recorded reply accounts for one turn only.
        seen = same_state.audit(self.tok, prompt, reply, following + second, [second])
        self.assertEqual([x['origin'] for x in seen['then'] if x['kind'] == 'assistant'],
                         ['matches a reply', 'matches no reply'])

    def test_lost_results_in_edited_history(self):
        reply = [*thought(), *call(), *call(), EOS]
        prompt = self.pair(reply)[2]
        for at, lost in ((prompt.index(7) + 1, 1), (prompt.index(3) + 1, 0)):
            following = prompt + reply
            following[at] += 1
            seen = same_state.audit(self.tok, prompt, reply, following)
            self.assertEqual((seen['history'], seen['at'], seen['results_before'], seen['results_lost']),
                             ('changed', at, 2, lost))

    def test_second_thought_is_merged_by_the_protocol(self):
        # reasoning_content and content have no common order on the wire.
        reply = [*thought('one. '), *byte_ids('text'), *thought('two'), *call(), EOS]
        self.check(self.audit(reply), 'changed', 'thoughts merged', 'missing [THINK]', 'missing [/THINK]',
                   'missing think', 'added think')

    def test_edited_history_is_located_not_judged(self):
        prompt, reply, following = self.pair([*thought(), *call(), EOS])
        following[len(prompt) - 2] += 1
        seen = same_state.audit(self.tok, prompt, reply, following)
        self.assertEqual((seen['history'], seen['at'], seen['after'], seen['turn']),
                         ('changed', len(prompt) - 2, '[INST]', 'not compared'))

    def test_arrays_and_finish(self):
        for reply, finish in (([*thought(), *call(), EOS], 'call'), ([*thought(), *byte_ids('done'), EOS], 'answer'),
                              ([THINK, *byte_ids('why'), EOS], 'empty'), ([THINK, *byte_ids('why')], 'open')):
            lists = self.pair(reply)
            seen = same_state.audit(self.tok, *lists)
            self.assertEqual(seen['finish'], finish)
            slices = [array('i', [7, *x, 7])[1:-1] for x in lists]
            self.assertEqual(same_state.audit(self.tok, *slices), seen)
            self.assertEqual(same_state.audit(self.tok, lists[0], slices[1], slices[2]), seen)
        for bad in ([], [-1], [len(self.tok.raw)]):
            with self.assertRaises(ValueError):
                same_state.audit(self.tok, [1], bad, [1])


class Native:
    """State is its IDs, plus whatever fault a test adds to resumed or cold reads."""
    ctx, loop, ram_enabled, visual = 4096, None, True, ()

    def __init__(self, reply, seed, digests=True):
        rng = random.Random(seed)
        self.draws = [(rng.getrandbits(63), t) for t in reply]
        self.identity = {'profile': 't2', 'decode_plan': 'mi50'}
        self.digests, self.tokens, self.mirror = digests, array('i'), True
        self.faults, self.log, self.colds = {}, [], 0

    def _reset_prompt(self):
        self.mirror = False

    def prefill(self, ids, check):
        assert not (self.mirror and not self.tokens), 'stale mirror after R'
        check()
        reused = common_prefix(self.tokens, array('i', ids))
        self.kind = 'warm' if reused else 'cold'
        self.colds += not reused
        self.log.append((self.kind, len(ids)))
        self.tokens, self.mirror, self.at = array('i', ids), True, 0
        self.ram_stats = {'source': int(reused > 0)}
        return reused

    def sample(self, temperature, top_p, top_k, seed, min_p):
        assert (temperature, top_p, top_k, min_p) == (1.0, 1.0, 0, 0.0)
        draw, token = self.draws[self.at]
        self.at += 1
        self.tokens.append(token if seed == draw else 1000)
        return self.tokens[-1]

    def _round_trip(self, line, timeout):
        if line == b'R\n':
            self.tokens = array('i')
            return 'OK\n'
        if not self.digests:
            return 'ERR invalid command or context\n'
        fault = self.faults.get((line, self.kind), lambda: 0)()
        return hashlib.sha256(line + self.tokens.tobytes() + bytes([fault])).hexdigest() + '\n'


class ReplayTests(PairFixture):
    seed = 'D13:lab:4'

    def setUp(self):
        super().setUp()
        self.ids = self.pair([*thought(), *call('{"x": 1}'), EOS])
        self.engine = Native(self.ids[1], self.seed)

    def replay(self, *, seed=None, **kw):
        with patch('builtins.print') as output:
            result = same_state.replay(self.engine, self.tok, *self.ids, seed or self.seed, **kw)
        output.assert_not_called()
        return result

    def test_shipped_adapter_has_no_loop_attribute(self):
        with patch.object(Native, 'loop', new=None):
            del Native.loop
            self.assertEqual(self.replay()['status'], 'equal')

    def test_equal(self):
        prompt, reply, following = map(len, self.ids)
        self.assertEqual(self.replay(), dict(status='equal', source=1, following=following, reply=reply,
                                             reused=common_prefix(array('i', self.ids[0] + self.ids[1]),
                                                                  array('i', self.ids[2]))))
        self.assertEqual(self.engine.log, [('cold', min(64, prompt)), ('cold', prompt),
                                           ('warm', following), ('cold', following)])

    def test_unmatched_is_no_verdict(self):
        self.assertEqual(self.replay(seed='D13:lab:5'), dict(status='unmatched', at=0, reply=len(self.ids[1])))
        self.engine.draws[3] = (self.engine.draws[3][0], 1001)
        self.engine.log.clear()
        self.assertEqual(self.replay()['at'], 3)
        self.assertNotIn('warm', [kind for kind, _ in self.engine.log])

    def test_faults(self):
        self.engine.faults = {(b'J\n', 'warm'): lambda: 1}
        self.assertEqual(self.replay()['status'], 'draft differs')
        self.engine.faults = {(b'D\n', 'warm'): lambda: 1}
        self.assertEqual(self.replay()['status'], 'target differs')
        self.engine.faults = {(b'D\n', 'cold'): lambda: self.engine.colds % 251}
        self.assertEqual(self.replay()['status'], 'unstable')

    def test_refusals_leave_the_engine_alone(self):
        prompt, reply, following = map(len, self.ids)
        read = min(64, prompt) + prompt + 3 * following
        for change, kw, reason in (({'ram_enabled': False}, {}, 'not the serving configuration'),
                                   ({'loop': 'broad'}, {}, 'not the serving configuration'),
                                   ({'identity': {'profile': 't2'}}, {}, 'not the serving configuration'),
                                   ({'visual': (1,)}, {}, 'images'), ({'ctx': following}, {}, 'context'),
                                   ({'visual': ()}, {'max_reply': reply - 1}, 'budget'),
                                   ({'visual': ()}, {'max_read': read - 1}, 'budget')):
            with self.subTest(reason=reason, change=change), patch.multiple(self.engine, **change):
                self.assertEqual(self.replay(**kw), dict(status='skipped', reason=reason, read=read, reply=reply))
        self.assertEqual(self.engine.log, [])
        self.assertEqual(self.replay(max_reply=reply, max_read=read)['status'], 'equal')
        for seed in ('D13:lab', 'lab:1', 1.5):
            with self.assertRaises(ValueError):
                self.replay(seed=seed)

    def test_missing_digests_and_cancel(self):
        self.engine.digests = False
        self.assertEqual(self.replay()['reason'], 'no state digests')
        self.assertEqual(len(self.engine.log), 1)  # only the short probe
        self.engine.digests = True
        calls = iter(range(5))

        def check():
            if next(calls, None) is None:
                raise Cancelled()

        with self.assertRaises(Cancelled):
            self.replay(check=check)
