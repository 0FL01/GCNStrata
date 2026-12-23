"""The arms of tools/nemo_oracle/second_pass.py on a synthetic engine. CPU only.

The RAM namespaces themselves are checked natively, on the real cache: nemo_ram_cache.cpp."""

import hashlib
from array import array
from unittest.mock import patch

from serve.nemo.chat import EngineError
from serve.nemo.engine import Cancelled, common_prefix
from tests.test_nemo_serve import Fixture, byte_ids
from tools.nemo_oracle import second_pass

THINK, CLOSE, CALL, ARGS, EOS = 34, 35, 9, 32, 2
STOCK = (0, 2)
DOT = byte_ids('.')[0]
CHANCE = {2: .1, 1: .5, 0: .25}  # of [/THINK] where a '.' was drawn, by the row before it
NATS = {2: 1., 1: 1.5, 0: 2.}


class Lab:
    """Every row remembers the passes that computed it, as KV does, and prefill refuses a reused
    row that the present arm would have computed otherwise. RAM on; P ends are checkpoints."""
    ctx, loop, ram_enabled, visual = 4096, None, True, ()

    def __init__(self, shipped=False):
        self.identity = {'profile': 't2', 'decode_plan': 'mi50'}
        self.shipped, self.mirror = shipped, False
        self.ids, self.made, self.points = array('i'), [], []
        self.arm, self.least, self.score = STOCK, -1, 0
        self.store = []  # parked (arm, ids, made)
        self.new, self.log, self.computed, self.damage = 0, [], [], b''

    def _reset_prompt(self):
        self.mirror = False

    def rewind(self, common):
        if common < len(self.ids):
            self.points = [p for p in self.points if p <= common]
            common = self.points[-1] if self.points else 0
            self.ids, self.made = self.ids[:common], self.made[:common]

    def prefill(self, ids, check):
        assert not self.mirror or len(self.ids) == self.mirror, 'stale mirror'
        check()
        ids = array('i', ids)
        common = common_prefix(self.ids, ids)
        active = common if common == len(self.ids) else max((p for p in self.points if p <= common), default=0)
        if active != len(self.ids):
            self.store.append((self.arm, self.ids, self.made))
        donors = [(x, made) for arm, x, made in self.store if arm == self.arm and x == ids[:len(x)]]
        x, made = max(donors, key=lambda donor: len(donor[0]), default=(array('i'), []))
        if len(x) > active:
            self.ids, self.made, self.points = x, list(made), [len(x)]
        else:
            self.rewind(active)
        self.ram_stats = {'source': 2 if len(x) > active else int(active > 0)}
        self.new = len(self.ids)
        age, (start, passes) = 0, self.arm
        for pos, i in enumerate(ids):
            age = 1 if i == THINK else age + 1 if age and i not in (CLOSE, CALL, EOS) else 0
            made = passes if start and pos >= start and age > 64 else 2
            if pos < self.new:
                assert self.made[pos] == made, 'a row of another arm was reused'
            else:
                self.made.append(made)
        self.ids, self.mirror = ids, len(ids)
        self.points.append(len(ids))
        self.computed.append(len(ids) - self.new)
        return self.new

    def hazard(self):
        opened = closed = saved = closes = 0
        cuts, rows, done = [], 0, []
        for pos in range(max(1, self.new), len(self.ids)):
            i, p = self.ids[pos], CHANCE[self.made[pos - 1]] if self.ids[pos] == DOT else 0
            if opened and i not in (CLOSE, CALL, EOS, THINK):
                rows, closes, closed = rows + 1, closes + p, closed + (1 - closed) * p
                saved += closed
                cuts += [pos, pos] if p else []
            elif opened:
                done.append(f'{opened} {rows} {int(saved + .5)} {round(closes * 1e6)} 0 900000 {rows} '
                            f'{round(closed * 1e6)} ' + ' '.join(map(str, (cuts + [0] * 4)[:4])))
                opened = 0
            if i == THINK:
                opened, closed, saved, closes, cuts, rows = pos, 0, 0, 0, [], 0
        return ' | '.join([f'HAZARD {len(done)} {len(done)} 0 0 0 0 1500', *done])

    def _round_trip(self, line, timeout):
        self.log.append(line.decode().strip())
        name, *values = line.decode().split()
        if self.shipped:
            return 'ERR invalid command or context\n'
        if name in 'DJ':
            parts = line + self.ids.tobytes() + (bytes(self.made) + repr(self.arm).encode() if name == 'D' else b'')
            return hashlib.sha256(parts + self.damage).hexdigest() + '\n'
        if name == 'R':
            self.ids, self.made, self.points, self.store, self.arm = array('i'), [], [], [], STOCK
            return 'OK\n'
        values = list(map(int, values))
        if name == 'G':
            self.rewind(min([len(self.ids)] + [f for f in (self.arm[0], values[0]) if f]))
            self.arm = tuple(values)
            return f'OK {len(self.ids)}\n'
        if name == 'H':
            answer = self.hazard() if self.least >= 0 else 'HAZARD 0 0 0 0 0 0 0'
            self.least, = values
            return answer + '\n'
        assert name == 'W'
        rows = [NATS[x] for x in self.made[max(self.score, self.new) - 1:-1]] if self.score else []
        answer = f'SCORE {max(self.score, self.new) if rows else -1} {len(rows)} 0 0 0 {round(sum(rows) * 1000)} 500\n'
        self.score, = values
        return answer


class SecondPassTests(Fixture):
    # An old long thought, so that an arm that touched the prior state would show.
    prompt = [1, 3, *byte_ids('task'), 4, THINK, *byte_ids('old' * 60), CLOSE, EOS, 3, *byte_ids('go'), 4]
    body = 'x' * 99 + '.' + 'x' * 20 + '.' + 'x' * 30
    reply = [THINK, *byte_ids(body), CLOSE, CALL, *byte_ids('f'), ARGS, *byte_ids('{}'), EOS]
    rows = len(body) + 2

    def setUp(self):
        super().setUp()
        self.engine = Lab()

    def compare(self, reply=None, **kw):
        with patch('builtins.print') as output:
            result = second_pass.compare(self.engine, self.tok, self.prompt, reply or self.reply, **kw)
        output.assert_not_called()
        return result

    def assert_stock(self):
        self.assertEqual((self.engine.arm, self.engine.least, self.engine.score), (STOCK, -1, 0))

    def test_arms(self):
        seen, size = self.compare(), len(self.prompt)
        self.assertEqual({k: v for k, v in seen.items() if k != 'arms'},
                         dict(status='read', thought=151, complete=True, steered=88, prompt=size, read=size + 4 * self.rows))
        for name, ended, closes, saved, gap in (('t2', .19, .2, 8, 0), ('t1', .75, 1., 34, 44), ('stock', .4375, .5, 19, 88)):
            with self.subTest(arm=name):
                self.assertEqual(seen['arms'][name], dict(
                    ended=ended, closes=closes, loose=0, saved=saved, last=.9, where=[101, 101, 122, 122],
                    nats=153. + gap, gap=gap, head_ms=2.))
        # The prompt is read once. Every arm then reads the thought alone, without the action.
        self.assertEqual(self.engine.computed, [size] + [self.rows] * 4)
        self.assertEqual([x for x in self.engine.log if x.startswith(f'G {size}')], [f'G {size} {n}' for n in (2, 1, 0, 2)])

    def test_it_leaves_stock_behind(self):
        self.compare()
        self.assert_stock()
        self.assertEqual(self.engine.ids, array('i', self.prompt))
        self.assertEqual({arm for arm, _, _ in self.engine.store} - {STOCK}, set())
        self.assertNotIn('R', self.engine.log)
        self.engine.prefill(self.prompt + self.reply, lambda: None)
        self.assertEqual(set(self.engine.made), {2})

    def test_a_stock_branch_of_the_same_thought_is_not_borrowed(self):
        # As after replay(): stock RAM already holds every ID that the arms read.
        whole = self.prompt + self.reply[:self.rows]
        self.engine.prefill(whole, lambda: None)
        self.engine.prefill([1, 1001], lambda: None)
        self.engine.computed.clear()
        self.assertEqual(self.compare()['status'], 'read')
        self.assertEqual(self.engine.computed[1:], [self.rows] * 4)
        # It is still there for stock, and still stock's.
        self.assertEqual(self.engine.prefill(whole, lambda: None), len(whole))
        self.assertEqual((self.engine.ram_stats['source'], set(self.engine.made)), (2, {2}))

    def test_cancel(self):
        for allowed in range(5):
            calls = iter(range(allowed))

            def check():
                if next(calls, None) is None:
                    raise Cancelled()

            with self.subTest(allowed=allowed), self.assertRaises(Cancelled):
                self.compare(check=check)
            self.assert_stock()

    def test_unstable(self):
        hazard, readings = self.engine.hazard, []

        def drifting():
            readings.append(hazard())
            return readings[-1].replace(' 900000 ', ' 900001 ') if len(readings) == 4 else readings[-1]

        with patch.object(self.engine, 'hazard', drifting):
            seen = self.compare()
        self.assertEqual((seen['status'], [x['last'] for x in seen['t2']]), ('unstable', [.9, .900001]))
        self.assertNotIn('arms', seen)
        self.assert_stock()

    def test_not_restored_drops_everything(self):
        hazard = self.engine.hazard

        def damaging():
            self.engine.damage = b'x'
            return hazard()

        with patch.object(self.engine, 'hazard', damaging):
            seen = self.compare()
        self.assertEqual(seen['status'], 'not restored')
        self.assertNotIn('arms', seen)
        self.assertEqual((len(self.engine.ids), self.engine.store, self.engine.log[-1]), (0, [], 'R'))
        self.assert_stock()

    def test_interrupted_thought(self):
        seen = self.compare(self.reply[:self.rows - 1])
        self.assertEqual((seen['status'], seen['complete'], seen['thought'], seen['steered']), ('read', False, 151, 88))
        self.assertEqual([seen['arms'][x]['ended'] for x in ('t2', 't1', 'stock')], [.19, .75, .4375])
        for arm in seen['arms'].values():
            self.assertEqual((arm['last'], arm['nats'], arm['gap'], arm['head_ms']), (.9, None, None, 1.5))
        self.assertEqual({x for x in self.engine.log if x.startswith('W')}, {'W 0'})

    def test_two_arms_and_a_thought_without_an_offer(self):
        seen = self.compare([THINK, *byte_ids('x' * 70), EOS], arms=('t2', 't1'))
        self.assertEqual(list(seen['arms']), ['t2', 't1'])
        for arm in seen['arms'].values():
            self.assertEqual((arm['ended'], arm['saved'], arm['where']), (0, 0, []))
        self.assertEqual(seen['arms']['t1']['gap'], .5 * seen['steered'])

    def test_only_the_first_thought(self):
        for second in (THINK, CLOSE, CALL, EOS):
            seen = self.compare([*byte_ids('hm'), THINK, *byte_ids('x' * 80), second, *self.reply])
            self.assertEqual((seen['thought'], seen['steered'], seen['complete']), (80, 17, True))

    def test_refusals_ask_nothing(self):
        size, other = len(self.prompt), 'not the serving configuration'
        for change, kw, reason in (
                ({'ram_enabled': False}, {}, other), ({'loop': 'broad'}, {}, other),
                ({'identity': {'profile': 't1', 'decode_plan': 'mi50'}}, {}, other), ({'identity': {'profile': 't2'}}, {}, other),
                ({'visual': (1,)}, {}, 'images'), ({'ctx': size + self.rows}, {}, 'context'),
                ({'visual': ()}, {'max_read': size + 4 * self.rows - 1}, 'budget'),
                ({'visual': ()}, {'reply': [THINK, *byte_ids('x' * 63), CLOSE]}, 'too short to be steered'),
                ({'visual': ()}, {'reply': [THINK, *byte_ids('x' * 63)]}, 'too short to be steered'),
                ({'visual': ()}, {'reply': byte_ids('done')}, 'no thought')):
            with self.subTest(reason=reason, change=change), patch.multiple(self.engine, **change):
                seen = self.compare(**kw)
                self.assertEqual((seen['status'], seen['reason']), ('skipped', reason))
        self.assertEqual((self.engine.log, self.engine.computed), ([], []))
        for arms in ((), ('t1',), ('t2', 't2'), ('t2', 'other')):
            with self.assertRaises(ValueError):
                self.compare(arms=arms)

    def test_shipped_engine_is_refused_before_reading(self):
        self.engine = Lab(shipped=True)
        self.assertEqual(self.compare()['reason'], 'no lab commands')
        self.assertEqual((len(self.engine.log), self.engine.computed), (1, []))

    def test_another_thought_is_an_error(self):
        hazard = self.engine.hazard
        with patch.object(self.engine, 'hazard', lambda: hazard().replace(f'| {len(self.prompt)} ', '| 7 ')):
            with self.assertRaises(EngineError):
                self.compare()
        self.assert_stock()
