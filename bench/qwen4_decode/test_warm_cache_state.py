"""CPU checks for cache-policy admission and own-frontier comparison."""
import copy
import importlib.util
from pathlib import Path
import types
import unittest

SPEC = importlib.util.spec_from_file_location('warm_cache_state_under_test', Path(__file__).with_name('warm_cache_state.py'))
W = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(W)


class WarmStateContract(unittest.TestCase):
    def setUp(self):
        self.cold = {'args':['--spec','8','--prompt-cache','0','--vision'],
                     'env':{'STRATA_DFLASH2':'existing-pack','STRATA_Q4_MICROPIPE':'4'},
                     'temperature':0}

    def test_serving_delta_preserves_numerical_controls(self):
        before = copy.deepcopy(self.cold)
        warm = W.patched_cache_config(self.cold)
        self.assertEqual(self.cold, before)
        self.assertEqual(warm['env'], before['env'])
        self.assertEqual(warm['temperature'], 0)
        self.assertEqual(warm['cache_profile'], 'production')
        self.assertNotIn('--prompt-cache-root', warm['args'])
        for flag, wanted in W.POLICY.items():
            self.assertEqual(warm['args'].count(flag), 1)
            self.assertEqual(warm['args'][warm['args'].index(flag) + 1], str(wanted))

    def test_duplicate_or_implicit_cache_refused(self):
        for args in (['--spec','8'], ['--prompt-cache','0','--prompt-cache','0'],
                     ['--prompt-cache','6']):
            value = copy.deepcopy(self.cold)
            value['args'] = args
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                W.patched_cache_config(value)

    def test_explicit_root_and_duplicate_period_refused(self):
        for suffix in (['--prompt-cache-root','0'],
                       ['--prompt-cache-every','0','--prompt-cache-every','16384'],
                       ['--conversation-cache-mib','0','--conversation-cache-mib','2048']):
            value = copy.deepcopy(self.cold)
            value['args'] += suffix
            with self.subTest(suffix=suffix), self.assertRaises(RuntimeError):
                W.patched_cache_config(value)

    def test_edited_tail_keeps_real_prefix_and_turn_markers(self):
        ids = [17] * 43510
        for index in (0, 1960, 4871, 43506):
            ids[index] = W.TURN
        edited, at = W.edited_tail(ids)
        self.assertEqual(W.lcp(ids, edited), at)
        self.assertGreater(at, 32768)
        self.assertLess(at, W.last_turn(ids))
        self.assertEqual(sum(x != y for x, y in zip(ids, edited)), 1)
        self.assertEqual([i for i, x in enumerate(ids) if x == W.TURN],
                         [i for i, x in enumerate(edited) if x == W.TURN])

    def test_too_short_tail_refused(self):
        ids = [17] * 2048
        ids[-4] = W.TURN
        with self.assertRaises(RuntimeError):
            W.edited_tail(ids)

    def test_lcp_counts_shorter_prefix(self):
        self.assertEqual(W.lcp([1,2],[1,2,3]), 2)
        self.assertEqual(W.lcp([1,2],[1,7,3]), 1)

    def oracle(self):
        def compare(a, b):
            W.need(a['full'] == b['full'], 'full state differs')
            return True
        return types.SimpleNamespace(q=types.SimpleNamespace(committed=lambda row:row['state']),
                                     full_gdn_state=types.SimpleNamespace(compare=compare))

    def row(self):
        return {'case':'reset','input_sha256':'same-input','tokens':[1,2], 'finish':'length',
                'prompt':40000,'generated':2,'state':{'target':'canonical'},'full':[30,'layers'],
                'reused':16000,'read_n':24000,'accept':0,'offered':7}

    def test_checkpoint_recovery_may_read_different_amounts(self):
        a, b = self.row(), self.row()
        b.update(reused=39996, read_n=4, accept=2, offered=3)
        self.assertTrue(W.compare_state(self.oracle(), a, b)['committed_state_equal'])

    def test_same_output_cannot_hide_changed_target_state(self):
        for key, value in (('state', {'target':'wrong'}), ('full', [29,'layers']),
                           ('tokens',[1,3]), ('input_sha256','other-input'), ('generated',3)):
            a, b = self.row(), self.row()
            b[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                W.compare_state(self.oracle(), a, b)


if __name__ == '__main__':
    unittest.main()
