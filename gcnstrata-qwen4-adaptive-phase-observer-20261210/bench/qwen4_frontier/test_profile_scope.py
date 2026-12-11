"""Regression for the actual cache0/no-state observer failure; no GPU required."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('profile_native', Path(__file__).with_name('profile_native.py'))
p = importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

class ScopeTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {'env': {'STRATA_QWEN4_MTP_PREFILL8':'1'}, 'args': ['--prefill-pipe','512','--prompt-cache','0']}

    def test_production_trace_keeps_cache_zero_without_state_observers(self):
        env, args, state = p.resolve_arm(self.cfg, {'env':{'STRATA_PREFILL_TIMING':'1'}})
        self.assertFalse(state);self.assertEqual(args, self.cfg['args'])
        self.assertFalse(set(env) & set(p.q.STATE_ENV))

    def test_state_comparison_uses_the_same_explicit_qualification_cache(self):
        for observer in ({}, {'STRATA_MTP_PREFILL_PROFILE':'middle'}):
            env, args, state = p.resolve_arm(self.cfg, {'state':True, 'env':observer})
            self.assertTrue(state)
            for key, value in p.q.CACHE_ARGS.items():
                self.assertEqual(args[args.index(key)+1], str(value))
            self.assertTrue(all(env[k] == v for k,v in p.q.STATE_ENV.items()))

    def test_cache_zero_cannot_be_silently_treated_as_owner_hash_gate(self):
        with self.assertRaisesRegex(RuntimeError, 'Cache0 trace'):
            p.resolve_arm(self.cfg, {'env':{'STRATA_STATE_HASH':'1'}})
        with self.assertRaisesRegex(RuntimeError, 'explicit boolean'):
            p.resolve_arm(self.cfg, {'state':'true'})

    def test_cross_scope_trajectory_gate_still_rejects_changed_tokens(self):
        a={'case':'cold/2','input_sha256':'x','tokens':[1,2],'finish':'length','prompt':2,
           'reused':0,'read_n':2,'accept':1,'offered':2}
        self.assertFalse(p.trajectory_compare(a, dict(a))['committed_state_compared'])
        with self.assertRaisesRegex(RuntimeError, 'tokens'):
            p.trajectory_compare(a, dict(a,tokens=[1,3]))

if __name__ == '__main__':
    unittest.main()
