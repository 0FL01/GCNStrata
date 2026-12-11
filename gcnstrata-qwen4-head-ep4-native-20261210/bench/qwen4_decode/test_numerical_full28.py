"""Fixed-input accounting accepts a new target but refuses changed work/pins."""
import copy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qualify_numerical_full28 as full
import qualify_spec as gate


class NumericalFull28Test(unittest.TestCase):
    def fixtures(self):
        sources = [dict(effective_cap=2, request_sha256='a' * 64) for _ in range(28)]
        rows = [dict(corpus_index=i, request_sha256='a' * 64, frozen_generated_cap=2,
                     case='agentops/' + str(i), input_sha256='b' * 64,
                     prompt=10, reused=0, read_n=10, tokens=[1, 2], generated=2,
                     finish='length', pp_ms=1.0, tg_ms=1.0) for i in range(28)]
        return rows, copy.deepcopy(rows), sources

    def compare(self, left, right, sources):
        return full.compare_rows(left, right, sources, gate.numerical_policy.compare_work)

    def test_new_target_ids_are_observed_not_rejected(self):
        left, right, sources = self.fixtures()
        right[0]['tokens'] = [3, 4]
        checks = self.compare(left, right, sources)
        self.assertEqual(len(checks), 28)
        self.assertFalse(checks[0]['output_ids_equal_diagnostic'])
        self.assertTrue(checks[0]['generated_work_equal_diagnostic'])
        self.assertTrue(all(not c['task_quality_claim'] for c in checks))

    def test_early_eos_work_difference_is_explicit(self):
        left, right, sources = self.fixtures()
        right[0].update(tokens=[3], generated=1, finish='stop')
        check = self.compare(left, right, sources)[0]
        self.assertFalse(check['generated_work_equal_diagnostic'])
        self.assertFalse(check['finish_equal_diagnostic'])
        self.assertEqual(check['request_cap'], 2)

    def test_inventory_order_identity_and_budget_refusals(self):
        mutations = [lambda r: r.pop(), lambda r: r.reverse(),
                     lambda r: r[0].update(request_sha256='c' * 64),
                     lambda r: r[0].update(frozen_generated_cap=3)]
        for mutate in mutations:
            left, right, sources = self.fixtures()
            mutate(right)
            with self.subTest(mutation=mutate), self.assertRaises(RuntimeError):
                self.compare(left, right, sources)

    def test_prefill_output_accounting_and_clock_refusals(self):
        for delta in [dict(read_n=9), dict(reused=1), dict(input_sha256='c' * 64),
                      dict(generated=1), dict(tokens=[1, 2, 3], generated=3),
                      dict(tg_ms=0), dict(pp_ms=float('nan'))]:
            left, right, sources = self.fixtures()
            right[0].update(delta)
            with self.subTest(delta=delta), self.assertRaises(RuntimeError):
                self.compare(left, right, sources)


if __name__ == '__main__':
    unittest.main()
