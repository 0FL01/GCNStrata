"""Warm request binding and cold-seed exclusion on complete synthetic timelines."""
import unittest
import adaptive_phase_trace as a
from test_adaptive_phase_trace import fixture


def warm_fixture():
    data, requests = fixture()
    for i, row in enumerate(requests):
        row.update(corpus_index=i, reused=0 if i == 0 else 1900, generated=256+i)
    return data, requests


class WarmPhaseTest(unittest.TestCase):
    def test_only_warm_windows_enter_cost_aggregates(self):
        data, requests = warm_fixture()
        out = a.analyze(data, requests, warm=True)
        self.assertEqual(out['status'], 'VALID_ACTUAL_WARM_ADAPTIVE_T2_T3_DIAGNOSTIC')
        self.assertEqual([out['widths'][str(t)]['windows'] for t in (2, 3)], [16, 16])
        self.assertEqual(len(out['windows']), 64)  # Cold evidence retained, never relabeled.
        self.assertEqual(sum(w['cache_scope'] == 'warm' for w in out['windows']), 32)
        self.assertTrue(out['scope']['cold_seed_samples_excluded_from_aggregates'])
        self.assertEqual(len(out['layers']), 80)

    def test_actual_sequence_can_contain_more_than_two_requests(self):
        data, requests = warm_fixture()
        requests.append(dict(corpus_index=2, reused=4800, input_tokens=6000, generated=1,
                             first_width=1, raw_before_ns=requests[-1]['raw_after_ns']+1,
                             raw_after_ns=requests[-1]['raw_after_ns']+1000000, noninitial_counts=[0]*8))
        for d in data.values():
            d['meta'][0]['windows'] += 1
            d['width'][0]['seen'] += 1
        self.assertEqual(a.analyze(data, requests, warm=True)['widths']['2']['windows'], 16)

    def test_cold_samples_do_not_fill_missing_warm_coverage(self):
        data, requests = warm_fixture()
        with self.assertRaisesRegex(ValueError, 'insufficient actual warm'):
            a.analyze(data, requests, minimum_per_width=17, warm=True)

    def test_historical_cold_scope_does_not_silently_accept_new_inputs(self):
        data, requests = warm_fixture()
        with self.assertRaisesRegex(ValueError, 'frozen actual requests'):
            a.analyze(data, requests)
        requests[1]['reused'] = 0
        with self.assertRaisesRegex(ValueError, 'actual warm reuse'):
            a.analyze(data, requests, warm=True)

    def test_transformed_layer_seams_remain_mandatory(self):
        for phase in (25, 26):
            data, requests = warm_fixture()
            records = data[0]['sample']
            bad = next(s for s in records if s['window'] > 93 and s['layer'] == 0 and s['phase'] == phase)
            records.remove(bad)
            # Keep counts internally consistent: the structural full-layer
            # oracle, not just a missing-record count, must reject the gap.
            data[0]['meta'][0]['count'] -= 1
            data[0]['complete'][0]['count'] -= 1
            with self.assertRaisesRegex(ValueError, 'complete ordered main'):
                a.analyze(data, requests, warm=True)


if __name__ == '__main__': unittest.main()
