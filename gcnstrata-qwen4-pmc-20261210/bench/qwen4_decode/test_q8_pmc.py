#!/usr/bin/env python3
import copy
import unittest
from run_q8_pmc import counter_rows, GROUPS


def records(group='hbm', width=8, R=1, lds=True):
    kernel = 'void native_mmvq_wave' + ('_lds' if lds else '') + '_kernel<8, ' + str(width) + ', ' + str(R) + '>(void const*)'
    rows = []
    for dispatch in range(20, 28):
        for name in GROUPS[group]:
            value = 5 if '32B' in name else 10
            rows.append(dict(Dispatch_Id=str(dispatch), Kernel_Name=kernel, Counter_Name=name, Counter_Value=str(value)))
    return rows


class CounterTests(unittest.TestCase):
    def test_both_hbm_interfaces(self):
        actual = counter_rows(records(), 'hbm', 8, 1, True)
        self.assertEqual(len(actual), 8)
        self.assertTrue(all(x['read_bytes_total'] == 960 for x in actual))
        self.assertTrue(all(x['read_bytes_ea'] == x['read_bytes_ea1'] == 480 for x in actual))

    def test_per_se_instances(self):
        rows = records('sq', 5, 2, False)
        expanded = []
        for row in rows:
            if row['Counter_Name'] == 'SQ_WAVES_sum': expanded.append(row)
            else:
                for se in range(4): expanded.append(dict(row, Counter_Name=row['Counter_Name'] + '[DIMENSION_SHADER_ENGINE=' + str(se) + ']'))
        actual = counter_rows(expanded, 'sq', 5, 2, False)
        self.assertTrue(all(x['values']['SQ_INSTS_VALU'] == 40 and x['record_counts']['SQ_INSTS_VALU'] == 4 for x in actual))

    def test_all_three_groups(self):
        for group in GROUPS:
            self.assertEqual(len(counter_rows(records(group), group, 8, 1, True)), 8)

    def test_missing_or_extra_dispatch(self):
        for rows in (records()[:-4], records() + [dict(x, Dispatch_Id='99') for x in records()[:4]]):
            with self.assertRaisesRegex(RuntimeError, 'eight complete'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_missing_counter(self):
        with self.assertRaisesRegex(RuntimeError, 'eight complete'): counter_rows(records()[:-1], 'hbm', 8, 1, True)

    def test_nonfinite_negative(self):
        for value in ('nan', 'inf', '-1'):
            rows = records(); rows[0]['Counter_Value'] = value
            with self.assertRaisesRegex(RuntimeError, 'Nonfinite/negative'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_wrong_kernel_width_rows_or_lds(self):
        for width, R, lds in ((5,1,True), (8,2,True), (8,1,False)):
            with self.assertRaisesRegex(RuntimeError, 'template differs'): counter_rows(records(), 'hbm', width, R, lds)
        rows=records();rows[0]['Kernel_Name']='q8_pmc_evict_kernel'
        with self.assertRaisesRegex(RuntimeError, 'template differs'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_unknown_counter(self):
        rows=records();rows[0]['Counter_Name']='TCC_EA_RDREQ_32B_sum_fake'
        with self.assertRaisesRegex(RuntimeError, 'Unexpected counter'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_bad_subset(self):
        rows=records();rows[0]['Counter_Value']='100'
        with self.assertRaisesRegex(RuntimeError, 'subset'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_zero_waves(self):
        rows=records('lds');rows[0]['Counter_Value']='0'
        with self.assertRaisesRegex(RuntimeError, 'No waves'): counter_rows(rows, 'lds', 8, 1, True)

    def test_duplicate_record(self):
        rows=records();rows.append(copy.deepcopy(rows[0]))
        with self.assertRaisesRegex(RuntimeError, 'Duplicate'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_mixed_aggregate_and_instances(self):
        rows=records();rows.append(dict(rows[0], Counter_Name=rows[0]['Counter_Name']+'[0]'))
        with self.assertRaisesRegex(RuntimeError, 'Mixed aggregate'): counter_rows(rows, 'hbm', 8, 1, True)

    def test_unknown_schema(self):
        rows=records();del rows[0]['Dispatch_Id']
        with self.assertRaisesRegex(RuntimeError, 'schema'): counter_rows(rows, 'hbm', 8, 1, True)


if __name__ == '__main__': unittest.main()
