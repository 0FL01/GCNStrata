import json
import unittest

from w4a4_coeff16_component import analyze, MATH


def fixture(mode):
    bulk = mode == 'prefill'
    widths = [512] if bulk else [2,3]
    result = []
    for t in widths:
        for r in range(3):
            result.append(dict(kind='timing', T=t, round=r, iterations=8 if bulk else 80,
                               order='fp32,fp16,fp16,fp32', ms=[1.0,1.01,1.02,1.01]))
        result.append(dict(kind='case',T=t,capture_T=512 if bulk else 2,layer=10,
                           dataflow='g32-bulk4' if bulk else 'g16-narrow',resident_experts=198 if bulk else 12,entries=t*8,
                           changed_words=t, max_abs=0.005,nrmse=0.001,synthetic_common_combine=bulk,
                           oracle_both_arms=True,readback_both_banks=True,guards=True,graph_reset=True))
    count=sum(widths)*(4 if bulk else 6)
    result.append(dict(status='PASS_COEFF16_COMPONENT',math=MATH,old_expert_bytes=2359296,new_expert_bytes=1966080,
                       cpu_gu_words=count*8*1024,cpu_down_words=count*8*2048,cpu_combine_words=count*2048,cpu_a4_image_bytes=1,
                       runtime_changed=False,quality_qualified=False,capacity_qualified=False))
    return result


def text(rows): return '\n'.join(map(json.dumps,rows))


class EvidenceTest(unittest.TestCase):
    def test_matched_histories(self):
        for mode, widths in [('narrow',[2,3]),('prefill',[512])]:
            data=analyze(text(fixture(mode)),mode)
            self.assertEqual([x['T'] for x in data],widths)
            self.assertTrue(all(x['replicated_sub5pct_regression_screen'] for x in data))

    def test_regression_is_not_arithmetic_failure(self):
        data=fixture('prefill');data[1]['ms']=[1, 1.15, 1.2, 1.01]
        self.assertFalse(analyze(text(data),'prefill')[0]['replicated_sub5pct_regression_screen'])

    def test_not_legacy_mmq_or_fabricated_full_coverage(self):
        for row,key,bad in [(0,'order','mmq,candidate,candidate,mmq'),(0,'ms',[1, 0, 1, 1]),
                            (3,'capture_T',2),(3,'oracle_both_arms',False),(-1,'cpu_down_words',1)]:
            data=fixture('prefill');data[row][key]=bad
            with self.assertRaises(RuntimeError): analyze(text(data),'prefill')


if __name__ == '__main__': unittest.main()
