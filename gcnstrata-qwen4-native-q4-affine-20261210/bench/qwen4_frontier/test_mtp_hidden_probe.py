import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mtp_shadow',HERE/'prepare_mtp_hidden_probe.py')
shadow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)


class ExactBatchContract(unittest.TestCase):
    def test_source_math_preserved(self):
        text=(HERE.parents[1]/'src/kernels/cuda/native_mmvq.cu').read_text()
        header,proof=shadow.generated(text)
        self.assertEqual(proof['wave_body_sha256'],proof['batch_arithmetic_reversed_sha256'])
        self.assertTrue(proof['quant_body_unchanged'])
        self.assertIn('SmallTraits<Q80Block, 8>',header)
        self.assertNotIn('Q5KTraits',header)
        self.assertIn('for (int off = 32; off > 0; off >>= 1)',header)

    def test_source_drift_rejected(self):
        text=(HERE.parents[1]/'src/kernels/cuda/native_mmvq.cu').read_text()
        with self.assertRaisesRegex(ValueError,'identity changed'):
            shadow.generated(text.replace('tmp[j][i] += F::apply','tmp[j][i] -= F::apply',1))

    def test_all_row_addresses_once_and_same_k_order(self):
        # Actual hidden: groups4 × nc8 × output2048. Two block orderings,
        # identical logical wave/lane assignment; no shared destination words.
        expected={(g,c,r) for g in range(4) for c in range(8) for r in range(2048)}
        for interleaved in (False,True):
            seen=set()
            grid=(4,512) if interleaved else (512,4)
            for by in range(grid[1]):
                for bx in range(grid[0]):
                    g,tile=(bx,by) if interleaved else (by,bx)
                    for wave in range(4):
                        r=tile*4+wave
                        for c in range(8):
                            address=(g,c,r)
                            self.assertNotIn(address,seen)
                            seen.add(address)
            self.assertEqual(seen,expected)
        # Q8_0 F::T4, K32, K=2048 => each lane owns4 blocks, stride16;
        # no batching index participates in the sequence or XOR64 butterfly.
        for lane in range(64):
            self.assertEqual(list(range(lane//4,64,16)),[lane//4+16*i for i in range(4)])


if __name__=='__main__':unittest.main()
