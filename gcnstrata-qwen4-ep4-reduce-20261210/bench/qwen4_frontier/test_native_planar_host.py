#!/usr/bin/env python3
"""Exercise the actual new host adapter with CPU-only mocked CUDA/MMQ.

The model file is sparse synthetic zeros, with true Q5/Q6 byte extents. This
tests command, guard, immutable-auxiliary and fullword-oracle control flow;
it does not measure or simulate numerical GPU performance.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import test_mmq_oracle as original

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


class NativePlanarHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix="qwen4-native-planar-host-")
        cls.folder=Path(cls.tmp.name)
        cuda=original.CUDA.replace("struct cudaDeviceProp { char name[64]; };",
                                   "struct cudaDeviceProp { char name[64]; char gcnArchName[64]; };")
        cuda=cuda.replace('std::strcpy(p->name,"CPU mock, not a GPU");',
                          'std::strcpy(p->name,"CPU mock, not a GPU");std::strcpy(p->gcnArchName,"gfx906");')
        (cls.folder/"cuda_runtime.h").write_text(cuda)
        backend=original.BACKEND.replace('size_t matrix_bytes(int,int64_t,int64_t){return 128;}',
            'size_t matrix_bytes(int type,int64_t rows,int64_t cols){return rows*(cols/256)*(type==13?176:type==14?210:144);}')
        backend=backend.replace('  Context c;c.run(r.product,nullptr);',
            '  auto p=r.product;WeightTab tab;for(int i=0;i<p.n;++i)tab.p[i]=r.weights[i];p.tab=&tab;Context c;c.run(p,nullptr);')
        backend+="""
#include "mmq_native_planar_probe.hpp"
namespace strata::prefill::mmq::probe {
void run_q6_native_planar_bucketed(const BucketRequest& r,const Q6NativePlanarLayer& layer,void* stream,BucketReceipt* receipt) {
  mock::require(r.product.type==14 && r.product.w_rows==2048 && r.product.w_cols==512);
  mock::require(layer.plane_bytes==planar::q6_layer_bytes && mock::fits(layer.planes,layer.plane_bytes));
  run_bucketed(r,stream,receipt);
  const char* fault=std::getenv("MMQ_MOCK_FAULT");
  if(fault&&!std::strcmp(fault,"mutate_aux"))const_cast<uint8_t*>(static_cast<const uint8_t*>(layer.planes))[0]=1;
  if(fault&&!std::strcmp(fault,"guard_aux"))const_cast<uint8_t*>(static_cast<const uint8_t*>(layer.planes))[-1]=0;
}
}
"""
        (cls.folder/"backend.cpp").write_text(backend)
        cls.binary=cls.folder/"probe"
        command=["g++","-std=c++20","-O2","-Wall","-Wextra","-Werror","-DGGML_USE_HIP=1",
                 "-DSTRATA_QWEN4_MMQ_BUCKET_PROBE=1","-I",str(cls.folder),"-I",str(ROOT/"include"),"-I",str(HERE),
                 str(HERE/"mmq_native_planar_probe.cpp"),str(cls.folder/"backend.cpp"),"-o",str(cls.binary)]
        result=subprocess.run(command,capture_output=True,text=True)
        if result.returncode:raise AssertionError(result.stderr)
        weights=cls.folder/"synthetic-weights.bin"
        with weights.open("wb") as f:f.truncate(589299712)
        cls.meta=cls.folder/"synthetic.meta"
        cls.meta.write_text(f"QWEN4_MMQ_META_V1\n13 14 2048 512 256\n{weights}\n0 184549376 369098752\n")
        cls.capture=cls.folder/"synthetic.capture"
        cls.capture.write_bytes(struct.pack("<3q",1,2048,8)+struct.pack("<2048f",*([1.]*2048))+struct.pack("<8i",*range(8)))

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def invoke(self,arm="planar",fault=None,extra=None):
        env={k:v for k,v in os.environ.items() if not k.startswith("STRATA_") and not k.startswith("MMQ_MOCK_")}
        env.update({"STRATA_MMQ_KQ":"1","STRATA_MMQ_QWEN4_RESIDENT":"1","STRATA_MMQ_QWEN4_COMPACT":"0"})
        if fault:env["MMQ_MOCK_FAULT"]=fault
        if extra:env.update(extra)
        return subprocess.run([str(self.binary),str(self.meta),str(self.capture),"1","1",arm],env=env,capture_output=True,text=True,timeout=40)

    def test_01_both_arms_report_dispatch_and_full_payload_integrity(self):
        for arm in ("control","planar"):
            with self.subTest(arm=arm):
                r=self.invoke(arm)
                self.assertEqual(r.returncode,0,r.stderr)
                row=json.loads(r.stdout)
                self.assertTrue(row["exact"])
                self.assertEqual(row["q6_native_planar_applied_down_launches"],0 if arm=="control" else 1)
                self.assertEqual(row["auxiliary_bytes"],228589568)
                self.assertEqual(row["auxiliary_initializations"],1)
                self.assertEqual(row["per_chain_repack_launches"],0)
                self.assertGreater(row["auxiliary_initialization"]["wall_ms"],0)
                for stage in ("timed_integrity","replay_integrity"):
                    integrity=row[stage]
                    self.assertTrue(integrity["exact"])
                    self.assertEqual(integrity["guard_allocations"],14)
                    self.assertEqual(integrity["guard_words_checked"],1792)
                    entry=[v for v in integrity["inputs"] if v["name"]=="q6_native_planar"]
                    self.assertEqual(len(entry),1)
                    self.assertEqual(entry[0]["bytes"],228589568)
                    self.assertEqual(entry[0]["different_bytes"],0)
                self.assertIn("timed_memsets=0",r.stderr)

    def test_02_changed_auxiliary_and_canary_fail(self):
        for fault in ("mutate_aux","guard_aux"):
            with self.subTest(fault=fault):
                r=self.invoke(fault=fault)
                self.assertEqual(r.returncode,2,r.stderr)
                row=json.loads(r.stdout)
                self.assertFalse(row["exact"])
                self.assertFalse(row["replay_integrity"]["exact"])
                key="input_different_bytes" if fault=="mutate_aux" else "guard_different_words"
                self.assertGreater(row["replay_integrity"][key],0)

    def test_03_gu_only_error_and_missing_down_are_detected(self):
        for fault in ("perturb_gu","skip_down"):
            with self.subTest(fault=fault):
                r=self.invoke(fault=fault)
                self.assertEqual(r.returncode,2,r.stderr)
                row=json.loads(r.stdout)
                self.assertFalse(row["exact"])
                self.assertGreater(row["gu_different"] if fault=="perturb_gu" else row["down_poison_words"],0)

    def test_04_unknown_arm_and_competing_controls_fail_before_input(self):
        r=self.invoke("not-an-arm");self.assertEqual(r.returncode,1);self.assertNotIn("MICRO",r.stdout)
        for env in ({"STRATA_MMQ_PROBE_GU_HINTS":"64"},{"STRATA_MMQ_PROBE_ORDERS":"id"},
                    {"STRATA_MMQ_PROBE_SCHEDULES":"grouped"},{"STRATA_MMQ_PROBE_Q4K_EXPAND":"1"},
                    {"STRATA_MMQ_QWEN4_RESIDENT":"0"},{"STRATA_MMQ_QWEN4_COMPACT":"1"}):
            with self.subTest(env=env):
                r=self.invoke(extra=env);self.assertEqual(r.returncode,1,r.stderr);self.assertNotIn("MICRO",r.stdout)


if __name__=="__main__":unittest.main()
