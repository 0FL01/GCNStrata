#!/usr/bin/env python3
"""Compile/run the actual probe host flow with fake CUDA/MMQ; never opens a GPU.

The backend deliberately maps GU perturbations to unchanged down output. These
are oracle-control tests, not numerical MMQ or hardware performance evidence.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CUDA = r'''
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
struct cudaDeviceProp { char name[64]; };
struct MockEvent { bool begin; };
using cudaEvent_t=MockEvent*;
namespace mock {
struct Allocation {void* p;size_t n;};
inline std::vector<Allocation> allocations;
inline bool timing=false;
inline int events=0,destroyed=0,memsets=0,timed_memsets=0;
inline void require(bool ok) {if(!ok){std::fputs("MOCK_CUDA bounds/timing failure\n",stderr);std::exit(90);}}
inline bool fits(const void* p,size_t n) {
  const uintptr_t v=reinterpret_cast<uintptr_t>(p);
  for(const auto& a:allocations) {
    const uintptr_t start=reinterpret_cast<uintptr_t>(a.p);
    if(v>=start && v-start<=a.n && n<=a.n-(v-start))return true;
  }
  return false;
}
}
inline const char* cudaGetErrorString(int){return "mock error";}
inline int cudaMalloc(void** p,size_t n){*p=std::malloc(n);mock::require(*p!=nullptr);mock::allocations.push_back({*p,n});return 0;}
inline int cudaFree(void* p){std::free(p);return 0;}
inline int cudaMemcpy(void* d,const void* s,size_t n,int kind){
  if(kind==cudaMemcpyHostToDevice)mock::require(mock::fits(d,n));
  if(kind==cudaMemcpyDeviceToHost)mock::require(!mock::timing&&mock::fits(s,n));
  std::memcpy(d,s,n);return 0;
}
inline int cudaMemset(void* p,int value,size_t n){
  ++mock::memsets;mock::timed_memsets+=mock::timing;
  mock::require(!mock::timing&&mock::fits(p,n));std::memset(p,value,n);return 0;
}
inline int cudaGetDeviceProperties(cudaDeviceProp* p,int){std::strcpy(p->name,"CPU mock, not a GPU");return 0;}
inline int cudaDeviceSynchronize(){return 0;}
inline int cudaEventCreate(cudaEvent_t* p){*p=new MockEvent{(mock::events++%2)==0};return 0;}
inline int cudaEventRecord(cudaEvent_t p){mock::timing=p->begin;return 0;}
inline int cudaEventSynchronize(cudaEvent_t){return 0;}
inline int cudaEventElapsedTime(float* ms,cudaEvent_t,cudaEvent_t){*ms=1.f;return 0;}
inline int cudaEventDestroy(cudaEvent_t p){delete p;if(++mock::destroyed==2)std::fprintf(stderr,"MOCK_CUDA memsets=%d timed_memsets=%d\n",mock::memsets,mock::timed_memsets);return 0;}
'''
BACKEND = r'''
#include "strata/prefill/moe_mmq.hpp"
#include "mmq_bucketed_probe.hpp"
#include "mmq_i64_probe.hpp"
#include "mmq_wave8_probe.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
namespace strata::prefill::mmq {
bool fits(int,int64_t){return true;}
bool whole_tiles(int,int64_t,int){return true;}
bool qwen4_resident_requested(){const char* v=std::getenv("STRATA_MMQ_QWEN4_RESIDENT");return !v||std::strcmp(v,"0");}
bool qwen4_compact_requested(){const char* v=std::getenv("STRATA_MMQ_QWEN4_COMPACT");return v&&!std::strcmp(v,"1");}
bool qwen4_tab_fits(int,int64_t,int64_t){return true;}
size_t matrix_bytes(int,int64_t,int64_t){return 128;}
size_t q8_bytes(int64_t r,int64_t c){return r*c*144/128+128*144;}
Context::Context()=default;
Context::~Context()=default;
void iota(int32_t* p,int64_t n,void*){mock::require(mock::fits(p,n*4));for(int64_t i=0;i<n;++i)p[i]=i;}
void quantize_scatter(const float* x,const int32_t*,const int32_t*,void*,int,int64_t,int64_t,int64_t,int,void*) {
  const char* fault=std::getenv("MMQ_MOCK_FAULT");if(!fault)return;
  if((!std::strcmp(fault,"mutate_x")&&mock::timing)||!std::strcmp(fault,"mutate_reference_x"))
    const_cast<float*>(x)[0]=2.f;
}
void quantize(const float*,const int32_t*,void*,int,int64_t,int64_t,int64_t,void*,float*){}
void swiglu(const float*,float*,int64_t,int64_t,bool,void*){}
bool gather_native_group(const GatherGroup&,size_t,size_t,size_t,size_t,void*,size_t,void*,size_t,void*,size_t,void*,size_t){return true;}
void Context::run(const Product& p,void*) {
  static float* down_base=nullptr;
  const bool down=p.w_rows==2048;
  if(down&&!down_base)down_base=p.dst;
  const size_t first_row=down?size_t(p.dst-down_base)/p.ld_dst:0;
  const char* fault=std::getenv("MMQ_MOCK_FAULT");if(!fault)fault="none";
  if(p.qwen4_resident&&!down) {
    if(!std::strcmp(fault,"guard_after_gu")) {
      uint32_t zero=0;auto* at=p.dst+size_t(p.total_rows)*p.ld_dst;
      mock::require(mock::fits(at,4));std::memcpy(at,&zero,4);
    }
    if(!std::strcmp(fault,"mutate_weights")) {
      auto* at=const_cast<uint8_t*>(static_cast<const uint8_t*>(p.tab->p[0]));
      mock::require(mock::fits(at,1));*at=1;
    }
    if(!std::strcmp(fault,"q8_guard")||(!std::strcmp(fault,"q8_guard_timed_only")&&mock::timing)) {
      auto* at=const_cast<uint8_t*>(static_cast<const uint8_t*>(p.xq))+q8_bytes(p.total_rows,p.w_cols)-128*144;
      mock::require(mock::fits(at,1));*at=0;
    }
  }
  if(p.qwen4_resident&&down&&p.dst==down_base&&!std::strcmp(fault,"guard_before_down")) {
    uint32_t zero=0;mock::require(mock::fits(p.dst-1,4));std::memcpy(p.dst-1,&zero,4);
  }
  if(p.launch_receipt){auto& r=*p.launch_receipt;r={};r.i=128;r.j=8;r.threads=256;r.ctas=r.rectangular_ctas=r.useful_ctas=p.n;}
  for(int z=0;z<p.n;++z) {
    // Model the actual gathered GGML ID load before masked writeback. The
    // final short expert needs initialized allocation space beyond row R-1.
    if(!p.qwen4_resident)for(int start=p.bounds[z];start<p.bounds[z+1];start+=8)
      for(int j=0;j<8;++j){mock::require(mock::fits(p.ids+start+j,4));mock::require(p.ids[start+j]==start+j);}
    for(int r=p.bounds[z];r<p.bounds[z+1];++r)for(int c=0;c<p.w_rows;++c) {
      const bool target=p.qwen4_resident&&r==p.bounds[z]&&c==0;
      if(target&&((down&&!std::strcmp(fault,"skip_down"))||(!down&&!std::strcmp(fault,"skip_gu"))))continue;
      float value=1.f+float(first_row+p.ids[r])*8.f+float(c)*.125f;
      if(target&&!down&&!std::strcmp(fault,"perturb_gu"))value=std::nextafter(value,INFINITY);
      if(!p.qwen4_resident&&!std::strcmp(fault,"bad_reference"))value=NAN;
      float* dst=p.dst+size_t(p.ids[r])*p.ld_dst+c;mock::require(mock::fits(dst,4));*dst=value;
    }
  }
}
namespace probe {
bool try_run_q4k_i64(const Product&,void*){return false;} // Host closure, not I64 execution evidence.
bool try_run_q4k_wave8(const Product& p,void*) {
  // A synthetic dispatch switch tests only the host flow/counter/oracle.
  // It neither implements nor establishes real wave8 admission or arithmetic.
  const char* apply=std::getenv("MMQ_MOCK_WAVE8_APPLY");
  if(!apply||std::strcmp(apply,"1"))return false;
  mock::require(p.qwen4_resident&&p.w_rows==1024&&p.w_cols==2048);
  Context c;c.run(p,nullptr);
  if(p.launch_receipt){auto& r=*p.launch_receipt;r.i=128;r.j=64;r.threads=512;r.shared_bytes=30016;}
  return true;
}
void run_bucketed(const BucketRequest& r,void*,BucketReceipt* receipt){
  Context c;c.run(r.product,nullptr);
  if(receipt){*receipt={};receipt->selected_j_groups[8]=r.group_count;receipt->launches=1;receipt->ctas=receipt->rectangular_ctas=r.product.n;}
}
}
}
'''


class OracleFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="qwen4-mmq-oracle-cpu-")
        cls.folder = Path(cls.tmp.name)
        (cls.folder / "cuda_runtime.h").write_text(CUDA)
        (cls.folder / "backend.cpp").write_text(BACKEND)
        cls.binaries = {}
        for label, macro in (("ordinary", None), ("bucket", "STRATA_QWEN4_MMQ_BUCKET_PROBE"),
                             ("i64", "STRATA_QWEN4_MMQ_I64_PROBE"),
                             ("wave8", "STRATA_QWEN4_MMQ_WAVE8_PROBE")):
            binary = cls.folder / label
            cmd = ["g++", "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror",
                   "-I", str(cls.folder), "-I", str(ROOT / "include"), "-I", str(HERE)]
            if macro:
                cmd.append("-D" + macro + "=1")
            cmd += [str(HERE / "mmq_real_probe.cpp"), str(cls.folder / "backend.cpp"), "-o", str(binary)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise AssertionError(result.stderr)
            cls.binaries[label] = binary
        weights = cls.folder / "weights.mock"
        weights.write_bytes(bytes(65536))
        (cls.folder / "meta.txt").write_text(f"QWEN4_MMQ_META_V1\n12 13 2048 512 256\n{weights}\n0 16384 32768\n")
        for t in (1, 3):
            (cls.folder / f"capture{t}.mock").write_bytes(
                struct.pack("<3q", t, 2048, 8) + struct.pack("<" + "f" * (t*2048), *([1.] * (t*2048)))
                + struct.pack("<" + "i" * (t*8), *range(t*8)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_probe(self, fault="none", label="ordinary", t=1, schedules="grouped", extra_env=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_", "MMQ_MOCK_"))}
        env.update(MMQ_MOCK_FAULT=fault, STRATA_MMQ_PROBE_DEFAULT_ONLY="1",
                   STRATA_MMQ_PROBE_ORDERS="id", STRATA_MMQ_PROBE_SCHEDULES=schedules)
        env.update(extra_env or {})
        p = subprocess.run([str(self.binaries[label]), str(self.folder / "meta.txt"),
                            str(self.folder / f"capture{t}.mock"), "1"], env=env,
                           capture_output=True, text=True)
        return p, [json.loads(line) for line in p.stdout.splitlines()]

    def test_complete_writes_and_untimed_poison_all_targets(self):
        for label in self.binaries:
            with self.subTest(label=label):
                p, rows = self.run_probe(label=label)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue(rows[0]["exact"])
                self.assertEqual(rows[0]["oracle"], "poisoned_replay_gu_down_v1")
                self.assertEqual(rows[0]["gu_poison_words"], 0)
                self.assertEqual(rows[0]["integrity_oracle"], "device_canary_inputs_v1")
                self.assertEqual(rows[0]["samples_ms"], [1.0])
                for phase in ("timed_integrity", "replay_integrity"):
                    integrity = rows[0][phase]
                    self.assertTrue(integrity["exact"])
                    self.assertEqual(integrity["guard_allocations"], 13)
                    self.assertEqual(integrity["guard_words_checked"], 1664)
                    self.assertEqual(integrity["q8_guard_bytes_checked"], 36864)
                    self.assertEqual(len(integrity["inputs"]), 6)
                    self.assertTrue(all(d["expected_hash"] == d["device_hash"] and d["different_bytes"] == 0
                                        for d in integrity["inputs"]))
                self.assertIn("MOCK_CUDA memsets=10 timed_memsets=0", p.stderr)

    def test_skipped_down_write_would_pass_old_stale_check(self):
        p, rows = self.run_probe("skip_down")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(rows[0]["timed_different"], 0)
        self.assertGreater(rows[0]["different"], 0)
        self.assertGreater(rows[0]["down_poison_words"], 0)

    def test_skipped_gu_write_is_exposed_before_quantization(self):
        p, rows = self.run_probe("skip_gu")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(rows[0]["different"], 0)
        self.assertGreater(rows[0]["gu_different"], 0)
        self.assertGreater(rows[0]["gu_poison_words"], 0)

    def test_gu_one_ulp_change_hidden_by_down_is_rejected(self):
        p, rows = self.run_probe("perturb_gu")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(rows[0]["different"], 0)
        self.assertGreater(rows[0]["gu_different"], 0)
        self.assertEqual(rows[0]["gu_nonfinite"], 0)

    def test_nonfinite_reference_stops_before_measurement(self):
        p, rows = self.run_probe("bad_reference")
        self.assertEqual(p.returncode, 1)
        self.assertFalse(rows)
        self.assertIn("nonfinite or unwritten gathered oracle", p.stderr)

    def test_partial_group_global_down_and_bucket_host_closure(self):
        p, rows = self.run_probe(label="bucket", t=3, schedules="grouped,phased,bucketed")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([r["schedule"] for r in rows], ["grouped", "phased", "bucketed"])
        self.assertTrue(all(r["exact"] and r["different"] == 0 and r["gu_different"] == 0 for r in rows))
        self.assertIn("MOCK_CUDA memsets=20 timed_memsets=0", p.stderr)

    def test_wave8_is_default_off_and_wrong_targets_reject_request(self):
        p, rows = self.run_probe(label="wave8")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(rows[0]["q4k_wave8_requested"], 0)
        self.assertEqual(rows[0]["q4k_wave8_applied_gu_groups"], 0)
        for label in ("ordinary", "bucket", "i64"):
            with self.subTest(label=label):
                p, rows = self.run_probe(label=label, extra_env={"STRATA_MMQ_PROBE_Q4K_WAVE8": "1"})
                self.assertEqual(p.returncode, 1, p.stderr)
                self.assertFalse(rows)
                self.assertIn("requires the qwen4_mmq_wave8_probe target", p.stderr)

    def test_expanded_control_is_default_off_and_rejects_wrong_target(self):
        for label in self.binaries:
            with self.subTest(label=label):
                p, rows=self.run_probe(label=label)
                self.assertEqual(p.returncode,0,p.stderr)
                self.assertEqual(rows[0]["q4k_expanded_requested"],0)
                self.assertEqual(rows[0]["expansion_launches"],0)
                self.assertFalse(rows[0]["expansion_timed"])
                p, rows=self.run_probe(label=label,extra_env={"STRATA_MMQ_PROBE_Q4K_EXPAND":"1"})
                self.assertEqual(p.returncode,1)
                self.assertFalse(rows)
                self.assertIn("requires qwen4_mmq_expanded_probe",p.stderr)

    def test_lds_control_is_default_off_and_rejects_wrong_target(self):
        for label in self.binaries:
            with self.subTest(label=label):
                p, rows=self.run_probe(label=label)
                self.assertEqual(p.returncode,0,p.stderr)
                self.assertEqual(rows[0]["q4k_lds_requested"],0)
                self.assertEqual(rows[0]["q4k_lds_applied_gu_groups"],0)
                p, rows=self.run_probe(label=label,extra_env={"STRATA_MMQ_PROBE_Q4K_LDS_UNPACK":"1"})
                self.assertEqual(p.returncode,1)
                self.assertFalse(rows)
                self.assertIn("requires qwen4_mmq_expanded_probe",p.stderr)

    def test_wave8_host_dispatch_requested_and_applied_are_distinct(self):
        env = {"STRATA_MMQ_PROBE_Q4K_WAVE8": "1"}
        p, rows = self.run_probe(label="wave8", extra_env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(rows[0]["q4k_wave8_requested"], 1)
        self.assertEqual(rows[0]["q4k_wave8_applied_gu_groups"], 0)
        env["MMQ_MOCK_WAVE8_APPLY"] = "1"
        p, rows = self.run_probe(label="wave8", extra_env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(rows[0]["exact"])
        self.assertEqual(rows[0]["q4k_wave8_applied_gu_groups"], 1)
        self.assertEqual(rows[0]["gu_selected_j_groups"], {"64": 1})
        self.assertIn("MOCK_CUDA memsets=10 timed_memsets=0", p.stderr)

    def test_wave8_host_gate_rejects_other_schedules_and_invalid_flag(self):
        env = {"STRATA_MMQ_PROBE_Q4K_WAVE8": "1"}
        for schedules in ("phased", "bucketed", "grouped,phased"):
            with self.subTest(schedules=schedules):
                p, rows = self.run_probe(label="wave8", schedules=schedules, extra_env=env)
                self.assertEqual(p.returncode, 1, p.stderr)
                self.assertFalse(rows)
                self.assertIn("requires resident, rectangular, grouped mode", p.stderr)
        for setting in ({"STRATA_MMQ_QWEN4_RESIDENT": "0"}, {"STRATA_MMQ_QWEN4_COMPACT": "1"}):
            p, rows = self.run_probe(label="wave8", extra_env=env | setting)
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertFalse(rows)
            self.assertIn("requires resident, rectangular, grouped mode", p.stderr)
        for value in ("", "2", "true"):
            p, rows = self.run_probe(label="wave8", extra_env={"STRATA_MMQ_PROBE_Q4K_WAVE8": value})
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertFalse(rows)
            self.assertIn("must be 0 or 1", p.stderr)

    def test_wave8_active_host_path_keeps_original_oracle_and_gu_poison_gate(self):
        env = {"STRATA_MMQ_PROBE_Q4K_WAVE8": "1", "MMQ_MOCK_WAVE8_APPLY": "1"}
        p, rows = self.run_probe("bad_reference", label="wave8", extra_env=env)
        self.assertEqual(p.returncode, 1)
        self.assertFalse(rows)
        self.assertIn("nonfinite or unwritten gathered oracle", p.stderr)
        for fault in ("skip_gu", "perturb_gu"):
            p, rows = self.run_probe(fault, label="wave8", extra_env=env)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertEqual(rows[0]["different"], 0)
            self.assertGreater(rows[0]["gu_different"], 0)
            self.assertEqual(rows[0]["q4k_wave8_applied_gu_groups"], 1)


    def test_output_canary_corruption_rejected_with_unchanged_logical_outputs(self):
        env = {"STRATA_MMQ_PROBE_Q4K_WAVE8": "1", "MMQ_MOCK_WAVE8_APPLY": "1"}
        for fault in ("guard_after_gu", "guard_before_down"):
            with self.subTest(fault=fault):
                p, rows = self.run_probe(fault, label="wave8", extra_env=env)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertEqual(rows[0]["gu_different"], 0)
                self.assertEqual(rows[0]["different"], 0)
                self.assertFalse(rows[0]["exact"])
                self.assertGreater(rows[0]["timed_integrity"]["guard_different_words"], 0)
                self.assertGreater(rows[0]["replay_integrity"]["guard_different_words"], 0)

    def test_actual_input_mutation_rejected_even_when_output_mock_ignores_input(self):
        env = {"STRATA_MMQ_PROBE_Q4K_WAVE8": "1", "MMQ_MOCK_WAVE8_APPLY": "1"}
        for fault, name in (("mutate_weights", "weights"), ("mutate_x", "activations")):
            with self.subTest(fault=fault):
                p, rows = self.run_probe(fault, label="wave8", extra_env=env)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertEqual(rows[0]["gu_different"], 0)
                self.assertEqual(rows[0]["different"], 0)
                integrity = rows[0]["timed_integrity"]
                self.assertGreater(integrity["input_different_bytes"], 0)
                changed = next(d for d in integrity["inputs"] if d["name"] == name)
                self.assertGreater(changed["different_bytes"], 0)
                self.assertNotEqual(changed["expected_hash"], changed["device_hash"])

    def test_q8_guard_checked_before_poison_can_erase_timed_damage(self):
        p, rows = self.run_probe("q8_guard_timed_only")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(rows[0]["gu_different"], 0)
        self.assertEqual(rows[0]["different"], 0)
        self.assertGreater(rows[0]["timed_integrity"]["q8_guard_different_bytes"], 0)
        self.assertEqual(rows[0]["replay_integrity"]["q8_guard_different_bytes"], 0)
        self.assertTrue(rows[0]["replay_integrity"]["exact"])
        self.assertFalse(rows[0]["exact"])

    def test_reference_input_mutation_stops_before_measurement(self):
        p, rows = self.run_probe("mutate_reference_x")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertFalse(rows)
        self.assertIn("original input payload", p.stderr)


if __name__ == "__main__":
    unittest.main()
