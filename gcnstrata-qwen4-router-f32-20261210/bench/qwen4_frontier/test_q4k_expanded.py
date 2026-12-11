#!/usr/bin/env python3
"""CPU-only proof using the actual pinned original and candidate function bodies.

QWEN4_MMQ_SOURCE selects the retained five-file GGML header bundle. No GPU,
HIP compiler or model execution is used. The C++ harness simulates thread
coordinates, compares LDS words and runs the original integer/floating folds.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from prepare_wave8_headers import PINS

HERE = Path(__file__).resolve().parent


def function(text, name):
    found = re.search(r"(?:void|float|int)\s+" + re.escape(name) + r"\(", text)
    if not found:
        raise AssertionError("function absent: " + name)
    start = text.rfind("\n", 0, found.start()) + 1
    previous = text.rfind("\n", 0, start - 1) + 1
    if text[previous:start].startswith("template"):
        start = previous
    begin = text.index("{", found.end())
    # Pinned helpers close at column zero. Counting raw braces is incorrect
    # for alternative preprocessor branches that each open the same scope.
    indent = re.match(r"[ \t]*", text[start:]).group()
    close = re.search(r"(?m)^" + re.escape(indent) + r"}", text[begin + 1:])
    if not close:
        raise AssertionError("function terminator absent: " + name)
    end = begin + 1 + close.end()
    return text[start:end]


PRELUDE = r'''
#include "q4k_expanded_layout.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
namespace ex=strata::prefill::mmq::probe::expanded;
struct dim {int x=0,y=0,z=0;};
static dim threadIdx,blockIdx;
struct half2 {std::uint16_t x,y;};
struct float2 {float x,y;};
static_assert(sizeof(half2)==4);
static float2 __half22float2(half2 h) {
    return {float(std::bit_cast<_Float16>(h.x)),float(std::bit_cast<_Float16>(h.y))};
}
struct block_q4_K {half2 dm;std::uint8_t scales[12],qs[128];};
static_assert(sizeof(block_q4_K)==144 && offsetof(block_q4_K,qs)==16);
enum ggml_type {GGML_TYPE_Q4_K=12};
constexpr int ggml_cuda_get_physical_warp_size(){return 64;}
constexpr int ggml_cuda_mmq_get_nthreads(ggml_type,int,bool){return 256;}
constexpr int ggml_cuda_mmq_get_I(ggml_type,int j,bool){return j==8||j==24?64:128;}
constexpr int ggml_cuda_mmq_get_sram_stride(ggml_type,int,bool){return 0;}
struct tile_x_sizes {int qs,dm,sc;};
constexpr tile_x_sizes mmq_get_dp4a_tile_x_sizes(ggml_type,int i){return {i*33,i,i*4+i/8};}
#define MMQ_ITER_K 256
#define MMQ_TILE_NE_K 32
#define MMQ_TILE_Y_K 36
#define QR4_K 2
#define QR5_K 2
#define QI4_K 32
#define QI8_1 8
#define VDR_Q4_K_Q8_1_MMQ 8
#define VDR_Q5_K_Q8_1_MMQ 8
using std::min;
static int get_int_b4(const std::uint8_t* p,int i){int v;std::memcpy(&v,p+4*i,4);return v;}
static int ggml_cuda_dp4a(int a,int b,int s){
    for(int i=0;i<4;++i) s+=int(std::int8_t(std::uint32_t(a)>>(8*i)))*int(std::int8_t(std::uint32_t(b)>>(8*i)));
    return s;
}
struct Q4KExpandedLayer {
    void* codes=nullptr;std::size_t capacity=0;const void* original=nullptr;
    std::size_t expert_stride=0,original_bytes=0;std::uint64_t active[4]={};
};
'''

HARNESS = r'''
static std::uint32_t rng=0x83d125a9;
static std::uint32_t random_word(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static void lane(int value){threadIdx={value%64,value/64,0};}
constexpr std::uint32_t guard=0xdeadc0deu;
static std::size_t tile_words=0,fold_words=0;

template<int J> static void check_tile_and_fold(const std::vector<block_q4_K>& native,const std::vector<std::uint32_t>& stage,int row0) {
    constexpr int I=ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K,J,false);
    constexpr auto txs=mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_K,I);
    constexpr int n=txs.qs+txs.dm+txs.sc;
    std::vector<int> stock(n+2,int(guard)),candidate(n+2,int(guard)),direct(n+2,int(guard));
    std::array<std::array<float,J*I/256>,256> a{},b{},c{};
    std::vector<int> y(((J*36+255)/256)*256);
    for(int block=0;block<8;++block) {
        for(int t=0;t<256;++t){lane(t);ggml_cuda_mmq_load_tiles_q4_K<GGML_TYPE_Q4_K,J,false>(reinterpret_cast<const char*>(native.data()),stock.data()+1,row0*8+block,I-1,8);}
        for(int t=0;t<256;++t){lane(t);load_metadata<J>(reinterpret_cast<const char*>(native.data()),candidate.data()+1,row0,block);lane(t);load_metadata<J>(reinterpret_cast<const char*>(native.data()),direct.data()+1,row0,block);}
        assert(std::memcmp(stock.data()+1+txs.qs,candidate.data()+1+txs.qs,(txs.dm+txs.sc)*4)==0);
        for(int phase=0;phase<2;++phase) {
            for(int t=0;t<256;++t){lane(t);load_half<J>(stage.data(),candidate.data()+1,row0,block,phase);lane(t);load_half_packed<J>(reinterpret_cast<const char*>(native.data()),direct.data()+1,row0,block,phase);}
            for(int row=0;row<I;++row) for(int word=0;word<32;++word) {
                const int cw=phase*32+word,pw=ex::source_packed_word(cw);
                const auto original=std::uint32_t(stock[1+row*33+pw]);
                assert(std::uint32_t(candidate[1+row*33+word])==ex::code_word_from_packed(original,cw));
                assert(direct[1+row*33+word]==candidate[1+row*33+word]);
                ++tile_words;
            }
            assert(std::memcmp(stock.data()+1+txs.qs,candidate.data()+1+txs.qs,(txs.dm+txs.sc)*4)==0);
            assert(std::memcmp(candidate.data(),direct.data(),(n+2)*4)==0);
            for(int row=0;row<J;++row) {
                for(int s=0;s<4;++s) {
                    half2 h{std::uint16_t(0x2800+(random_word()%0x1800)),std::uint16_t((random_word()&0x8000)|0x3400|(random_word()%0x400))};
                    std::memcpy(&y[row*36+s],&h,4);
                }
                for(int k=4;k<36;++k)y[row*36+k]=int(random_word());
            }
            for(int t=0;t<256;++t){lane(t);ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a<GGML_TYPE_Q4_K,J,false>(stock.data()+1,y.data(),a[t].data(),phase*32);}
            for(int t=0;t<256;++t){lane(t);dot_half<J>(candidate.data()+1,y.data(),b[t].data(),phase);}
            for(int t=0;t<256;++t){lane(t);dot_half<J>(direct.data()+1,y.data(),c[t].data(),phase);}
            assert(std::memcmp(a.data(),b.data(),sizeof(a))==0);
            assert(std::memcmp(a.data(),c.data(),sizeof(a))==0);
            fold_words+=I*J;
            assert(std::uint32_t(stock.front())==guard && std::uint32_t(stock.back())==guard);
            assert(std::uint32_t(candidate.front())==guard && std::uint32_t(candidate.back())==guard);
            assert(std::uint32_t(direct.front())==guard && std::uint32_t(direct.back())==guard);
        }
    }
    for(auto& per_thread:a) for(float value:per_thread)assert(std::isfinite(value));
}

int main() {
    std::vector<block_q4_K> native(ex::rows*8);
    for(auto& block:native) {
        block.dm={std::uint16_t(0x2800+random_word()%0x1800),std::uint16_t(0x2800+random_word()%0x1800)};
        for(auto& v:block.scales)v=std::uint8_t(random_word());
        for(auto& v:block.qs)v=std::uint8_t(random_word());
    }
    const auto original=native;
    std::vector<std::uint32_t> stage(ex::bytes_per_expert/4+2,guard);
    Q4KExpandedLayer layer{stage.data()+1,ex::layer_bytes,native.data(),ex::native_gu_bytes,native.size()*144,{1,0,0,0}};
    for(int block=0;block<256;++block) for(int t=0;t<256;++t){blockIdx={block,0,0};threadIdx={t,0,0};expand_codes(layer);}
    assert(std::memcmp(native.data(),original.data(),native.size()*sizeof(block_q4_K))==0);
    std::size_t words=0;
    for(int block=0;block<ex::rows*8;++block) for(int word=0;word<64;++word) {
        std::uint32_t wanted=0;
        for(int byte=0;byte<4;++byte) {
            // Independent scalar native value order, not the word-layout helper.
            const int element=word*4+byte;
            const auto packed=native[block].qs[(element/64)*32+element%32];
            const auto value=(packed>>(element%64>=32?4:0))&15;
            wanted|=std::uint32_t(value)<<(byte*8);
        }
        assert(stage[1+std::size_t(block)*64+word]==wanted);++words;
    }
    assert(stage.front()==guard && stage.back()==guard);
    Q4KExpandedLayer inactive{};
    blockIdx={0,1,0};threadIdx={0,0,0};expand_codes(inactive); // inactive returns before touching null payloads
    std::vector<std::uint32_t> payload(stage.begin()+1,stage.end()-1);
#define CHECK_EDGES(J) check_tile_and_fold<J>(native,payload,0);check_tile_and_fold<J>(native,payload,ex::rows-ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K,J,false))
    CHECK_EDGES(8);CHECK_EDGES(16);CHECK_EDGES(24);CHECK_EDGES(32);
    CHECK_EDGES(40);CHECK_EDGES(48);CHECK_EDGES(64);
#undef CHECK_EDGES
    std::vector<int> witness(128*33,int(guard));
    native[0].qs[0]^=1;
    for(int t=0;t<256;++t){lane(t);load_half_packed<64>(reinterpret_cast<const char*>(native.data()),witness.data(),0,0,0);}
    assert(std::uint32_t(witness[0])!=payload[0]);native[0].qs[0]^=1;
    assert(std::memcmp(native.data(),original.data(),native.size()*144)==0);
    // Exhaust every possible packed byte in every byte lane and nibble position.
    std::size_t exhaustive=0;
    for(int value=0;value<256;++value)for(int byte=0;byte<4;++byte)for(int word=0;word<32;++word) {
        const auto p=std::uint32_t(value)<<(byte*8);
        assert(((ex::low_codes(p)>>(byte*8))&255)==std::uint32_t(value&15));
        assert(((ex::high_codes(p)>>(byte*8))&255)==std::uint32_t(value>>4));
        assert(ex::source_packed_word(ex::low_word(word))==word);
        assert(ex::source_packed_word(ex::low_word(word)+8)==word);++exhaustive;
    }
    // Boundary mapping covers all layer experts/rows/blocks without allocating 512 MiB.
    assert(ex::stage_word(255,1023,7,63)==ex::layer_bytes/4-1);
    // Numerical negative witnesses: changed code and lost min fold must differ.
    int packed[8]={},codes[16]={},u[16];std::fill(std::begin(u),std::end(u),0x01010101);
    const std::uint8_t scale[2]={1,1},mins[2]={1,1};
    const half2 dm{0x3c00,0x3c00},ds[2]={{0x3c00,0x3c00},{0x3c00,0x3c00}};
    const auto exact=vec_dot_q4_K_q8_1_impl_mmq(packed,u,scale,mins,dm,ds);
    assert(exact==vec_dot_q5_K_q8_1_impl_mmq(codes,u,scale,mins,dm,ds));
    codes[0]=1;assert(exact!=vec_dot_q5_K_q8_1_impl_mmq(codes,u,scale,mins,dm,ds));
    codes[0]=0;const std::uint8_t wrong_min[2]={0,0};
    assert(exact!=vec_dot_q5_K_q8_1_impl_mmq(codes,u,scale,wrong_min,dm,ds));
    std::printf("{\"stage_words\":%zu,\"LDS_code_words\":%zu,\"LDS_only_code_words\":%zu,\"ordered_fold_output_words\":%zu,\"ordered_LDS_only_fold_output_words\":%zu,\"exhaustive_byte_cases\":%zu,\"negative_witnesses\":3,\"HIP_compile\":false,\"GPU_execution\":false}\n",words,tile_words,tile_words,fold_words,fold_words,exhaustive);
}
'''


class ExpandedProofTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("QWEN4_MMQ_SOURCE")
        if not value:
            raise unittest.SkipTest("QWEN4_MMQ_SOURCE must identify the retained pinned original headers")
        cls.source = Path(value)
        cls.original = {name: (cls.source/name).read_text() for name in PINS}
        for name, expected in PINS.items():
            assert hashlib.sha256((cls.source/name).read_bytes()).hexdigest() == expected, name
        cls.candidate = (HERE/"mmq_expanded_probe.cu").read_text()

    def test_original_helper_fp32_body_diff_is_only_unpack_load(self):
        q4 = function(self.original["vecdotq.cuh"], "vec_dot_q4_K_q8_1_impl_mmq")
        q5 = function(self.original["vecdotq.cuh"], "vec_dot_q5_K_q8_1_impl_mmq")
        q4 = q4.replace("vec_dot_q4_K", "vec_dot_q5_K").replace("QR4_K", "QR5_K").replace("VDR_Q4_K", "VDR_Q5_K")
        q4 = q4.replace("(v[j] >> (4*i)) & 0x0F0F0F0F", "v[i*QI8_1 + j]")
        self.assertEqual(q4, q5)
        for ty in (4, 5):
            self.assertRegex(self.original["vecdotq.cuh"], r"#define VDR_Q%d_K_Q8_1_MMQ\s+8" % ty)

    def test_actual_bodies_cpu_LDS_stage_and_ordered_fold_equivalence(self):
        bodies = [function(self.original["mmq-load-tiles.cuh"], "unpack_scales_q45_K"),
            function(self.original["vecdotq.cuh"], "vec_dot_q4_K_q8_1_impl_mmq"),
            function(self.original["vecdotq.cuh"], "vec_dot_q5_K_q8_1_impl_mmq"),
            function(self.original["mmq-load-tiles.cuh"], "ggml_cuda_mmq_load_tiles_q4_K"),
            function(self.original["mmq-vec-dot.cuh"], "ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a")]
        bodies += [function(self.candidate, name) for name in ("expand_codes", "load_half", "load_half_packed", "load_metadata", "dot_half")]
        with tempfile.TemporaryDirectory(prefix="q4k-expanded-cpu-") as tmp:
            cpp, exe = Path(tmp)/"proof.cpp", Path(tmp)/"proof"
            cpp.write_text(PRELUDE+"\n".join(bodies)+HARNESS)
            subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                "-Wno-unknown-pragmas", "-Wno-unused-variable", "-I", str(HERE), str(cpp), "-o", str(exe)], check=True)
            result = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["stage_words"], 524288)
            self.assertEqual(receipt["exhaustive_byte_cases"], 32768)
            self.assertEqual(receipt["negative_witnesses"], 3)
            self.assertEqual(receipt["LDS_only_code_words"],786432)
            self.assertEqual(receipt["ordered_LDS_only_fold_output_words"],884736)
            print("CPU_BODY_PROOF " + json.dumps(receipt, sort_keys=True), flush=True)

    def test_original_tile_shapes_and_LDS_are_preserved(self):
        table = self.original["mmq-config-gcn.cuh"]
        for j, i in ((8,64),(16,128),(24,64),(32,128),(40,128),(48,128),(64,128)):
            self.assertRegex(table, r"CASE\(GGML_TYPE_Q4_K,\s*256,\s*2,\s*%d,\s*%d,.*false, false\);" % (i,j))
            x = (i*33+i+i*4+i//8)*4
            y = ((j*36+255)//256)*256*4
            if j == 64:
                self.assertEqual(j*4+x+y, 28992)
                self.assertEqual(j*4+x+y+i*32*4, 45376)

    def test_pinned_shadow_unchanged_and_drift_rejected_before_output(self):
        with tempfile.TemporaryDirectory(prefix="q4k-expanded-shadow-") as tmp:
            base = Path(tmp); src=base/"source"; src.mkdir()
            for name in PINS:
                shutil.copyfile(self.source/name,src/name)
            out=base/"good"
            command=[sys.executable,str(HERE/"prepare_expanded_headers.py"),"--source",str(src),"--output",str(out)]
            subprocess.run(command,check=True,capture_output=True)
            for name, expected in PINS.items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),expected)
            for index,name in enumerate(PINS):
                original=(src/name).read_bytes();(src/name).write_bytes(original+b"\n// CPU drift witness\n")
                bad=base/("bad%d"%index)
                result=subprocess.run(command[:-1]+[str(bad)],capture_output=True)
                self.assertNotEqual(result.returncode,0);self.assertFalse(bad.exists())
                (src/name).write_bytes(original)

    def test_expansion_is_inside_each_chain_and_targets_are_isolated(self):
        host=(HERE/"mmq_real_probe.cpp").read_text()
        body=function(host,"run")
        self.assertLess(body.index("expand_q4k_gu("),body.index("quantize_scatter("))
        self.assertIn("q4k_expanded",body)
        self.assertNotIn("cudaEvent",body)
        timed=host[host.index("for(int i=-3;i<iters;i++)"):]
        self.assertLess(timed.index("cudaEventRecord(e0)"),timed.index("dev.run(l,"))
        self.assertLess(timed.index("dev.run(l,"),timed.index("cudaEventRecord(e1)"))
        self.assertLess(timed.index("cudaEventSynchronize(e1)"),timed.index("timed_expansion=dev.expansion_integrity(l)"))
        cmake=(HERE.parents[1]/"CMakeLists.txt").read_text()
        self.assertIn("add_executable(qwen4_mmq_expanded_probe EXCLUDE_FROM_ALL",cmake)
        self.assertEqual(cmake.count("bench/qwen4_frontier/mmq_expanded_probe.cu"),2)
        self.assertNotIn("target_sources(strata ",cmake[cmake.index("set(_qwen4_expanded_shadow"):cmake.index("if(STRATA_GLIBC_COMPAT_SQRTF)",cmake.index("set(_qwen4_expanded_shadow"))])

    def test_expanded_host_macro_syntax_closure_without_allocating_or_running(self):
        from test_mmq_oracle import CUDA, ROOT
        with tempfile.TemporaryDirectory(prefix="q4k-expanded-host-syntax-") as tmp:
            folder=Path(tmp);(folder/"cuda_runtime.h").write_text(CUDA)
            result=subprocess.run(["g++","-std=c++20","-O0","-Wall","-Wextra","-Werror","-fsyntax-only",
                "-DSTRATA_QWEN4_MMQ_EXPANDED_PROBE=1","-I",str(folder),"-I",str(ROOT/"include"),
                "-I",str(HERE),str(HERE/"mmq_real_probe.cpp")],text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_lds_loader_does_not_reference_global_staging(self):
        loader=function(self.candidate,"load_half_packed")
        self.assertNotIn("layer",loader)
        self.assertNotIn("codes",loader)
        self.assertIn("get_int_b4(bx->qs,phase*16+word)",loader)
        self.assertIn("if constexpr(FromGlobal)",self.candidate)
        self.assertIn("return run_codes(p,layer,stream,false)",self.candidate)
        host=(HERE/"mmq_real_probe.cpp").read_text()
        self.assertIn("if(q4k_expanded) {\n                // Every global candidate sample/replay pays expansion.",host)

    def test_actual_retained_route_cost_witness(self):
        import q4k_expanded_cost as cost
        import struct
        value=os.environ.get("QWEN4_Q4K_ROUTE_FILE")
        if not value:
            self.skipTest("QWEN4_Q4K_ROUTE_FILE enables the retained actual routing witness")
        path=Path(value)
        self.assertEqual(cost.sha(path),cost.ROUTING_SHA)
        routes=struct.unpack("<20480i",path.read_bytes())
        full=cost.route_cost(routes,2560,"full")
        self.assertEqual(full["active_experts"],230)
        self.assertEqual(full["selected_J_groups"][64],6)
        self.assertEqual(full["live_GU_CTAs"],4312)
        self.assertEqual(full["stock_QS_load_source_bytes"],475*2**20)
        self.assertEqual(full["expand_read_source_bytes"],230*2**20)
        self.assertEqual(full["expand_write_source_bytes"],460*2**20)
        self.assertEqual(full["extra_no_cache_source_bytes"],1165*2**20)
        self.assertEqual(cost.route_cost(routes,2560,"id")["live_GU_CTAs"],3768)
        self.assertEqual(cost.route_cost(routes,512,"full")["active_experts"],184)


if __name__ == "__main__":
    unittest.main()
