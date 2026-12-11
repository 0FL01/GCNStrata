#!/usr/bin/env python3
"""Checked bench-only copies of the current Q8_0 wave64 and Q8_1 quant code.

No runtime source is modified. The generated batch kernel differs from the
stock wave kernel only in block-to-group/row indexing and X/Y base addresses.
"""
import argparse
import hashlib
import json
from pathlib import Path

PINNED_SOURCE_SHA256 = '51e1ec894ad97e1f82776d9d496d87be9114acdff5fc6ad4c235685b3c10a579'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def declaration(text, anchor, semicolon=False):
    if text.count(anchor) != 1:
        raise ValueError('source anchor is not unique: '+anchor)
    start = text.index(anchor)
    brace = text.index('{', start)
    depth = 1
    end = brace+1
    while depth and end < len(text):
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    if depth:
        raise ValueError('unbalanced source declaration')
    if semicolon:
        if text[end:end+1] != ';':
            raise ValueError('missing declaration semicolon')
        end += 1
    return text[start:end]


def generated(text):
    if digest(text) != PINNED_SOURCE_SHA256:
        raise ValueError('native_mmvq.cu identity changed; review numerical body before updating pin')
    chunks = {}
    for name, anchor, semi in [
        ('Q80Block','struct Q80Block {',True),
        ('Q81Block','struct Q81Block {',True),
        ('warp_sum','__device__ __forceinline__ float warp_sum(float x)',False),
        ('warp_max','__device__ __forceinline__ float warp_max(float x)',False),
        ('load_int_b2','__device__ __forceinline__ int load_int_b2(const void* ptr, int i32)',False),
        ('Q80Traits','template<>\nstruct SmallTraits<Q80Block, 8>',True),
        ('quant','__launch_bounds__(QUANT_THREADS, 1)\n__global__ void native_quantize_q8_1_kernel(',False),
        ('wave','template<typename F, int NCOLS, int R>\n__launch_bounds__(256)\n__global__ void native_mmvq_wave_kernel(',False),
    ]:
        chunks[name]=declaration(text,anchor,semi)
    original = chunks['wave']
    body = original[original.index('{')+1:-1]
    oldrow = 'const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;'
    newrow = 'const int row0 = (tile * 4 + (int(threadIdx.x) >> 6)) * R;'
    if body.count(oldrow) != 1:
        raise ValueError('unexpected stock row mapping')
    arithmetic = body.replace(oldrow,newrow)
    assert arithmetic.replace(newrow,oldrow)==body
    prefix='''
    const int group = INTERLEAVED ? int(blockIdx.x) : int(blockIdx.y);
    const int tile = INTERLEAVED ? int(blockIdx.y) : int(blockIdx.x);
    const Q81Block* __restrict__ x = x_base + std::size_t(group) * NCOLS * (n_in / Q8K);
    float* __restrict__ y = y_base + std::size_t(group) * NCOLS * ldy;
'''
    batch='''template<typename F, int NCOLS, int R, bool INTERLEAVED>
__launch_bounds__(256)
__global__ void batched_nc8_wave_kernel(const typename F::Block* __restrict__ w,
                                       const Q81Block* __restrict__ x_base,
                                       float* __restrict__ y_base,
                                       int n_in, int n_out, int ldy) {'''+prefix+arithmetic+'}\n'
    quant=chunks['quant'].replace('native_quantize_q8_1_kernel(', 'quantize_all_rows_kernel(',1)
    assert quant.replace('quantize_all_rows_kernel(', 'native_quantize_q8_1_kernel(',1)==chunks['quant']
    license_text=text[:text.index('#include')]
    header=license_text+'''// Generated bench-only shadow; never link this into strata.
#pragma once
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/pdl.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace strata::kernels::mtp_hidden_probe_detail {
constexpr int Q8K=32, WARPS=4, WARP=32, QUANT_THREADS=256;
'''
    header+='\n\n'.join(chunks[n] for n in ['Q80Block','Q81Block','warp_sum','warp_max','load_int_b2'])
    header+='\nstatic_assert(sizeof(Q80Block)==34 && sizeof(Q81Block)==36);\n'
    header+='template<typename Weight, int Qi> struct SmallTraits;\n'+chunks['Q80Traits']+'\n'
    header+=quant+'\n'+batch+'\n} // namespace strata::kernels::mtp_hidden_probe_detail\n'
    proof={'schema':'qwen4.mtp_hidden_probe.source.v1','source_sha256':digest(text),
        'source_path':'src/kernels/cuda/native_mmvq.cu',
        'copied_declarations_sha256':{k:digest(v) for k,v in chunks.items()},
        'wave_body_sha256':digest(body),'batch_arithmetic_reversed_sha256':digest(arithmetic.replace(newrow,oldrow)),
        'quant_body_unchanged':True,'same_nc8_r1_lane_k_reduction':True,
        'transformations':['private namespace','kernel renaming','group X/Y offsets','block-to-row mapping'],
        'header_sha256':digest(header)}
    return header,proof


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    header,proof=generated(a.source.read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'mtp_hidden_shadow.cuh').write_text(header)
    (a.output/'source_manifest.json').write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
    print(json.dumps(proof,sort_keys=True))


if __name__=='__main__':main()
