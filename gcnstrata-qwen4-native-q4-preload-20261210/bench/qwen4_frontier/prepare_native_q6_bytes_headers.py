#!/usr/bin/env python3
"""Pinned persistent signed-byte Q6 loader plus unchanged guarded host scaffold."""
import argparse
import json
from pathlib import Path

from prepare_native_planar_headers import PINS,loader_extent,sha

BENCH_PINS={
    "mmq_native_planar_probe.cpp":"e11ae32d4829ea10a73b7c93625b85df027045230299788024bcc3584ca4db3f",
    "mmq_native_planar_probe.cu":"09f8769e1332c6fe51b30d0b1448e97fa946a9f87e341e23d97a055965b8a006",
}


def replace(text,before,after,count):
    if text.count(before)!=count:raise ValueError("changed source anchor: "+before[:100])
    return text.replace(before,after)


def transform(text):
    a,b=loader_extent(text)
    old,new=text[a:b],text[a:b]
    new=replace(new,"    constexpr int warp_size   =",
        "    // Persistent signed Q6 codes: original LDS values and numeric fold.\n"
        "    static_assert(type == GGML_TYPE_Q6_K && !fallback);\n"
        "    static_assert(MMQ_TILE_NE_K == 32 && QI6_K == 32 && MMQ_ITER_K == 256);\n"
        "    (void)stride; // Dispatch guards K512 and two blocks/row.\n"
        "    constexpr int warp_size   =",1)
    new=replace(new,"        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride;",
        "        const int row = kbx0/2 + i, block = kbx0%2;",2)
    start=new.index("        const int ql = get_int_b2(bxi->ql, txi);")
    end=new.index("        const int kq0 =",start)
    removed=new[start:end]
    if "const int qh1" not in removed or removed.count("get_int_b2")!=2:
        raise ValueError("native code unpack block changed")
    new=new[:start]+new[end:]
    new=replace(new,"__vsubss4(ql0 | qh0, 0x20202020)","get_int_b4(x + row*528 + block*256, kq0)",2)
    new=replace(new,"__vsubss4(ql1 | qh1, 0x20202020)","get_int_b4(x + row*528 + block*256, kq1)",2)
    new=replace(new,"= bxi->d;","= *reinterpret_cast<const half*>(x + 1146880 + row*4 + block*2);",2)
    new=replace(new,"        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride + (threadIdx.x % (MMQ_TILE_NE_K/8)) / 4;",
        "        const int row = kbx0/2 + i, block = kbx0%2;\n"
        "        const char* scales = x + 1081344 + row*32 + block*16;",1)
    new=replace(new,"get_int_b2(bxi->scales,","get_int_b4(scales,",2)
    if any(term in new for term in ("bxi","get_int_b2","__vsubss4","ql0","qh0")):
        raise ValueError("native unpack remains in signed-byte loader")
    return text[:a]+new+text[b:],old,new


def bench_sources(bench):
    blobs={n:(bench/n).read_bytes() for n in BENCH_PINS}
    if {n:sha(b) for n,b in blobs.items()}!=BENCH_PINS:
        raise ValueError("frozen compressed control/scaffold source changed")
    out={}
    for name,blob in blobs.items():
        s=blob.decode()
        s=s.replace('"mmq_native_planar_probe.hpp"','"mmq_native_q6_bytes_probe.hpp"')
        s=s.replace('"qwen4_native_planar_mmq.cuh"','"qwen4_native_bytes_mmq.cuh"')
        s=s.replace('Q6NativePlanarLayer','Q6NativeBytesLayer')
        s=s.replace('run_q6_native_planar_bucketed','run_q6_native_bytes_bucketed')
        s=s.replace('native_planar_q6_bucket','native_bytes_q6_bucket')
        s=s.replace('::planar;','::native_bytes;').replace('planar::','native_bytes::')
        s=s.replace('q6_native_planar','q6_native_bytes').replace('MICRO_Q6_NATIVE_PLANAR','MICRO_Q6_NATIVE_BYTES')
        s=s.replace('qwen4_mmq_native_planar_probe','qwen4_mmq_native_bytes_probe')
        s=s.replace('"planar"','"bytes"').replace('control|planar','control|bytes').replace('control or planar','control or bytes')
        s=s.replace('native-planar','native-bytes').replace('native compressed','native signed-byte')
        if name.endswith('.cpp'):
            s=s.replace('// Standalone Q5_K GU / Q6_K down full-chain discriminator.',
                '// Standalone persistent signed-byte Q6 down full-chain discriminator.')
            s=s.replace('Q6 compressed-plane conversion rejected','Q6 signed-byte conversion rejected')
            # Factor the exact existing down dispatch only for a second,
            # separately timed consumer bracket. Full-chain math/order stays.
            first=s.index('static void chain(')
            last=s.index('\nstatic void fixed_optional_env(',first)
            original=s[first:last]
            split=original.index('    mmq::probe::BucketRequest request;')
            prefix,down=original[:split],original[split:]
            signature='static void down_product(Device& dev,const Layout& layout,const PlanarAux& aux,bool candidate,ProductDispatch* dispatch) {\n'
            helper=(signature+'    if(!candidate) {dev.phased_product(layout,true,0,dispatch,true);return;}\n'
                    '    const auto& d=dev.d;\n'+down)
            chain=prefix+'    down_product(dev,layout,aux,candidate,dispatch);\n}\n'
            s=s[:first]+helper+chain+'\n#include "native_q6_bytes_consumer.hpp"\n'+s[last:]
            s=replace(s,
                '    const bool exact=timed.exact() && down.exact() && gu.exact() && timed_integrity.exact() && replay_integrity.exact();',
                '    const auto consumer=measure_down_consumer(dev,layout,aux,candidate,int(iters),reference,a,b);\n'
                '    const bool exact=timed.exact() && down.exact() && gu.exact() && timed_integrity.exact() && replay_integrity.exact() && consumer.exact();',1)
            s=replace(s,'    timed_integrity.print("timed_integrity");replay_integrity.print("replay_integrity");dispatch.print();',
                '    timed_integrity.print("timed_integrity");replay_integrity.print("replay_integrity");dispatch.print();consumer.print();',1)
        out['q6_native_bytes_probe'+Path(name).suffix]=s.encode()
    return out


def generate(source,bench,output):
    source,bench,output=source.resolve(),bench.resolve(),output.resolve()
    for original in (source,bench):
        if output==original or original in output.parents or output in original.parents:
            raise ValueError("generated output must be separate from source")
    blobs={n:(source/n).read_bytes() for n in PINS}
    if {n:sha(b) for n,b in blobs.items()}!=PINS:raise ValueError("native source pins changed")
    changed,old,new=transform(blobs["mmq-load-tiles.cuh"].decode())
    blobs["mmq-load-tiles.cuh"]=changed.encode()
    blobs["qwen4_native_bytes_mmq.cuh"]=b'#pragma once\n#include "mmq.cuh"\n'
    blobs.update(bench_sources(bench))
    output.mkdir(parents=True,exist_ok=True)
    for name,b in blobs.items():(output/name).write_bytes(b)
    receipt={"kind":"BENCH_ONLY_Q6_K_DOWN_PERSISTENT_SIGNED_BYTES","source_sha256":PINS,"bench_source_sha256":BENCH_PINS,
        "generated_sha256":{n:sha(b) for n,b in blobs.items()},"original_loader_sha256":sha(old.encode()),"candidate_loader_sha256":sha(new.encode()),
        "change":"Only source weight reads: persistent signed native codes replace ql/qh unpack; exact original LDS stores, config, process-tile, dot, FP32 fold and writeback retained",
        "guard":"Q5 GU/Q6 down K512/N2048, gfx906 wave64, canonical weights retained, original bucket object independent",
        "auxiliary_bytes":295698432,"conversion":"lossless integer decode at upload; one per layer lifetime, no per-chain repack"}
    (output/"source_manifest.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    return receipt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True,type=Path);ap.add_argument('--bench',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    a=ap.parse_args();print(json.dumps(generate(a.source,a.bench,a.output),sort_keys=True))


if __name__=='__main__':main()
