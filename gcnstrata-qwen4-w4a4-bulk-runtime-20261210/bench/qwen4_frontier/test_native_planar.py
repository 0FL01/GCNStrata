#!/usr/bin/env python3
"""CPU semantic/LDS proof using pinned native source and independent GGML C oracle.

No network or model scan. Optional samples are a bounded private packet whose
receipt and every payload SHA must be supplied/verified. Temporary compiler
outputs are removed. The host loader shim is not a device parity claim.
"""
import argparse
import ctypes
import hashlib
import json
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import prepare_native_planar_headers as prep

ORACLE_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
ORACLE_SHA = "07143d7068936ae46b3c528b2f3d4bbb666e74d88992165716174d243573965d"
TILE_WORDS = 4490
SENTINEL = 0xDEADCAFE
SHAPE = {13: (176, 720896, 753664), 14: (210, 860160, 892928)}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def extract(text, name):
    at = text.index(name + "(")
    start = text.rfind("\n", 0, at) + 1
    end, depth = text.index("{", at) + 1, 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def make_library(native, oracle, tmp):
    source = {name: (native/name).read_bytes() for name in prep.PINS}
    need({name: prep.sha(b) for name, b in source.items()} == prep.PINS, "native source pins")
    canonical = oracle.read_bytes()
    need(prep.sha(canonical) == ORACLE_SHA, "independent GGML scalar oracle pin")
    shadow = tmp/"shadow"
    header_receipt = prep.generate(native, shadow)
    for name in ("mmq.cuh", "mmq-config-gcn.cuh", "mmq-vec-dot.cuh", "vecdotq.cuh"):
        need((shadow/name).read_bytes() == source[name], "non-loader numerical source changed")
    original = source["mmq-load-tiles.cuh"].decode()
    generated, old_loader, new_loader = prep.transform(original)
    a, b = prep.loader_extent(original)
    ga, gb = prep.loader_extent(generated)
    need(original[:a] == generated[:ga] and original[b:] == generated[gb:], "other loaders changed")
    vec = source["vecdotq.cuh"].decode()
    # Verify the shim's DP4A tile size and all seven actual gfx906 entries.
    mmq = source["mmq.cuh"].decode()
    need("#define MMQ_DP4A_TXS_Q6_K    tile_x_sizes{I*MMQ_TILE_NE_K*2 + I, I*MMQ_TILE_NE_K/QI6_K   + I/QI6_K,     I*MMQ_TILE_NE_K/8 + I/8}" in mmq, "native tile layout changed")
    config = source["mmq-config-gcn.cuh"].decode()
    for j in (8,16,24,32,40,48,64):
        import re
        need(re.search(r"CASE\(GGML_TYPE_Q6_K,\s*256,\s*2,\s*64,\s*"+str(j)+r",\s*GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K,\s*MMQ_ITER_K,\s*false,\s*false\)",config), "Q6 config differs from shim")
    chunks = ['#include "native_planar_cpu_shim.hpp"', extract(vec,"get_int_b2"), extract(vec,"get_int_b4")]
    for name in ("get_scale_min_k4", "dequantize_row_q5_K", "dequantize_row_q6_K"):
        chunks.append(extract(canonical.decode(), name))
    chunks += ["namespace native_loader {\n"+old_loader+"\n}", "namespace planar_loader {\n"+new_loader+"\n}"]
    chunks.append(r'''
extern "C" void scalar_dequant(int type,const void* x,float* y,int64_t k) {
    if(type==13) dequantize_row_q5_K(static_cast<const block_q5_K*>(x),y,k);
    else dequantize_row_q6_K(static_cast<const block_q6_K*>(x),y,k);
}
template<int J> void tile_impl(const char* a,const char* b,int row,int block,int* old,int* now) {
    for(int y=0;y<4;++y) for(int x=0;x<64;++x) {
        threadIdx.x=x;threadIdx.y=y;
        native_loader::ggml_cuda_mmq_load_tiles_q6_K<GGML_TYPE_Q6_K,J,false>(a,old,2*row+block,2047-row,2);
        planar_loader::ggml_cuda_mmq_load_tiles_q6_K<GGML_TYPE_Q6_K,J,false>(b,now,2*row+block,2047-row,2);
    }
}
extern "C" int load_tiles(const void* a,const void* b,int j,int row,int block,void* old,void* now) {
    if(row<0 || row>1984 || row%64 || block<0 || block>1) return 0;
    std::vector<uint32_t> x(4490+128,0xdeadcafeu),y(4490+128,0xdeadcafeu);
#define JCASE(J) case J:tile_impl<J>((const char*)a,(const char*)b,row,block,(int*)x.data()+64,(int*)y.data()+64);break
    switch(j) {JCASE(8);JCASE(16);JCASE(24);JCASE(32);JCASE(40);JCASE(48);JCASE(64);default:return 0;}
#undef JCASE
    for(int i=0;i<64;++i) if(x[i]!=0xdeadcafeu || y[i]!=0xdeadcafeu || x[4554+i]!=0xdeadcafeu || y[4554+i]!=0xdeadcafeu) return -1;
    std::memcpy(old,x.data()+64,4490*4);std::memcpy(now,y.data()+64,4490*4);return 1;
}
''')
    cpp = tmp/"oracle.cpp"
    cpp.write_text("\n".join(chunks)+"\n")
    libpath = tmp/"oracle.so"
    command = ["g++","-std=c++17","-O2","-ffp-contract=off","-fno-strict-aliasing","-shared","-fPIC","-I",str(Path(__file__).resolve().parent),str(cpp),"-o",str(libpath)]
    result = subprocess.run(command,capture_output=True,text=True)
    need(result.returncode == 0, "CPU oracle compile: "+result.stderr)
    lib = ctypes.CDLL(str(libpath))
    ptr, sz, it = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    for name in ("layout_pack", "layout_unpack"):
        f=getattr(lib,name);f.argtypes=[it,ptr,sz,ptr,sz];f.restype=it
    lib.scalar_dequant.argtypes=[it,ptr,ptr,ctypes.c_int64]
    lib.load_tiles.argtypes=[ptr,ptr,it,it,it,ptr,ptr];lib.load_tiles.restype=it
    return lib, header_receipt, prep.sha(cpp.read_bytes())


def f32(value):
    return struct.unpack("<f",struct.pack("<f",value))[0]


def half(blob, at):
    return struct.unpack_from("<e",blob,at)[0]


def planar_block(blob, typ, row, block):
    """Independent scalar indexing of compressed planes, not native reassembly."""
    low = blob[row*272+block*128:row*272+block*128+128]
    if typ == 14:
        high = blob[557056+row*128+block*64:557056+row*128+block*64+64]
        sc = struct.unpack_from("16b",blob,819200+row*32+block*16)
        d = half(blob,884736+row*4+block*2)
        q = []
        for k in range(256):
            section, at = divmod(k,128)
            quarter, lane = divmod(at,32)
            low_index = section*64+(quarter%2)*32+lane
            nibble = (low[low_index] >> (4*(quarter//2))) & 15
            high_bits = (high[section*32+lane] >> (2*quarter)) & 3
            q.append((nibble | (high_bits<<4))-32)
        values=[f32(f32(d*sc[k//16])*q[k]) for k in range(256)]
        return struct.pack("<256f",*values),q,sc,d
    high = blob[557056+row*64+block*32:557056+row*64+block*32+32]
    sc = blob[688128+row*24+block*12:688128+row*24+block*12+12]
    d,dm = half(blob,737280+row*8+block*4),half(blob,737280+row*8+block*4+2)
    q, values = [], []
    for k in range(256):
        group,lane=divmod(k,32)
        if group<4:scale,minimum=sc[group]&63,sc[group+4]&63
        else:scale,minimum=(sc[group+4]&15)|((sc[group-4]>>6)<<4),(sc[group+4]>>4)|((sc[group]>>6)<<4)
        code=((low[(group//2)*32+lane]>>(4*(group%2)))&15)|(((high[lane]>>group)&1)<<4)
        q.append(code);values.append(f32(f32(f32(d*scale)*code)-f32(dm*minimum)))
    return struct.pack("<256f",*values),q,None,None


def expected_tile(blob,row0,block):
    tile=[SENTINEL]*TILE_WORDS
    for i in range(64):
        _,q,sc,d=planar_block(blob,14,row0+i,block)
        packed=struct.pack("256b",*q)
        tile[i*65:i*65+64]=struct.unpack("<64I",packed)
        tile[4160+i+i//32]=struct.unpack("<I",struct.pack("<f",d))[0]
        scales=struct.unpack("<4I",struct.pack("16b",*sc))
        tile[4226+i*4+i//8:4226+i*4+i//8+4]=scales
    return struct.pack("<"+str(TILE_WORDS)+"I",*tile)


def checked_samples(path, receipt_sha):
    need(path is not None and receipt_sha is not None, "both sample path and receipt pin required")
    payload=(path/"receipt.private.json").read_bytes()
    need(prep.sha(payload)==receipt_sha, "actual sample receipt pin")
    receipt=json.loads(payload)
    need(receipt["payload_bytes"]==98816 and receipt["native_blocks_per_format"]==256 and receipt["GPU_execution"] is False, "sample receipt scope")
    samples=[]
    for layer in ("8","32"):
        p=receipt["plans"][layer];typ=p["quant_type"]
        need((int(layer),typ,p["cols"],p["rows"],p["experts"]) in ((8,13,512,2048,256),(32,14,512,2048,256)), "sample geometry")
        for item in p["ranges"]:
            f=path/item["file"]
            need(f.parent==path and f.name==item["file"], "sample path traversal")
            b=f.read_bytes()
            need(len(b)==item["bytes"]==4*2*SHAPE[typ][0] and prep.sha(b)==item["sha256"], "sample leaf pin")
            need(item["rows"]==4 and item["native_blocks"]==8 and 0<=item["first_row"]<=2044, "sample row extent")
            expected=p["down_tensor_offset"]+item["expert"]*SHAPE[typ][1]+item["first_row"]*2*SHAPE[typ][0]
            need(item["offset"]==expected,"sample absolute offset")
            samples.append((typ,item["first_row"],b))
    need(len(samples)==64 and sum(len(x[2]) for x in samples)==98816, "sample packet extent")
    return samples


def synthetic_samples():
    rng=random.Random(905612)
    samples=[]
    for typ in (13,14):
        bs=SHAPE[typ][0]
        for row in (0,60,1020,2044):
            b=bytearray(rng.randbytes(8*bs))
            for block in range(8):
                if typ==14:struct.pack_into("<H",b,block*bs+208,0x1800+block)
                else:struct.pack_into("<HH",b,block*bs,0x1800+block,0x1400+block)
            samples.append((typ,row,bytes(b)))
    return samples


def exercise(lib,samples):
    counts={"samples":0,"native_bytes":0,"scalar_values":0,"lds_words":0,"loader_cases":0,"negative_cases":0}
    for typ,row,data in samples:
        bs,nb,pb=SHAPE[typ]
        native=ctypes.create_string_buffer(nb);planar=ctypes.create_string_buffer(pb);back=ctypes.create_string_buffer(nb)
        ctypes.memmove(ctypes.addressof(native)+row*2*bs,data,len(data))
        need(lib.layout_pack(typ,native,nb,planar,pb)==1,"layout pack")
        need(lib.layout_unpack(typ,planar,pb,back,nb)==1 and bytes(back)==bytes(native),"byte roundtrip")
        plan=bytes(planar)
        need(all(plan[r*272+256:r*272+272]==bytes(16) for r in range(2048)),"dealias padding not zero")
        for local in range(4):
            for block in range(2):
                oracle=ctypes.create_string_buffer(256*4)
                lib.scalar_dequant(typ,ctypes.addressof(native)+((row+local)*2+block)*bs,oracle,256)
                values,_,_,_=planar_block(plan,typ,row+local,block)
                need(bytes(oracle)==values,"independent canonical scalar dequant mismatch")
                counts["scalar_values"]+=256
        if typ==14:
            row0=(row//64)*64
            for block in range(2):
                independent=expected_tile(plan,row0,block)
                for j in (8,16,24,32,40,48,64):
                    old=ctypes.create_string_buffer(TILE_WORDS*4);now=ctypes.create_string_buffer(TILE_WORDS*4)
                    need(lib.load_tiles(native,planar,j,row0,block,old,now)==1,"loader bounds/canaries")
                    need(bytes(old)==bytes(now)==independent,"literal native/candidate/independent LDS mismatch")
                    counts["lds_words"]+=TILE_WORDS;counts["loader_cases"]+=1
            # Perturb a real packed code. Both literal loaders must now disagree.
            mutated=ctypes.create_string_buffer(plan,pb)
            address=ctypes.addressof(mutated)+row*272
            ctypes.c_uint8.from_address(address).value ^= 1
            old=ctypes.create_string_buffer(TILE_WORDS*4);now=ctypes.create_string_buffer(TILE_WORDS*4)
            need(lib.load_tiles(native,mutated,64,row0,0,old,now)==1 and bytes(old)!=bytes(now),"changed code escaped LDS oracle")
            counts["negative_cases"]+=1
            mutated=ctypes.create_string_buffer(plan,pb)
            address=ctypes.addressof(mutated)+819200+row*32
            ctypes.c_uint8.from_address(address).value ^= 1
            need(lib.load_tiles(native,mutated,64,row0,0,old,now)==1 and bytes(old)!=bytes(now),"changed scale escaped LDS oracle")
            need(lib.load_tiles(native,planar,64,1985,0,old,now)==0,"row tail beyond tile bounds accepted")
            need(lib.load_tiles(native,planar,64,row0,2,old,now)==0,"third K block accepted")
            need(lib.load_tiles(native,planar,56,row0,0,old,now)==0,"unsupported J accepted")
            counts["negative_cases"]+=4
        need(lib.layout_pack(typ,native,nb-1,planar,pb)==0,"short source accepted")
        need(lib.layout_pack(typ,native,nb,planar,pb-1)==0,"short destination accepted")
        need(lib.layout_pack(typ,native,nb,native,pb)==0,"overlap accepted")
        need(lib.layout_pack(12,native,nb,planar,pb)==0,"wrong format accepted")
        counts["negative_cases"]+=4;counts["samples"]+=1;counts["native_bytes"]+=len(data)
    return counts


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native-source",required=True,type=Path)
    ap.add_argument("--ggml-quants",required=True,type=Path)
    ap.add_argument("--samples",type=Path)
    ap.add_argument("--sample-receipt-sha256")
    ap.add_argument("--receipt",required=True,type=Path)
    args=ap.parse_args()
    need(bool(args.samples)==bool(args.sample_receipt_sha256),"sample path/pin must occur together")
    with tempfile.TemporaryDirectory(prefix="qwen4-native-planar-cpu-") as td:
        tmp=Path(td)
        lib,headers,cpp_sha=make_library(args.native_source,args.ggml_quants,tmp)
        synthetic=exercise(lib,synthetic_samples())
        actual=exercise(lib,checked_samples(args.samples,args.sample_receipt_sha256)) if args.samples else None
        actual_leaf_mutation_rejected=False
        if args.samples:
            altered=tmp/"altered-samples"
            shutil.copytree(args.samples,altered)
            item=json.loads((altered/"receipt.private.json").read_text())["plans"]["32"]["ranges"][0]
            leaf=altered/item["file"];data=bytearray(leaf.read_bytes());data[0]^=1;leaf.write_bytes(data)
            try:checked_samples(altered,args.sample_receipt_sha256)
            except ValueError:actual_leaf_mutation_rejected=True
            else:raise ValueError("actual sample mutation escaped leaf pin")
        # A numerical helper source mutation must be refused before writing a shadow.
        bad=tmp/"bad-source";bad.mkdir()
        for name in prep.PINS:(bad/name).write_bytes((args.native_source/name).read_bytes())
        with (bad/"vecdotq.cuh").open("ab") as f:f.write(b"\n// changed fold dependency\n")
        try:prep.generate(bad,tmp/"refused")
        except ValueError:pass
        else:raise ValueError("mutated numerical dependency accepted")
        need(not (tmp/"refused").exists(),"rejected source wrote output")
    result={"status":"CPU_PASS_DEVICE_PENDING","kind":"NATIVE_COMPRESSED_Q6_DOWN_PLANES_CPU_V1",
            "oracle_commit":ORACLE_COMMIT,"oracle_sha256":ORACLE_SHA,"cpu_generated_source_sha256":cpp_sha,
            "headers":headers,"synthetic":synthetic,"actual":actual,"sample_receipt_sha256":args.sample_receipt_sha256,
            "numerical_source_mutation_rejected":True,"GPU_execution":False,"performance_claim":False,
            "actual_sample_leaf_mutation_rejected":actual_leaf_mutation_rejected,
            "limits":"Scalar dequant is independent pinned GGML C with FP contraction disabled; literal loader CPU shim uses pinned gfx906 geometry. Original dot/fold bytes unchanged. HIP compile/ISA and actual activation full-chain fullword oracle remain mandatory."}
    args.receipt.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":main()
