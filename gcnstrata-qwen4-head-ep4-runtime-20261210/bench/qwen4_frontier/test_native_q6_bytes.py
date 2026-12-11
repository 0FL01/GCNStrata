#!/usr/bin/env python3
"""Independent GGML scalar and literal-loader CPU proof for signed Q6 bytes."""
import argparse
import ctypes
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import prepare_native_q6_bytes_headers as prep
from test_native_planar import (ORACLE_SHA,ORACLE_COMMIT,TILE_WORDS,SENTINEL,
    checked_samples,extract,f32,half,need,synthetic_samples)

HERE=Path(__file__).resolve().parent
NATIVE_BYTES=860160
PLANE_BYTES=1155072


def library(native,oracle,tmp):
    generated=tmp/'shadow'
    headers=prep.generate(native,HERE,generated)
    for name in ('mmq.cuh','mmq-config-gcn.cuh','mmq-vec-dot.cuh','vecdotq.cuh'):
        need((generated/name).read_bytes()==(native/name).read_bytes(),'unchanged numerical/config header')
    canonical=oracle.read_bytes();need(prep.sha(canonical)==ORACLE_SHA,'canonical GGML source pin')
    source=(native/'mmq-load-tiles.cuh').read_text()
    updated,old,new=prep.transform(source)
    a,b=prep.loader_extent(source);aa,bb=prep.loader_extent(updated)
    need(source[:a]==updated[:aa] and source[b:]==updated[bb:],'other loaders changed')
    vec=(native/'vecdotq.cuh').read_text()
    body=['#include "native_planar_cpu_shim.hpp"','#include "native_q6_bytes_layout.hpp"',
          extract(vec,'get_int_b2'),extract(vec,'get_int_b4'),extract(canonical.decode(),'dequantize_row_q6_K'),
          'namespace native_loader {\n'+old+'\n}','namespace byte_loader {\n'+new+'\n}']
    body.append(r'''
extern "C" int bytes_pack(const void* a,size_t an,void* b,size_t bn) {
  return strata::prefill::mmq::probe::native_bytes::pack_q6_expert(a,an,b,bn);
}
extern "C" int bytes_unpack(const void* a,size_t an,void* b,size_t bn) {
  return strata::prefill::mmq::probe::native_bytes::unpack_q6_expert(a,an,b,bn);
}
extern "C" void scalar(const void* x,float* y) {
  dequantize_row_q6_K(static_cast<const block_q6_K*>(x),y,256);
}
template<int J> void one_tile(const char* a,const char* b,int row,int block,int* old,int* now) {
  for(int y=0;y<4;++y) for(int x=0;x<64;++x) {
    threadIdx.x=x;threadIdx.y=y;
    native_loader::ggml_cuda_mmq_load_tiles_q6_K<GGML_TYPE_Q6_K,J,false>(a,old,2*row+block,2047-row,2);
    byte_loader::ggml_cuda_mmq_load_tiles_q6_K<GGML_TYPE_Q6_K,J,false>(b,now,2*row+block,2047-row,2);
  }
}
extern "C" int tiles(const void* a,const void* b,int j,int row,int block,void* old,void* now) {
  if(row<0 || row>1984 || row%64 || block<0 || block>1) return 0;
  std::vector<uint32_t> x(4490+128,0xdeadcafeu),y(4490+128,0xdeadcafeu);
#define JCASE(J) case J:one_tile<J>((const char*)a,(const char*)b,row,block,(int*)x.data()+64,(int*)y.data()+64);break
  switch(j){JCASE(8);JCASE(16);JCASE(24);JCASE(32);JCASE(40);JCASE(48);JCASE(64);default:return 0;}
#undef JCASE
  for(int i=0;i<64;++i)if(x[i]!=0xdeadcafeu || y[i]!=0xdeadcafeu || x[4554+i]!=0xdeadcafeu || y[4554+i]!=0xdeadcafeu)return -1;
  std::memcpy(old,x.data()+64,4490*4);std::memcpy(now,y.data()+64,4490*4);return 1;
}
''')
    cpp=tmp/'oracle.cpp';cpp.write_text('\n'.join(body)+'\n');so=tmp/'oracle.so'
    command=['g++','-std=c++17','-O2','-ffp-contract=off','-fno-strict-aliasing','-shared','-fPIC','-I',str(HERE),str(cpp),'-o',str(so)]
    result=subprocess.run(command,capture_output=True,text=True)
    need(result.returncode==0,'CPU oracle compilation: '+result.stderr)
    lib=ctypes.CDLL(str(so));ptr=ctypes.c_void_p;sz=ctypes.c_size_t;it=ctypes.c_int
    for name in ('bytes_pack','bytes_unpack'):
        fn=getattr(lib,name);fn.argtypes=[ptr,sz,ptr,sz];fn.restype=it
    lib.scalar.argtypes=[ptr,ptr]
    lib.tiles.argtypes=[ptr,ptr,it,it,it,ptr,ptr];lib.tiles.restype=it
    return lib,headers,prep.sha(cpp.read_bytes())


def block_values(plane,row,block):
    # Direct signed codes, independent of the native bitfield packer.
    codes=struct.unpack_from('256b',plane,row*528+block*256)
    scales=struct.unpack_from('16b',plane,1081344+row*32+block*16)
    d=half(plane,1146880+row*4+block*2)
    values=[f32(f32(d*scales[k//16])*codes[k]) for k in range(256)]
    return struct.pack('<256f',*values),codes,scales,d


def expected_tile(plane,row,block):
    tile=[SENTINEL]*TILE_WORDS
    for i in range(64):
        _,codes,scales,d=block_values(plane,row+i,block)
        tile[i*65:i*65+64]=struct.unpack('<64I',struct.pack('256b',*codes))
        tile[4160+i+i//32]=struct.unpack('<I',struct.pack('<f',d))[0]
        tile[4226+i*4+i//8:4226+i*4+i//8+4]=struct.unpack('<4I',struct.pack('16b',*scales))
    return struct.pack('<'+str(TILE_WORDS)+'I',*tile)


def exercise(lib,all_samples):
    result={'samples':0,'native_blocks':0,'native_bytes':0,'scalar_values':0,'loader_cases':0,'LDS_words':0,'negative_cases':0}
    for typ,row,data in all_samples:
        if typ!=14:continue
        native=ctypes.create_string_buffer(NATIVE_BYTES);planes=ctypes.create_string_buffer(PLANE_BYTES);back=ctypes.create_string_buffer(NATIVE_BYTES)
        ctypes.memmove(ctypes.addressof(native)+row*420,data,len(data))
        need(lib.bytes_pack(native,NATIVE_BYTES,planes,PLANE_BYTES)==1,'pack')
        need(lib.bytes_unpack(planes,PLANE_BYTES,back,NATIVE_BYTES)==1 and bytes(back)==bytes(native),'exact native roundtrip')
        p=bytes(planes);need(all(p[r*528+512:r*528+528]==bytes(16) for r in range(2048)),'code row padding')
        for r in range(row,row+4):
            for block in range(2):
                out=ctypes.create_string_buffer(1024);lib.scalar(ctypes.addressof(native)+(2*r+block)*210,out)
                values,codes,_,_=block_values(p,r,block)
                need(bytes(out)==values,'canonical scalar vs direct signed bytes')
                need(all(-32<=q<=31 for q in codes),'signed code range')
                result['scalar_values']+=256
        row0=(row//64)*64
        for block in range(2):
            independent=expected_tile(p,row0,block)
            for j in (8,16,24,32,40,48,64):
                a=ctypes.create_string_buffer(TILE_WORDS*4);b=ctypes.create_string_buffer(TILE_WORDS*4)
                need(lib.tiles(native,planes,j,row0,block,a,b)==1,'loader bound/canary')
                need(bytes(a)==bytes(b)==independent,'original/byte/independent LDS mismatch')
                result['loader_cases']+=1;result['LDS_words']+=TILE_WORDS
        need(lib.bytes_pack(native,NATIVE_BYTES-1,planes,PLANE_BYTES)==0,'short input')
        need(lib.bytes_pack(native,NATIVE_BYTES,planes,PLANE_BYTES-1)==0,'short output')
        need(lib.bytes_pack(native,NATIVE_BYTES,native,PLANE_BYTES)==0,'overlap')
        for offset in (row*528,1081344+row*32):
            changed=ctypes.create_string_buffer(p,PLANE_BYTES)
            ctypes.c_uint8.from_address(ctypes.addressof(changed)+offset).value^=1
            need(lib.tiles(native,changed,64,row0,0,a,b)==1 and bytes(a)!=bytes(b),'changed code/scale escaped oracle')
        changed=ctypes.create_string_buffer(p,PLANE_BYTES)
        ctypes.c_uint8.from_address(ctypes.addressof(changed)+row*528).value=127
        ctypes.memset(back,0x17,NATIVE_BYTES)
        need(lib.bytes_unpack(changed,PLANE_BYTES,back,NATIVE_BYTES)==0 and bytes(back)==bytes([0x17])*NATIVE_BYTES,'invalid signed code mutated native output')
        need(lib.tiles(native,planes,64,1985,0,a,b)==0,'bad row tail')
        need(lib.tiles(native,planes,64,row0,2,a,b)==0,'bad K block')
        need(lib.tiles(native,planes,56,row0,0,a,b)==0,'bad J')
        result['negative_cases']+=9;result['samples']+=1;result['native_blocks']+=8;result['native_bytes']+=len(data)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native-source',required=True,type=Path);ap.add_argument('--ggml-quants',required=True,type=Path)
    ap.add_argument('--samples',type=Path);ap.add_argument('--sample-receipt-sha256');ap.add_argument('--receipt',required=True,type=Path)
    a=ap.parse_args();need(bool(a.samples)==bool(a.sample_receipt_sha256),'sample path/pin pair')
    with tempfile.TemporaryDirectory(prefix='qwen4-q6-bytes-cpu-') as td:
        lib,headers,cpp_sha=library(a.native_source,a.ggml_quants,Path(td))
        synthetic=exercise(lib,synthetic_samples())
        actual=exercise(lib,checked_samples(a.samples,a.sample_receipt_sha256)) if a.samples else None
        changed=Path(td)/'changed-bench';changed.mkdir()
        for name in prep.BENCH_PINS:(changed/name).write_bytes((HERE/name).read_bytes())
        with (changed/'mmq_native_planar_probe.cpp').open('ab') as f:f.write(b'\n// altered guarded host\n')
        try:prep.bench_sources(changed)
        except ValueError:pass
        else:raise ValueError('mutated frozen host scaffold accepted')
    result={'status':'CPU_PASS_HIP_DEVICE_PERFORMANCE_PENDING','kind':'PERSISTENT_SIGNED_Q6_BYTES_CPU_V1','headers':headers,
            'oracle_commit':ORACLE_COMMIT,'oracle_sha256':ORACLE_SHA,'generated_cpu_source_sha256':cpp_sha,
            'sample_receipt_sha256':a.sample_receipt_sha256,'synthetic':synthetic,'actual':actual,'GPU_execution':False,
            'changed_frozen_host_source_rejected':True,
            'performance_claim':False,'limits':'Literal native/candidate loader CPU shim plus independent canonical GGML scalar; untouched dot/fold source. Actual compiled GPU behavior and full-chain cost remain untested.'}
    a.receipt.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
