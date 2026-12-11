#!/usr/bin/env python3
"""CPU-only Front32 probe build on amude with read-only immutable seed libraries."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import tarfile
import time

IMAGE = 'sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646'
MATH = 'qwen4-expert-phase-front32-iq4xs-affine16-v1'
ROOT = Path('/home/radneon/strata-rd/qwen4-decode-frontier-20261209')
SEED = ROOT/'paired-immutable-ec76ae28/build'
LLAMA = Path('/home/radneon/strata/third_party/llama.cpp')
SEED_PINS = {
    'libstrata_core.a':'1bd58b34307ed280ddbaccf696904dc0145a86ede9d766d77b78d79e87292dc7',
    'libstrata_kernels.a':'5630fbb20c11147eda48639f9e6ee2aeaa793695d2bde29f1e8befd8ea1664f2',
    'libstrata_mmq.a':'b1a2c060a5970e06dd628d9cd87a81d392f3c994b3dae36ed62a68f7c66a4f88',
    'libstrata_prefill.a':'50255792c24af253f2fe59e5583959b2b852e5edcfa94a2a1bc427e99071f2b4',
    'ggml/src/libggml-base.a':'865646e18a9636d82d11088fba7b195198459f8f6cd9b318eaa07421b0cf03cf',
    'CMakeFiles/strata_engine.dir/src/core/expert_cache.cpp.o':'a91f561b17fdab09f53d53e91411ec956f04880e3d6f2b7c3db960022a0cb174',
}


def need(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def oid(kind, data):
    return hashlib.sha1(f'{kind} {len(data)}\0'.encode()+data).hexdigest()


def read(path): return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x') as out:
        json.dump(data,out,indent=2,sort_keys=True,allow_nan=False)
        out.write('\n')
    path.chmod(0o400)


def output(*args): return sp.check_output(args,text=True).strip()


def guard(own_name):
    # Conservative: even a queued job is an overlap risk. Do not treat unknown
    # containers, idle GPU samples, HTTP, or paired fixed32 as a CPU window.
    # Different paths still share the same CPUs/disks. Never infer quiet from
    # GPU utilization; only this CPU container may be present during build.
    for path in ROOT.glob('*/worker.active.json'):
        pool = read(path)
        if pool['jobs']: return f'active {path.parent.name}: {[j["job"] for j in pool["jobs"]]}'
        start = Path('/proc')/str(pool['pid'])/'stat'
        try: live = int(start.read_text().rsplit(')',1)[1].split()[19]) == pool['start_ticks']
        except FileNotFoundError: live = False
        if live:
            jobs = path.parent/'jobs'
            if any(not f.name.endswith(('.started.json','.result.json')) and not f.with_suffix('.result.json').exists()
                   for f in jobs.glob('*.json')):
                return f'pending {path.parent.name} work'
    foreign = set(output('docker','ps','--format','{{.Names}}').splitlines())-{own_name}
    if foreign: return f'other containers: {sorted(foreign)}'
    return None


def verify(source, manifest, commit):
    files = manifest['files']; rows = collections.defaultdict(dict)
    need({p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file() or p.is_symlink()} == files.keys(), 'Source paths differ')
    for rel, item in files.items():
        p = source/rel
        data = p.read_bytes()
        need(not p.is_symlink() and (p.stat().st_mode & 0o777) == (int(item['mode'],8)&0o777) and
             hashlib.sha256(data).hexdigest() == item['sha256'] and oid('blob',data) == item['git_blob'], f'Source blob/mode differs: {rel}')
        parts = rel.split('/')
        for k in range(len(parts)-1): rows[tuple(parts[:k])][parts[k]] = ('40000',tuple(parts[:k+1]))
        rows[tuple(parts[:-1])][parts[-1]] = (item['mode'],item['git_blob'])
    def tree(dirname):
        raw=[]
        for name, (mode, value) in sorted(rows[dirname].items(),key=lambda x:x[0].encode()+(b'/' if x[1][0]=='40000' else b'')):
            raw.append(mode.encode()+b' '+name.encode()+b'\0'+bytes.fromhex(tree(value) if mode=='40000' else value))
        return oid('tree',b''.join(raw))
    git_tree=tree(()); raw=bytes.fromhex(manifest['commit_object_hex'])
    need(git_tree == manifest['git_tree'] and raw.startswith(f'tree {git_tree}\n'.encode()) and
         oid('commit',raw) == manifest['commit'] == commit, 'Exact git commit/tree reconstruction failed')


BUILD = r'''if [ -e /dev/kfd ] || [ -e /dev/dri ]; then exit 70; fi
umask 077
C=/opt/rocm/core-7.14/lib/llvm/bin/clang++
SDK=/opt/rocm/lib/libamdhip64.so.7.14.60850-0000000
{
 "$C" --version
 cat /sys/fs/cgroup/cpu.max
 grep '^Cpus_allowed_list:' /proc/self/status
 ps -o ni= -p $$
} > /out/toolchain.private.log
set -x
set -- -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_Q6K_EXPERTS=1 \
 '-DSTRATA_VERSION="0.1.45"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 \
 -I/src/include -I/llama/ggml/include -isystem /src/include/strata/platform/hip_compat \
 -isystem /opt/rocm/include -O3 -DNDEBUG -std=c++20 --offload-arch=gfx906 -Wall -Wextra
"$C" "$@" -pthread -ffp-contract=off -x hip -c /src/bench/qwen4_decode/w4a4_front_probe.cu -o /out/probe.o
"$C" "$@" -ffp-contract=off -c /src/src/core/qwen4_w4a4_pack.cpp -o /out/pack.o
"$C" -std=c++20 -O3 -ffp-contract=off -I/src/include /src/bench/qwen4_decode/w4a4_front_pack_test.cpp /out/pack.o -o /out/w4a4_front_pack_test
/out/w4a4_front_pack_test > /out/synthetic-pack.private.json
"$C" -O3 -DNDEBUG --offload-arch=gfx906 --hip-link -pthread --rtlib=compiler-rt -unwindlib=libgcc \
 /out/probe.o /out/pack.o \
 /seed/CMakeFiles/strata_engine.dir/src/core/expert_cache.cpp.o -o /out/w4a4_front_probe \
 -Wl,--start-group /seed/libstrata_kernels.a /seed/libstrata_core.a \
 /seed/libstrata_prefill.a /seed/libstrata_mmq.a /seed/ggml/src/libggml-base.a -Wl,--end-group \
 "$SDK" /opt/rocm/core-7.14/lib/llvm/lib/clang/23/lib/linux/libclang_rt.builtins-x86_64.a "$SDK" -lm
readelf -h -n -d /out/w4a4_front_probe > /out/readelf.private.log
ldd /out/w4a4_front_probe > /out/ldd.private.log
! grep -q 'not found' /out/ldd.private.log
'''


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('dir','source-archive','source-archive-sha256','commit'): parser.add_argument('--'+arg,required=True)
    parser.add_argument('--wait-seconds',type=int,default=0)
    a=parser.parse_args();d=Path(a.dir).resolve(strict=True);archive=Path(a.source_archive).resolve(strict=True)
    need(d.parent==ROOT and d.name.startswith('phase-front32-') and archive.parent==d, 'Own lab directory required')
    name=d.name; limit=time.monotonic()+a.wait_seconds; prev=None
    while blocked:=guard(name):
        if blocked!=prev: print('DEFERRED: '+blocked,flush=True);prev=blocked
        need(time.monotonic()<limit,'No non-overlap CPU window')
        time.sleep(8)
    need(sha(archive)==a.source_archive_sha256,'Archive hash differs')
    need(output('docker','image','inspect','--format','{{.Id}}',IMAGE)==IMAGE,'Pinned image not installed')
    need(output('git','-C',str(LLAMA),'rev-parse','HEAD:ggml')=='ac61c3994787889e45b51c6020b12b1c4c2b2f09' and
         not output('env','GIT_OPTIONAL_LOCKS=0','git','-C',str(LLAMA),'status','--porcelain','--untracked-files=all','--','ggml'), 'GGML includes differ')
    need({12}<=os.sched_getaffinity(0) and all(sha(SEED/k)==h for k,h in SEED_PINS.items()),'CPUs or seed libs differ')
    need(all(not p.is_symlink() for p in (d,archive)), 'Noncanonical private inputs')
    need(not (d/'source').exists() and not (d/'out').exists(), 'Fresh build paths required')
    with tarfile.open(archive) as tar: tar.extractall(d,filter='data')
    (d/'target').rename(d/'source')
    manifest=read(d/'target-tree.private.json');verify(d/'source',manifest,a.commit)
    # The kernel, MMQ and ExpertCache bodies are unmodified. Check the actual
    # seed checkout for dependencies that supply their linked implementation.
    for prefix in ('src/kernels/', 'src/prefill/', 'include/strata/kernels/', 'include/strata/prefill/', 'src/core/expert_cache.cpp', 'include/strata/core/expert_cache.hpp'):
        for path, entry in manifest['files'].items():
            if path.startswith(prefix) and path!='include/strata/kernels/qwen4_w4a4_expert.hpp':
                need(sha(SEED.parent/'source'/path)==entry['sha256'], f'Seed dependency differs: {path}')
    need(sha(Path(__file__).resolve())==manifest['files']['bench/qwen4_decode/build_w4a4_front.py']['sha256'],'Build driver outside verified tree')
    out=d/'out';out.mkdir(mode=0o700)
    cid=out/'container-id.private'
    need(not guard(name),'Build window closed')
    cmd=['docker','run','--rm','--name',name,'--cidfile',str(cid),'--pull=never','--network=none','--cap-drop=ALL',
         '--security-opt=no-new-privileges','--cpus=1','--cpuset-cpus=12','--user',f'{os.getuid()}:{os.getgid()}',
         '--env','HOME=/tmp','--mount',f'type=bind,src={d}/source,dst=/src,readonly',
         '--mount',f'type=bind,src={SEED},dst=/seed,readonly','--mount',f'type=bind,src={LLAMA},dst=/llama,readonly',
         '--mount',f'type=bind,src={out},dst=/out','--entrypoint','/usr/bin/nice',IMAGE,'-n','19','/bin/sh','-eu','-c',BUILD]
    save(out/'command.private.json',cmd)
    with (out/'build.private.log').open('x') as log:
        p=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
        def stop(signum,_): raise KeyboardInterrupt(signum)
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        try:
            while p.poll() is None:
                need(not (blocked:=guard(name)),f'Build window closed: {blocked}')
                time.sleep(0.5)
        except BaseException:
            p.terminate();p.wait()
            if cid.exists(): sp.run(['docker','rm','-f',cid.read_text().strip()],stdout=log,stderr=sp.STDOUT,check=False)
            raise
    need(p.returncode==0,'CPU compile/link failed; inspect out/build.private.log')
    verify(d/'source',manifest,a.commit)
    need(all(sha(SEED/k)==h for k,h in SEED_PINS.items()),'Seed libs changed')
    status=(out/'toolchain.private.log').read_text()
    need('100000 100000' in status and 'Cpus_allowed_list:\t12' in status and status.splitlines()[-1].strip()=='19','CPU resource evidence differs')
    elf=out/'w4a4_front_probe'
    linkage=output('ldd',str(elf));need('not found' not in linkage and 'libamdhip64' in linkage,'Host linkage differs')
    (out/'host-ldd.private.log').write_text(linkage+'\n')
    cpu=out/'w4a4_front_pack_test'
    need(json.loads((out/'synthetic-pack.private.json').read_bytes())['status']=='PASS_CPU_FRONT32_PACK','Missing synthetic pack evidence')
    result={'pack_cpu':str(cpu),'pack_cpu_sha256':sha(cpu),'status':'PASS_FRONT32_CPU_BUILD','math':MATH,'source_commit':a.commit,'git_tree':manifest['git_tree'],
            'source_archive_sha256':a.source_archive_sha256,'source_files':{k:v['sha256'] for k,v in manifest['files'].items()},
            'elf':str(elf),'elf_sha256':sha(elf),'borrowed_readonly':SEED_PINS,'image':IMAGE,
            'outputs':{p.name:sha(p) for p in out.iterdir() if p.is_file()},
            'gpu_execution':False,'runtime_changed':False,'production_qualified':False}
    rc=d/'build-receipt.private.json';save(rc,result)
    print(json.dumps({k:result[k] for k in ('status','elf','elf_sha256','source_commit','git_tree','image')},sort_keys=True))
    print('build_receipt_sha256='+sha(rc))


if __name__=='__main__': main()
