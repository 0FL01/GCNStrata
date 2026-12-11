#!/usr/bin/env python3
"""CPU-only chunk/credit sensitivity on validated, pinned four-owner PFTRACE.

The retained DAG reader is an explicit hash-pinned input. Exact replay is a
calibration check, not validation of a counterfactual. Owner spans include work,
DMA and waits: they are never summed across owners to infer GPU busy or wall.
No runtime policy, device API, container, source file or input is modified.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

MODEL_SHA = "aa9538876f3c1c7844ebab97a63189dbe3f19c328bd387b2fac876535d66e285"
SOURCE = "b0af266c2c57eb0e437160dfd5ec2ea390767917"
ELF = "64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(path):
    need(sha(path) == MODEL_SHA, "retained DAG model changed")
    spec = importlib.util.spec_from_file_location("retained_chunk_dag", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def replay(model, p, credit=1):
    """FIFO of entire run_impl per owner; at most credit outstanding successors.

    Extra capacity has zero NEW enqueue, transfer or allocation cost. Existing
    measured per-job lags remain. This is an optimistic queue-only sensitivity,
    not an implementation (current two hand buffers cannot simply be reused).
    """
    need(isinstance(credit, int) and credit >= 1, "positive credit")
    n = len(p["chunks"][0])
    tasks = [model.Task("origin", p["first"], ())]
    def add(key, duration, deps):
        tasks.append(model.Task(key, duration, tuple(deps)))
    for j in range(n):
        for owner in range(4):
            work, end = f"work:{owner}:{j:03}", f"end:{owner}:{j:03}"
            deps = [("origin", 0)] if owner == 0 and j == 0 else (
                [(f"end:0:{j-1:03}", p["root_gap"][j])] if owner == 0 else
                [(f"join:{owner-1}:{j:03}", p["launch"][owner-1][j])])
            if owner and j:
                # A queued job may not enter the same mutable Prefill/session
                # before its previous full run_impl, callback included, returns.
                deps.append((f"end:{owner}:{j-1:03}", p["returns"][owner][j-1]))
            add(work, p["service"][owner][j], deps)
            if owner < 3:
                waits = [(work, p["prejoin"][owner][j])]
                if j >= credit:
                    waits.append((f"end:{owner+1}:{j-credit:03}",
                                  p["returns"][owner+1][j-credit]))
                join = f"join:{owner}:{j:03}"
                add(join, p["get_delay"][owner][j], waits)
                add(end, p["end_delay"][owner][j], [(join, 0)])
            else:
                add(end, p["before_callback"][j] + p["callback"][j] +
                    p["after_callback"][j], [(work, 0)])
    result = model.schedule(tasks)
    result["wall_ms"] = (result["end"][f"end:3:{n-1:03}"] + p["tail"])/1000
    return result


def intervals(total, prefix, bulk):
    need(total > 0 and bulk > 0 and all(t > 0 for t in prefix), "chunk domain")
    need(sum(prefix) <= total, "prefix exceeds rows")
    result, left = list(prefix), total-sum(prefix)
    while left:
        t = min(left, bulk)
        result.append(t)
        left -= t
    return result


def integrate(chunks, amounts, begin, rows):
    return sum(amount * max(0, min(begin+rows, c["pos"]+c["rows"])-max(begin, c["pos"])) / c["rows"]
               for c, amount in zip(chunks, amounts))


def resegment(p, sizes, ratio):
    """Preserve position-dependent density; add a declared fixed cost per job.

    ratio is an unmeasured sensitivity parameter in tokens, not the runtime
    pipe value measured as a hardware constant. No additional callback cost,
    shape-dependent kernel loss, extra state rounding or contention is invented.
    Their absence makes a positive result insufficient for a performance claim.
    """
    old = p["chunks"][0]
    need(sum(sizes) == p["top"]["rows"] and min(sizes) > 0, "exact row coverage")
    need(math.isfinite(ratio) and ratio >= 0, "fixed-cost ratio")
    starts = [c["pos"] for c in old]
    positions, pos = [], 0
    for t in sizes:
        positions.append(pos)
        pos += t
    indices = [bisect.bisect_right(starts, pos)-1 for pos in positions]
    result = copy.deepcopy(p)
    result["chunks"] = [[dict(old[0], pos=pos, rows=t) for pos, t in zip(positions, sizes)] for _ in range(4)]
    result["service"], fixed = [], []
    typical_rows = statistics.median(c["rows"] for c in old[:-1])
    for owner in range(4):
        b = statistics.median(p["service"][owner][:-1]) * ratio/(typical_rows+ratio)
        need(min(p["service"][owner]) >= b, "fixed cost exceeds observed service")
        residual = [v-b for v in p["service"][owner]]
        result["service"].append([b+integrate(old, residual, pos, t) for pos, t in zip(positions, sizes)])
        fixed.append(b/1000)
    for field in ("returns", "prejoin", "get_delay", "end_delay", "launch"):
        result[field] = [[row[j] for j in indices] for row in p[field]]
    for field in ("before_callback", "after_callback", "root_gap"):
        result[field] = [p[field][j] for j in indices]
    result["root_gap"][0] = 0
    result["callback"] = [integrate(old, p["callback"], pos, t) for pos, t in zip(positions, sizes)]
    return result, fixed


def calibration(model, records, request):
    p = model.parameters(records, request)
    result = replay(model, p)
    origin = p["top"]["start_us"]
    errors = []
    for owner, chunks in enumerate(p["chunks"]):
        observed = [r for r in records if r["kind"] == "chunk" and r["request"] == request and r["device"] == owner]
        need([c["pos"] for c in observed] == [c["pos"] for c in chunks], "owner log order changed")
        for j, c in enumerate(chunks):
            need(0 < origin <= c["start_us"] <= c["work_end_us"] <= c["end_us"] <= p["top"]["end_us"], "nested timestamps")
            errors += [abs(result["start"][f"work:{owner}:{j:03}"]-(c["start_us"]-origin)),
                       abs(result["end"][f"end:{owner}:{j:03}"]-(c["end_us"]-origin))]
    observed_wall = (p["top"]["end_us"]-origin)/1000
    need(max(errors) < 1e-6 and abs(observed_wall-result["wall_ms"]) < 1e-9, "baseline does not replay exactly")
    return p, {"wall_ms": observed_wall, "max_replay_error_us": max(errors),
               "owner_service_ms": [sum(row)/1000 for row in p["service"]],
               "callback_ms": sum(p["callback"])/1000,
               "chunk_rows": [c["rows"] for c in p["chunks"][0]]}


def planner_proof(source_root, cxx):
    """Compile the actual scalar planner + actual pure QSA admission header.

    GPU APIs are absent. All integer ratios 1..2^20 are executed by the extracted
    production body. Float inputs above one map to these same clamped integers.
    """
    path = source_root/"src/prefill/prefill.cpp"
    source = path.read_text()
    signature = "int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {"
    begin = source.index(signature)
    body = source[begin:source.index("\n}", begin)+2]
    ratio_line = next(line for line in source.splitlines() if line.startswith("int64_t ratio_tokens(double ratio)"))
    code = """#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "src/prefill/q4_qsa_wide.hpp"
int64_t stream_all_min(){return 1024;}
struct Prefill{static int64_t pipeline_chunk(int64_t,int64_t,int,double);};
""" + ratio_line + "\n" + body + r"""
int main(){
 int64_t first=1, old=Prefill::pipeline_chunk(65535,4096,4,1);
 for(int64_t r=2;r<=1048577;++r){
   const int64_t c=r<=1048576?Prefill::pipeline_chunk(65535,4096,4,(double)r):-1;
   if(c!=old){std::printf("range %lld %lld %lld\n",(long long)first,(long long)(r-1),(long long)old);first=r;old=c;}
 }
 for(int64_t n:{32767ll,65535ll})for(int64_t cap:{2560ll,4096ll})
   std::printf("control %lld %lld %lld\n",(long long)n,(long long)cap,(long long)Prefill::pipeline_chunk(n,cap,4,512));
 namespace q=strata::prefill::q4_qsa_wide;
 q::Request req;req.tokens=2560;req.allocation_tokens=4096;req.ordinary_scope=true;req.region_owned=true;
 const uintptr_t base=0x10000000;req.region=(void*)base;req.region_bytes=q::kRegionBytes;
 req.scratch=(float*)(base+q::kScratchOffset);req.stock_floats=q::kStockFloats;
 const uint64_t sizes[]={4096ull*512*4,4096ull*512*4,4096ull*8192*4,4096ull*4096*4,
  4096ull*128*4,4096ull*512*4,4096ull*4096*4,4096ull*4096*2,4096ull*2051*4,256ull*87502*4};
 uint64_t offset=0;for(unsigned i=0;i<q::kPrefixCount;++i){req.prefix[i]=(void*)(base+offset);offset+=(sizes[i]+511)&~uint64_t(255);}
 for(unsigned i=0;i<q::kOutsideCount;++i)req.outside[i]={(void*)(uintptr_t(0x60000000)+i*4096),256};
 const auto good=q::decide(req);req.allocation_tokens=2560;const auto small=q::decide(req);
 std::printf("qsa %d %s %d %s\n",int(good.admitted),good.reason,int(small.admitted),small.reason);
 return good.admitted&&!small.admitted?0:2;
}
"""
    with tempfile.TemporaryDirectory(prefix="qwen4-chunk-cpu-") as temp:
        cpp, exe = Path(temp)/"planner.cpp", Path(temp)/"planner"
        cpp.write_text(code)
        build = subprocess.run([cxx,"-std=c++17","-O2","-I",str(source_root),str(cpp),"-o",str(exe)],
                               capture_output=True,text=True,timeout=30)
        need(build.returncode == 0, "CPU planner compile: "+build.stderr)
        run = subprocess.run([str(exe)],capture_output=True,text=True,timeout=30)
        need(run.returncode == 0, "CPU planner execution: "+run.stderr)
    ranges, controls, wide = [], [], None
    for line in run.stdout.splitlines():
        fields = line.split()
        if fields[0] == "range":
            ranges.append(dict(zip(("ratio_first","ratio_last","chunk"),map(int,fields[1:]))))
        elif fields[0] == "control":
            controls.append(dict(zip(("rows","capacity","chunk"),map(int,fields[1:]))))
        elif fields[0] == "qsa":
            wide = fields[1:]
        else:
            raise ValueError("unexpected CPU planner output")
    need(ranges[0]["ratio_first"] == 1 and ranges[-1]["ratio_last"] == 1048576, "complete ratio sweep")
    need(all(r["chunk"] != 2560 for r in ranges), "same-arena 64K2560 is expressible; revisit conclusion")
    need(wide == ["1","wide4","0","allocation"], "wide allocation guard changed")
    return {"extracted_body_sha256":hashlib.sha256(body.encode()).hexdigest(),
            "generated_translation_unit_sha256":hashlib.sha256(code.encode()).hexdigest(),
            "compiler":subprocess.check_output([cxx,"--version"],text=True).splitlines()[0],
            "integer_ratios_executed":1048576,"ranges_64k_capacity4096":ranges,
            "controls_pipe512":controls,"logical2560_allocation4096_wide_admitted":True,
            "allocation2560_wide_rejected":True,"build_and_device_independent":True}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("model","control","timing","phase-report","selected-config","source-root","out"):
        a.add_argument("--"+name,required=True,type=Path)
    a.add_argument("--cxx",default="g++")
    args = a.parse_args()
    paths = {name:str(getattr(args,name.replace("-","_"))) for name in
             ("model","control","timing","phase-report","selected-config")}
    for name in ("src/prefill/prefill.cpp","src/prefill/q4_qsa_wide.hpp","src/program/generate.cpp",
                 "src/prefill/hc_qwen4.cu","src/prefill/kernels.cu"):
        paths[name] = str(args.source_root/name)
        original = subprocess.check_output(["git","-C",str(args.source_root),"show",SOURCE+":"+name])
        need((args.source_root/name).read_bytes() == original, "qualified source body changed: "+name)
    pins = {name:{"path":path,"sha256":sha(path)} for name,path in paths.items()}
    model = load_model(args.model)
    report = json.loads(args.phase_report.read_text())
    need(report["status"] == "PHASE_COVERAGE_PASS" and report["source_commit"] == SOURCE and
         report["elf_sha256"] == ELF and report["cross_owner_event_sum_used_as_wall"] is False, "phase identity/scope")
    results = []
    for arm, path in (("CONTROL",args.control),("TIMING",args.timing)):
        records = model.parse(path.read_text().splitlines())
        need({r["request"] for r in records} == {1,2}, "exact two-request input")
        for request in (1,2):
            p, observed = calibration(model,records,request)
            n = p["top"]["rows"]
            need(n == (32767 if request == 1 else 65535), "unexpected prompt rows")
            if arm == "TIMING":
                rr = report["requests"][request-1]
                need(rr["traced_rows"] == n and abs(rr["shared_host_wall_ms"]-observed["wall_ms"]) < 1e-8,
                     "persisted phase reader disagrees")
            stock = observed["chunk_rows"]
            bulk = stock[0]
            plans = {"stock":stock,"first512":intervals(n,[512],bulk),
                     "first1024":intervals(n,[1024],bulk),"first2048":intervals(n,[2048],bulk),
                     "first2560":intervals(n,[2560],bulk),"uniform2560":intervals(n,[],2560)}
            if bulk == 4096:
                plans.update(split_first=intervals(n,[2048,2048],4096),
                             ramp=intervals(n,[512,1024,2560],4096),
                             fast_prefix=intervals(n,[2560]*8,4096))
            sensitivity = []
            for ratio in (0,128,256,512,1024):
                for name,sizes in plans.items():
                    transformed, fixed = resegment(p,sizes,ratio)
                    wall = replay(model,transformed)["wall_ms"]
                    if name == "stock":
                        need(abs(wall-observed["wall_ms"]) < 1e-8,"fixed-cost transform changes stock")
                    sensitivity.append({"plan":name,"ratio_tokens_unmeasured":ratio,"rows":sizes,
                                        "owner_fixed_ms_per_chunk":fixed,"wall_ms_proxy":wall,
                                        "saving_ms_proxy":observed["wall_ms"]-wall})
            credits = [{"credit":credit,"wall_ms_proxy":replay(model,p,credit)["wall_ms"],
                        "saving_ms_proxy":observed["wall_ms"]-replay(model,p,credit)["wall_ms"]}
                       for credit in (1,2,3,len(stock))]
            results.append({"arm":arm,"request":request,"observed":observed,"credits":credits,
                            "chunk_sensitivity":sensitivity,"future_return_lag_inference":p["return_inference"]})
    planner = planner_proof(args.source_root,args.cxx)
    need(all(sha(v["path"]) == v["sha256"] for v in pins.values()),"analysis input changed")
    output = {"schema":1,"status":"CPU_CALIBRATION_PASS","source_commit":SOURCE,"elf_sha256":ELF,
              "scope":"diagnostic calibrated sensitivity only; no measured new PP gain", "input_pins":pins,
              "calibrations":results,"actual_source_planner":planner,
              "limitations":["Exact replay is calibration, not counterfactual validation.",
                 "Owner service is a host span, not isolated GPU busy; no cross-owner sum is wall.",
                 "New chunk sizes preserve measured position-density only; new kernel dispatch/cost and numeric state are unknown.",
                 "Fixed-cost ratios are sensitivity assumptions, not estimates from two different prompts.",
                 "Callback duration is conserved by position; new callback fixed costs are omitted.",
                 "Extra credits preserve same-owner full-run FIFO but omit new queue/buffer costs.",
                 "Capacity2560 also disables QSA wide4 and changes allocation, so it is not a pure logical-chunk arm."]}
    with args.out.open("x") as stream:
        json.dump(output,stream,indent=2,sort_keys=True);stream.write("\n")
    print(json.dumps({"status":output["status"],"calibrations":len(results),"out_sha256":sha(args.out),
                      "runtime_changed":False,"device_actions":False}))


if __name__ == "__main__":
    main()
