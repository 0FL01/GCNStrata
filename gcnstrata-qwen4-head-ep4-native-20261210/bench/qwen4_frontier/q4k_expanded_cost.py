#!/usr/bin/env python3
"""Source-byte/service scenarios from retained routing/trace; no GPU execution."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct

ROUTING_SHA = "e28e9e636e6dbfe13ddfc170c315fa0c39d8b9cc79855d8e88a9b7ceec0956c7"
WIDTHS = (8, 16, 24, 32, 40, 48, 64)
Q4_I = {8:64,16:128,24:64,32:128,40:128,48:128,64:128}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_j(rows):
    return min(WIDTHS, key=lambda j:(rows+j-1)//j)


def route_cost(routes, tokens, order):
    counts=Counter(routes[:tokens*8])
    assert len(routes)>=tokens*8 and all(0<=e<256 for e in counts)
    experts=sorted(counts)
    if order=="full":
        span=len(experts)//16*16
        experts[:span]=sorted(experts[:span],key=lambda e:(counts[e],e))
    else:
        assert order=="id"
    histogram=Counter();qs=ctas=outputs=0
    for at in range(0,len(experts),16):
        group=experts[at:at+16];j=selected_j(max(counts[e] for e in group));i=Q4_I[j]
        live=(1024//i)*sum((counts[e]+j-1)//j for e in group)
        histogram[j]+=1;ctas+=live;qs+=live*i*8*128;outputs+=live*i*j
    active=len(experts);expand_read=active*1024*8*128;expand_write=active*1024*8*256
    extra=qs+expand_read+expand_write
    return {"tokens":tokens,"order":order,"active_experts":active,"selected_J_groups":dict(histogram),
        "live_GU_CTAs":ctas,"padded_GU_values":outputs,"useful_GU_values":tokens*8*1024,
        "stock_QS_load_source_bytes":qs,"candidate_QS_load_source_bytes":2*qs,
        "extra_LDS_QS_store_source_bytes":qs,"expand_read_source_bytes":expand_read,
        "expand_write_source_bytes":expand_write,"extra_no_cache_source_bytes":extra,
        "serial_service_scenario_ms_at_760GB_s":extra/760e9*1000,
        "scope":"source byte extents; not HBM transactions, measured memory time, lower bound on wall time or PP gain"}


def trace_cost(path):
    groups=defaultdict(Counter);shapes=defaultdict(Counter)
    with Path(path).open() as source:
        for line in source:
            if not line.startswith(("PFTRACE route ","PFTRACE mmq ")):
                continue
            d={k:int(v) for k,v in re.findall(r"(\w+)=(-?\d+)",line)}
            key=(d["request"],d["device"])
            if line.startswith("PFTRACE route ") and d.get("gu_type")==12:
                groups[key]["layer_calls"]+=1
                groups[key]["active_expert_instances"]+=d["experts"]
                shapes[d["request"]][d["rows"]]+=1
            elif line.startswith("PFTRACE mmq ") and d.get("type")==12 and d.get("w_rows")==1024 and d.get("w_cols")==2048:
                groups[key]["stock_QS_load_source_bytes"]+=d["useful_ctas"]*d["I"]*8*128
    results=[]
    for (request,owner),row in sorted(groups.items()):
        active=row["active_expert_instances"]
        read=active*1024*8*128;write=active*1024*8*256
        extra=read+write+row["stock_QS_load_source_bytes"]
        results.append({"request":request,"owner":owner,**row,"expand_read_source_bytes":read,
            "expand_write_source_bytes":write,"extra_no_cache_source_bytes":extra,
            "serial_service_scenario_ms_at_760GB_s":extra/760e9*1000})
    return {"per_owner":results,"actual_Q4_call_rows_histogram":dict(shapes),
        "scope":"retained instrumented R1 call counts only; do not equate startup pipe512 to every MMQ batch, and do not sum owner service scenarios as PP wall time"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--routing",required=True,type=Path)
    ap.add_argument("--trace",required=True,type=Path)
    ap.add_argument("--micro",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    assert sha(args.routing)==ROUTING_SHA,"actual routing changed"
    routes=list(struct.unpack("<20480i",args.routing.read_bytes()))
    historical=[]
    for line in args.micro.read_text().splitlines():
        row=json.loads(line)
        if row.get("pair")==[12,13] and row.get("hint")==0 and row.get("order") in ("id","full"):
            historical.append({k:row[k] for k in ("order","schedule","chain_ms","exact","tokens")})
    report={"kind":"Q4_K_EPHEMERAL_CODES_SOURCE_COST_V1",
        "source_sha256":{"routing":sha(args.routing),"trace":sha(args.trace),"retained_micro":sha(args.micro)},
        "staging_capacity_bytes":536870912,"outer_stage_guard_bytes":512,
        "full_A256_LDS_bytes":45376,"selected_A128_halves_LDS_bytes":28992,
        "LDS_scope":"Q4_K I128/J64 four waves; source allocation, not measured occupancy",
        "actual_capture_prefix_scenarios":[route_cost(routes,t,order) for t in (1,33,257,512,2560) for order in ("full","id")],
        "actual_R1_trace":trace_cost(args.trace),"retained_single_process_micro_ms":historical,
        "compiled_unpack_savings":None,"compiled_unpack_CSE_or_hoisting":None,
        "source_operations_per_full_K_output":{"dot4":512,"mask":512,"right_shift_nonzero":256,
            "scope":"unoptimized expression counts only; never a dynamic ISA saving claim"},
        "interpretation":[
            "The global staging removes source nibble expressions from the consumer and leaves Q4 metadata/fold unchanged.",
            "Expanded global code loads and LDS code writes double. Expansion reads packed qs and writes codes every candidate chain.",
            "760 GB/s is a separately measured standalone HBM service anchor, not an effective bandwidth assertion for this workload.",
            "Cache reuse, line amplification, instruction hoisting, LDS issue and changed spills/occupancy require actual compile/counters/timings.",
            "The next decision uses clean expand+GU+originalDown timing. Standalone GU timing without expansion cannot admit the hypothesis."],
        "GPU_execution":False,"performance_prediction":False,"production_change":False}
    with args.output.open("x") as target:json.dump(report,target,indent=2);target.write("\n")
    print(json.dumps({"output":str(args.output),"sha256":sha(args.output),"GPU_execution":False}))


if __name__=="__main__":
    main()
