#!/usr/bin/env python3
"""NC-only reproducible source audit; no native process, build, SSH or HTTP.

Default prints JSON. --output writes a NEW audit and sibling .spans.json only.
All runtime source is read from the explicit canonical R2 commit and checked
against current bytes; this program never changes G or a frozen input.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

A = Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G = Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
COMMIT = '982eaa89ca79150e99f795ac1055e745a0afe242'
ELF = '322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
SOURCES = {
 'src/program/generate.cpp': '029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953',
 'src/core/mtp.cpp': '3fa1eab45430a5d6c046b55b8e06fd7dcbbec1d0a8db403c3b2412c0ac41f6ea',
 'include/strata/core/mtp.hpp': '8a54c37998cf0f109c7619651e4ad8eb296be1f3cc8dbb55d4bcfece3f92828f',
 'src/core/native_head.cpp': '5c69aeffb3f00ed08f881fe3c6a1bdb4efea2dba73e148c788c995e6b239191a',
 'include/strata/core/native_head.hpp': '62909bd7fdec839b05c2544a48551e93b912b349b6e38c911cf63ab979b04db9',
 'src/core/verify.cpp': '9b397a7064848283db8f82b97119320bcdf488dd27d98247de6418df4b68353c',
 'include/strata/core/verify.hpp': 'd005d9a9571108add959db119f14b54640255abce8e6156f83b71a3cf08efd7b',
 'src/core/expert_source.cpp': '2f46fd0ab6f7644aa2f1007ae94fe727b807eba5150eade9d41e121319f66643',
 'src/kernels/cpu/native_expert.cpp': 'c9e598d0f8c6a44e9c6f2ef329b30dc2ae9b0ec0ae49246d347d92e6a7466e60',
 'src/prefill/prefill.cpp': '42c92cb0e442fa228469852bed4b81c4f2860a52057efaafd6fc270843d5fc5f',
 'include/strata/program/draft_kv_plan.hpp': '901fecf9dd79429188babc420cdf92658c995ee241743556c8b3bc8266f37d1a',
 'include/strata/hip_compat/cuda_runtime.h': 'cf7e0932796cb028065b3bee15f432fef28a6abd5861c44a02c478f784a8c758',
 'src/core/conversation_snapshot.cpp': 'fe6e3fecd4c7f7d2e4941ab9ac903369e4e17a4fb8c2df1fce6f40ce20c409ce',
 'include/strata/core/conversation_snapshot.hpp': '46f4116f49248b0997ab0724548b0b86057543448be22c92fb058d8c87ed45e2',
}
SPANS = {
 'src/program/generate.cpp': [(1401,1421),(2185,2202),(3887,3912),(4402,4410),(4560,4570),
  (4656,4685),(4723,4739),(5745,5790),(6273,6294),(6334,6351),(6786,6830),
  (9862,9914),(10452,10524),(10625,10708),(10833,10894),(11119,11123),
  (11141,11183),(11547,11578),(14657,14679),(14826,14879),(15283,15325),
  (16590,16687),(16879,17025),(17079,17234),(17237,17250),(17788,17818)],
 'src/core/mtp.cpp': [(254,280),(305,346),(349,447),(451,477),(552,566),
  (745,807),(843,894),(1024,1064),(1136,1147),(1512,1537),(1540,1560),
  (1580,1601),(1634,1679),(1734,1784),(1904,2024)],
 'include/strata/core/mtp.hpp': [(44,104),(124,158),(208,244)],
 'src/core/native_head.cpp': [(194,298)],
 'src/core/verify.cpp': [(2863,2984),(3674,3697),(4804,4857)],
 'include/strata/core/verify.hpp': [(354,360)],
 'src/core/expert_source.cpp': [(4015,4051)],
 'src/kernels/cpu/native_expert.cpp': [(133,149),(263,282)],
 'src/prefill/prefill.cpp': [(1964,2009),(5354,5395),(5432,5447),(5540,5578)],
 'include/strata/program/draft_kv_plan.hpp': [(1,44)],
 'include/strata/hip_compat/cuda_runtime.h': [(96,108)],
}
EVIDENCE = {
 't1-hc-release-preparation-v1/actual-deployment/deployed.json': '91b99160738ea67b19c350dd47c896688df04149a6f9dfd3b04b9964dd8168b0',
 't1-hc-release-preparation-v1/actual-release/config.json': 'c9a0c9e5c410bad89f93e3a2e0a7ee51ca6a23a68ea5bc6d318a93e1f908749f',
 't1-selected-hc-lease-r2-v1/kit-manifest.json': 'b64617dc25d1420e6312501527c8c57f600d089af379b355e13eeca50ad55430',
 't1-selected-hc-lease-r2-v1/t1-lease-pins.json': '2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0',
 't1-longpp-agentops-profile-v1-root-analysis.json': 'bdb1766339c222a8ea576b13f0d24ba238a888d031d44fcc8c29400e8ee9b9be',
 't1-hc-short-default-pw2-state-v2-raw/run/02-N1/00-T1/engine.log': '5dd9f03eaec4929b05d84f0210957ccf8e63d79874c47aac21ab76e54de680ea',
 't1-pw2-default-profile-v2/agentops-input.json': 'fc98db2d747f2cfa4ba3de4e77f3070bbda0799b2e02b899a2bd6c31c6445ab8',
 't1-longpp-agentops-profile-v1/prompt-ids.json': 'd27927ee70d4753aeb2f6daf9caf71db9420b0a454de7ee434b8a5220110b052',
 't1-hc-short-pw2-abba-v2/prompt-ids.json': '2c8d90ad18d245eb70f99f725cd95da6fd9d2b0762e6f90a75b36e51b14980b8',
}

def sha(b): return hashlib.sha256(b).hexdigest()
def encoded(x): return (json.dumps(x, ensure_ascii=False, indent=2, sort_keys=True)+'\n').encode()

def review():
    source_info = {}; texts = {}; excerpts = {}
    for fn, pin in SOURCES.items():
        canonical = subprocess.check_output(['git','-C',str(G),'show',COMMIT+':'+fn])
        actual = (G/fn).read_bytes()
        assert actual == canonical and sha(actual) == pin, ('source drift',fn)
        texts[fn] = actual.decode()
        source_info[fn] = dict(sha256=pin, bytes=len(actual), current_equals_canonical=True)
        lines = actual.splitlines(keepends=True)
        excerpts[fn] = []
        for a,b in SPANS.get(fn,[]):
            assert 0 < a <= b <= len(lines)
            raw = b''.join(lines[a-1:b])
            excerpts[fn].append(dict(first_line=a,last_line=b,sha256=sha(raw),text=raw.decode()))
    evidence = {}
    for fn,pin in EVIDENCE.items():
        b = (A/fn).read_bytes(); assert sha(b)==pin, ('evidence drift',fn)
        evidence[fn] = dict(sha256=pin,bytes=len(b))
    cfg=json.loads((A/'t1-hc-release-preparation-v1/actual-release/config.json').read_bytes())
    env=cfg['env']; assert env['STRATA_MTP_STAGE0']=='0'
    for key in ('STRATA_UD_T1_CPU_ROLE_VIEW','STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT'):
        assert env[key]=='1'
    assert env['STRATA_KNOWN_PP4']=='0' and 'STRATA_IQ_MT_MIN' not in env
    assert 'STRATA_SPLIT_MTP_BATCH' not in env and 'STRATA_MTP_PREFILL_SYNC' not in env
    assert 'STRATA_MTP_FULL_HEAD' not in env
    deployed=json.loads((A/'t1-hc-release-preparation-v1/actual-deployment/deployed.json').read_bytes())
    pins=json.loads((A/'t1-selected-hc-lease-r2-v1/t1-lease-pins.json').read_bytes())
    assert pins['selected']['ELF']==ELF and pins['selected']['commit']==COMMIT
    assert deployed['actual_ELF']==ELF and deployed['commit']==COMMIT
    assert pins['automatic_previous_baseline_fallback'] is False
    profile=json.loads((A/'t1-longpp-agentops-profile-v1-root-analysis.json').read_bytes())
    assert profile['actual_ELF']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
    clean=profile['processes'][0]; assert clean['arm']=='00-CLEAN'
    row=next(x for x in clean['requests'] if x['tag']=='cold-actual-runconfig-15635')
    assert row['input_tokens']==15635 and row['output_tokens']==512
    decode=profile['sections']['emitted_decode']
    long_ids=json.loads((A/'t1-longpp-agentops-profile-v1/prompt-ids.json').read_bytes())['runconfig-15635']
    tool=json.loads((A/'t1-pw2-default-profile-v2/agentops-input.json').read_bytes())
    assert len(long_ids)==15635 and len(tool['ids'])==6844
    assert sha(json.dumps(long_ids,separators=(',',':')).encode())==row['input_ids_sha256']
    assert sha(json.dumps(tool['ids'],separators=(',',':')).encode())==tool['ids_sha256']
    lcp=next((i for i,(a,b) in enumerate(zip(long_ids,tool['ids'])) if a!=b),min(len(long_ids),len(tool['ids'])))
    assert lcp==865
    log=(A/'t1-hc-short-default-pw2-state-v2-raw/run/02-N1/00-T1/engine.log').read_text()
    assert 'draft layer loaded, 814 MiB of VRAM (experts 675, dense 111)' in log
    assert 'draft head over 58963 tokens (118.1 MiB)' in log
    g=texts['src/program/generate.cpp']; m=texts['src/core/mtp.cpp']
    assert 'o.pipeline_windows == 2 && o.spec == 6 && !mtp_first' in g
    assert 'mtp.set_source_R(V1(A).final_R(0));' in g
    assert 'while (chain_kind != 0 && mtp.chain_live())' in g
    assert 'if (mtp.device() != m.device) return decline(' in texts['src/prefill/prefill.cpp']
    assert 'cudaMemcpyDeviceToDevice, cs_)' in m
    findings=[
      dict(id='admission', refs=['generate.cpp:9862-9914','generate.cpp:4560-4570'],
       conclusion='Current R2 rejects role-views with actual mtp_first. The exclusion is a qualified-shape boundary, not a CPU role-view data dependency established by these consumers. A separate default-OFF strict opt-in is required; do not remove !mtp_first globally.'),
      dict(id='target_cpu_views', refs=['generate.cpp:1401-1421','expert_source.cpp:4015-4051','mtp.cpp:320-346,1144-1410'],
       conclusion='SplitDrive selects target plan/cache/PCIe owner by layer. Views use immutable host GGUF ranges and retain <=4-row fallback. MTP has its own resident expert allocation; it does not call the ordinary target Drive.'),
      dict(id='embedding_PLE_RoPE', refs=['native_head.cpp:194-298','generate.cpp:3887-3912,5768-5779','mtp.cpp:1024-1064,1136-1141,1770-1784'],
       conclusion='Native embedding is one portable mapped host table, or primary-device VRAM fallback; gather occurs on the drafter stream. GPU0 is valid in both cases. MTP binds primary wt and primary SessionState when first; draft RoPE tables belong to that session. PLE access in serial draft is host-side prefetch with a local prev copy, not mutation of target PLE. Pipeline chain itself does not read target PLE.'),
      dict(id='decode_residual_lifetime', refs=['generate.cpp:10653-10686,16900-16917,17087-17095,17154-17234','mtp.cpp:1904-2024','verify.cpp:2863-2984,4804-4857'],
       conclusion='Last-owner done/pl_finish precedes copying final R on the drafter stream. The next opposite-parity final window may run concurrently, but reuse of the source final-R parity cannot occur before the next verdict waits for the chain. Target commit writes GDN/PLE/indexer state, not final R. Own pl_mtp_R stays stable; chain_live prevents overlapping reuse.'),
      dict(id='ordinary_prefill', refs=['generate.cpp:11547-11578','draft_kv_plan.hpp:28-41','prefill.cpp:1964-1986,5432-5440','mtp.cpp:1540-1549,1586-1679'],
       conclusion='MTP-first explicitly disables the last-owner batched draft-KV attempt; the direct method also rejects another device. Existing per-group HIP synced MtpDrafter::prefill copies final-owner rows to GPU0 and returns after consumption; prefill on_chunk waits target stream first. This is safe lifetime ordering but adds cross-device residual traffic. Current R2 split-batch and prefill-sync overrides are absent.'),
      dict(id='commit_STOP_snapshot', refs=['generate.cpp:10869-10894,11119-11123,14657-14679,14826-14879,16921-16945,17098-17124,17209-17234,17788-17818'],
       conclusion='Doomed target fronts finish then restore and replay the retained commit. STOP bounds exposed inputs, waits undo, drains target owner streams and mtp.stream before cache/next request. Snapshot/restore/draft verification selects owner0 when mtp_first, and existing all-owner diagnostic tags draft hash there. No T2 or last-owner snapshots may be injected. Generic pl_drain has inherited non-propagating sync/error handling; do not describe source alone as hardware error-path proof.'),
      dict(id='other_guards_untouched', refs=['generate.cpp:5748-5751,12805-12812,15283-15299','verify.cpp:3674-3697'],
       conclusion='Two-device borrowed head, recoverable reserve512 and primary commit-overlap do not admit this four-owner path. KNOWN_PP4 expressly excludes mtp_first; retain flag0 and its guard. Ordinary four-owner known prompt tail remains sequential verified windows with synchronous MTP consumption.'),
      dict(id='memory_and_numerical_policy', refs=['generate.cpp:4723-4739,5768-5773,6273-6286,6334-6351,6786-6809','mtp.cpp:552-566,843-884'],
       conclusion='Load is before cache sizing. Moving 814-MiB-rounded drafter allocation changes free bytes seen on owners0/3; GPU0 additionally reserves bind_bytes for copied subset/head logits. Last-owner stage_room sees freed load allocation and uses variable native per-layer strides. Main head stays owner3; startup temporarily gathers subset there then copies to0. Old profile order is unchanged, resident counts need actual measurement. CPU/GPU service changes can alter floating reductions/trajectories with default CPU2: this is a placement policy, not an exact arithmetic optimization.'),
    ]
    report=dict(
      schema='t1-mtp-stage0-independent-source-audit-v1',
      status='SOURCE_AUDIT_SUPPORTS_BOUNDED_DEFAULT_OFF_CANDIDATE_NOT_QUALIFIED',
      canonical_commit=COMMIT, selected_ELF=ELF, source_files=source_info, evidence=evidence,
      source_excerpts_sha256=sha(encoded(excerpts)),
      method=dict(NC_only=True,canonical_git_show_and_current_bytes_verified=True,
       source_edits=False,GPU_build_MI50_HTTP_calls=False,production_mutated=False,
       existing_profile_root_analysis_rehashed=True,full_profile_raw_replayed_here=False),
      selected_environment={k:env[k] for k in ('STRATA_MTP_STAGE0','STRATA_KNOWN_PP4','STRATA_UD_T1_CPU_ROLE_VIEW','STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT')},
      profile_scope=dict(runtime_ELF=profile['actual_ELF'],current_R2=False,
       target_clean=row,decode_owner_kernel_union_ms=decode['owner_kernel_union_ms'],
       emitted_decode_unmatched_launches=profile['unmatched_launches_by_phase']['emitted_decode'],
       emitted_decode_complete_correlation_field=decode['target_bidirectional_correlations_complete'],
       full_request_unmatched_launches=profile['unmatched_launches_by_phase']['full_request'],
       traced_TG_overhead_percent=profile['latency_comparisons'][row['tag']]['tg_ms']['percent'],
       union_times_additive_savings=False,causal_DAG_or_HBM_or_PMC_claim=False),
      findings=findings, new_concrete_ownership_blocker_found=False,
      current_admission_blocker='Existing t1_pp4_shape requires !mtp_first. Do not bypass with role views disabled.',
      proposed_admission=dict(flag='STRATA_UD_T1_MTP_STAGE0',parse='absent/0 defaultOFF; exactly1 ON; every other string error',
       novel_conditions=['t1_view==true','explicit STRATA_MTP_STAGE0 exactly1','mtp_first==true','mtp.device()==0',
        'last_st!=nullptr && last_st->dev==3','pipeline_windows==2/spec==6/mtp_max_t==2',
        'captured/static4owner/split10,23,36/full-target/no-head-alias same existing role-view guards',
        'owned PP4096/no borrower for this initial scope','native subset head and native embedding available',
        'KNOWN_PP4 explicitly0 for this experiment'],
       unchanged_default='Replace the one shape conjunct with (!mtp_first || separately_admitted_new_mode); retain every other guard. New flag1 without its whole admission errors rather than silently reverting.',
       kernel_or_precision_change=False),
      transfer_payload_math=dict(bytes_per_residual_row=40960,W2_bytes=81920,max8_rows_bytes=327680,
       cold15635_bulk_max_rows=15634,cold15635_bulk_residual_bytes=15634*40960,
       meaning='Payload implied by cudaMemcpyAsync calls, not measured PCIe/HBM bytes or latency. Effective peer route and host blocking need hardware receipts.'),
      clean_screen=dict(name_proposal='t1-mtp-stage0-native-abba-v1',frozen=False,
       lease_kit='t1-selected-hc-lease-r2-v1',arms=['OFF','ON','ON','OFF'],fresh_process_each=True,
       same_candidate_ELF_each=True,candidate_ELF=None,
       delta={'OFF':{'STRATA_UD_T1_MTP_STAGE0':'0','STRATA_MTP_STAGE0':'0'},'ON':{'STRATA_UD_T1_MTP_STAGE0':'1','STRATA_MTP_STAGE0':'1'}},
       constant_policy='R2 env/args + DECODE_TIMING1; HC3ON,roleON,PW2/spec6/W2,CPUdefault2,old profile,owned4096,pipe0,reserves1600/2300/2300/2300,INT8 resident32768',
       schedule=[['warm-I06',6144,1,False],['warm-PW2-C04',241,32,False],
        ['cold-real-runconfig',15635,512,False],['cold-C04',241,512,False],['cold-C01',185,256,False],
        ['actual-tool-prime',6747,1,True],['equal-prefix',6747,1,True],['FIRST-actual-tool-append97',6844,128,True],['after-C04',241,512,False]],
       schedule_C01_n_to_validate_against_pinned_fixture=True,
       long_and_tool_ID_LCP=lcp,
       expected_cache='long fresh0; C04/C01 fresh0; first tool prime0 (shared long/tool LCP865, first completed system boundary862<2048); equal prompt3562; append97 resume6747/read97. Assert actual, never relabel fallback.',
       input_oracles='Full immutable fixture IDs and native options; actual resume/read/PP partitions retained. No prior output trajectory oracle transplanted.',
       exact_oracles='Same mode repeats and same immutable inputs/finish contract; cross-placement outputs and MTP may differ and are reported, not false exact-gated. All raw work/cache counters retained separately.',
       evidence=['actual candidate identity + explicit flag + drafter CUDA0/3','target owner geometry and unchanged reserves',
        'per-owner slots/stride bytes/free-VRAM ledger, no resize retries or unreported policy fallbacks',
        'actual PW2 window counters, MTP accepted/offered, forced-chain disagreements, chain late, host staging counter',
        'PP/TG/TTFT/wall and output counts separately; natural EOS kept; warmup/capture excluded',
        'no claim of GPU staging time from cumulative host launch counters','QUIT + owned cleanup + selected R2 restore']),
      subsequent_required_gates=[
       'Candidate OFF bridges R2 source/ELF/math before testing changed placement. All build libraries identical if change is host admission only.',
       'Stage0 same-policy functional state/ID test: normal repeats; ragged caps; accepted and rejected windows; dedicated actual nonterminal force-miss; STOP during decode and PP; reset and fixed continuations; parked remount with draft owner0 verification; 64K and 256K.',
       'Main committed target fields/logical prefix are compared only for matched same-policy/PP partition histories. Raw MTP/stale/pooled spare bytes retained; physical hash is not universal authoritative frontier. Default CPU2 force-miss versus normal may change grouped reductions: compare matched force policies, not falsely forced==normal.',
       'Frozen real AgentOps tasks and stable-feedback heldouts, same golden tests/budgets/sampler; task correctness/time-to-tests-pass/tokens/tools/retries plus existing semantic probe pass-set nonregression. Source/long native speed is not quality qualification.',
       'Authenticated HTTP, actual selected binary, normal lease and last-qualified R2 recovery before any promotion. No T2 snapshots.'],
      performance_measured_for_candidate=False,quality_qualified=False,production_qualified=False,
      limitations=['Source audit cannot prove four-gfx906 HIP cross-device copy latency/error behavior.',
       'Published profile is traced R1; direct subtraction of owner unions is invalid and HC R2 timing needs matched clean control.',
       'Changing expert cache capacity changes CPU/GPU dispatch despite unchanged weights/quantization.',
       'Fallback E9 remains disabled and KNOWN_PP4 remains0; no additional donor directions or kernels proposed.'])
    return report,excerpts

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path);args=ap.parse_args()
    r,s=review()
    if args.output is None: print(encoded(r).decode(),end='');return
    out=args.output; spans=out.with_suffix('.spans.json')
    assert out.parent.resolve()==A.resolve() and not out.exists() and not spans.exists()
    with spans.open('xb') as f:f.write(encoded(s))
    with out.open('xb') as f:f.write(encoded(r))
    print(json.dumps({'status':r['status'],'output':str(out),'sha256':sha(out.read_bytes()),'spans':str(spans),'spans_sha256':sha(spans.read_bytes())}))

if __name__=='__main__':main()
