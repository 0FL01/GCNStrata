"""Original 7..64 KNOWN policy, bounded R2 hardware qualification."""
import hashlib,json
from pathlib import Path
PROOF_SHA='ccd65704ef446979a86944fae728dbbb32b1a09b211eb0eba4de54b9ff3903c2'
RUNTIME_SOURCES={'src/program/generate.cpp': '029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953', 'src/prefill/prefill.cpp': '42c92cb0e442fa228469852bed4b81c4f2860a52057efaafd6fc270843d5fc5f', 'include/strata/prefill/prefill.hpp': 'ba94250cc7a17c76796fa45def11571f8c36728bfc190717a8051b463a538f15'}
ALL_LIBRARIES={'libstrata_core.a': '802101f2a0403c7ac2841ca6d18756e555f55ee8f407d2999fa738de1e906a47', 'libstrata_engine.a': 'fc06aa1ef5af20d774c0c9909201b304dc9ccba4b9c9a1cc3d26360174ee65e7', 'libstrata_kernels.a': 'bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1', 'libstrata_kernels_cpu.a': 'cb5853957c7913d551f06a578571b1d32404f036ce9435d781e3c4b1071537bc', 'libstrata_mmq.a': '57a56d013e90c12b75b3507f1212bcb5c4db113b7e7add04b960dc133f3a8966', 'libstrata_mmq_w4a4.a': '210bbf85ff3c5d6c6abedc1d2843b63081fd1ad8cd872c9ba957a610b129fe59', 'libstrata_prefill.a': '5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af', 'libstrata_qwen35.a': '83fdd69b62b2a5f1794cac6ebd1f3423e760f55cc5e1b86825948054c6dc6891', 'libstrata_spec.a': '5dcd4607589fd6377f7b4f31519abd560549d430ac6596afb1d122a118034452'}
N4_OBJECT='CMakeFiles/strata_prefill.dir/src/prefill/hc_bf16_n4.cu.o'
N4_SHA='191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
R2_ENV={'DO_NOT_TRACK': '1', 'HF_HUB_DISABLE_TELEMETRY': '1', 'STRATA_DISABLE_TELEMETRY': '1', 'STRATA_Q4_0_MMQ': '1', 'STRATA_GFX906_SCORES_LONG': '1', 'STRATA_MMQ_DIRECT': '1', 'STRATA_MMQ_RING_DIRECT': '0', 'STRATA_STAGER_THREADS': '4', 'STRATA_STAGER_RING': '16', 'STRATA_STAGER_BATCH': '4', 'STRATA_GDN_SEG': '1', 'STRATA_NO_PCIE_GROUP': '1', 'STRATA_LOOP_CPU_ROLE_VIEW_IQ': '1', 'STRATA_Q5_0_MMQ': '1', 'STRATA_DEQUANT_WIDE': '1', 'STRATA_VERIFY_ALL_RESIDENT': '0', 'STRATA_GFX906_Q6_DENSE': '1', 'STRATA_GFX906_BF16_DENSE_W2': '1', 'STRATA_MMQ_DIRECT_UD': '1', 'STRATA_MMQ_DIRECT_LOG': '0', 'STRATA_VERIFY_NO_PCIE_STAGING': '1', 'STRATA_HTTP_BUDGET_NATURAL_DONE': '1', 'STRATA_GFX906_Q5_DOWN_LDS': '1', 'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_UD_T1_CPU_ROLE_VIEW': '1', 'STRATA_PENALTY_PW2': '1', 'STRATA_KNOWN_PP4': '0', 'STRATA_MTP_STAGE0': '0', 'STRATA_PIPELINE_COUPLED': '0', 'STRATA_HC_BF16_N4_SHORT': '1', 'STRATA_HC_BF16_N4_DIRECT_SHORT': '1', 'STRATA_UD_T1_HC_N4_SHORT': '1'}
ENV=dict(R2_ENV,STRATA_KNOWN_PP4='1')
HC_ENV_DELTA={'STRATA_HC_BF16_N4_SHORT': '1', 'STRATA_HC_BF16_N4_DIRECT_SHORT': '1', 'STRATA_UD_T1_HC_N4_SHORT': '1'}
KNOWN_ENV_DELTA={'STRATA_KNOWN_PP4':'1'}
def validate_proof(path):
 p=Path(path);assert hashlib.sha256(p.read_bytes()).hexdigest()==PROOF_SHA
 q=json.loads(p.read_text())
 assert q['status']=='ROOT_KNOWN_PP4_R2_BOUNDED_POLICY_QUALIFIED'
 assert q['schema']=='stock-t1-known-r3-qualified-v1'
 assert q['qualified_ELF']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
 assert q['qualified_runtime_commit']=='982eaa89ca79150e99f795ac1055e745a0afe242'
 assert q['policy_delta']==KNOWN_ENV_DELTA and q['admission_rows']==[7,64]
 assert q['known_width']==6 and q['prefill_credits']==4 and all(q['gates'].values())
 assert q['original_runtime_source_unchanged']and q['default_remains_OFF']
 assert q['working_context']==262144 and q['owner_slots']==[4271,4026,4098,3549]
 assert q['AgentOps']['KNOWN_dispatch_counts']==[0,0]and q['AgentOps']['attributed_speedup']is False
 assert q['semantic']['logit']['C0_passed']==q['semantic']['logit']['N1_passed']==21
 assert q['semantic']['save']['C0_passed']==q['semantic']['save']['N1_passed']==16
 assert len(q['semantic']['logit']['C0_failed'])==8
 assert q['semantic']['logit']['C0_N1_case_results_exact']and q['semantic']['save']['C0_N1_case_results_exact']
 return q
