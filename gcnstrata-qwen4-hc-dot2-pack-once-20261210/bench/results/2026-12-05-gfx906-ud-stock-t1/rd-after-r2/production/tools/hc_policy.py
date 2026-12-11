"""Pure HC R2 policy/proof contract. No I/O, build or qualification on import."""
import re

ELF = '322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
R1_ELF = '404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
BUILD_BASE_ELF = 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
R1_COMMIT = '9b506394674ac6165c06005c78295221365a50fa'
R1_ROOT_PROOF_SHA = '1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
R1_QUALIFICATION_SHA = 'b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
RUNTIME_SOURCES = {
    'src/program/generate.cpp':'029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953',
    'src/prefill/prefill.cpp':'42c92cb0e442fa228469852bed4b81c4f2860a52057efaafd6fc270843d5fc5f',
    'include/strata/prefill/prefill.hpp':'ba94250cc7a17c76796fa45def11571f8c36728bfc190717a8051b463a538f15',
}
N4_OBJECT = 'CMakeFiles/strata_prefill.dir/src/prefill/hc_bf16_n4.cu.o'
N4_SHA = '191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
BASE_ALL_LIBRARIES = {
 'libstrata_core.a':'802101f2a0403c7ac2841ca6d18756e555f55ee8f407d2999fa738de1e906a47',
 'libstrata_engine.a':'fc06aa1ef5af20d774c0c9909201b304dc9ccba4b9c9a1cc3d26360174ee65e7',
 'libstrata_kernels.a':'bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1',
 'libstrata_kernels_cpu.a':'cb5853957c7913d551f06a578571b1d32404f036ce9435d781e3c4b1071537bc',
 'libstrata_mmq.a':'57a56d013e90c12b75b3507f1212bcb5c4db113b7e7add04b960dc133f3a8966',
 'libstrata_mmq_w4a4.a':'210bbf85ff3c5d6c6abedc1d2843b63081fd1ad8cd872c9ba957a610b129fe59',
 'libstrata_prefill.a':'683dc2baad5fcbc806d339f66613a4250895c80ed5dd5587692775b45d684349',
 'libstrata_qwen35.a':'83fdd69b62b2a5f1794cac6ebd1f3423e760f55cc5e1b86825948054c6dc6891',
 'libstrata_spec.a':'5dcd4607589fd6377f7b4f31519abd560549d430ac6596afb1d122a118034452',
}
ALL_LIBRARIES = dict(BASE_ALL_LIBRARIES, **{'libstrata_prefill.a':'5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af'})
FOUR_LIBRARIES = {k:ALL_LIBRARIES[k] for k in ('libstrata_engine.a','libstrata_kernels.a','libstrata_prefill.a','libstrata_spec.a')}
HC_ENV_DELTA = {'STRATA_HC_BF16_N4_SHORT':'1','STRATA_HC_BF16_N4_DIRECT_SHORT':'1','STRATA_UD_T1_HC_N4_SHORT':'1'}
KNOWN_ANALYSIS = {
 'shadow':('t1-hc-short-state-v1','41581e878528409de0f6eb209bd8031ea1be3c7cf75b67821dabb68c6c2446c1','ROOT_T1_HC_SHORT_SHADOW_STATE_REPLAY_PASS'),
 'abba':('t1-hc-short-pw2-abba-v2','cb6b509e506a28f8fd52b194825e0cba36e8a46f458b1a65c23df938ceaf9aae','ROOT_T1_HC_PW2_ABBA_CORE_REPLAY_PASS_STRICT_WORK_COUNTER_FAIL_RETAINED'),
 'state':('t1-hc-short-default-pw2-state-v2','7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82','ROOT_T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS'),
}
HELDOUT_GATE = 't1-hc-profile-feedback-heldout-v1'
HELDOUT_STATUS = 'ROOT_T1_HC_HELDOUT_APPLICATION_EXACT_PASS'
HELDOUT_ANALYSIS_SHA = 'ebbfb86ee70c72a5a66e903ee7ef94c4ea9d76bdcdd2e1bda63b85c6d47c76aa'
CURATED_SOURCE_PINS = {
 'bench/results/2026-12-05-gfx906-ud-stock-t1/rd-after-r1/t1-longpp-agentops-profile-v1/receipts.tar.gz':
  {'bytes':42337035,'sha256':'d7928388e5e3575936cf72d87464d599b80b33771dfd9a16c731ddd76165b8fe','mode':'100644'},
}
ROOT_STATUS = 'STOCK_T1_HC_SHORT_PW2_RUNTIME_ROOT_VERIFIED'
DECISIONS = {
 'unchanged_weights_and_numeric_format':True,
 'v4_to_v5_default_OFF_bridge_exact':True,
 'existing_N4_kernel_object_byte_identical':True,
 'serial_shadow_FP32_exact':True,
 'same_policy_HC_exact':True,
 'committed_state_and_MTP_commit_rollback_qualified':True,
 'STOP_drain_reset_remount_and_256K_qualified':True,
 'heldout_frozen_tests_passed_control_and_candidate':True,
 'heldout_complete_model_history_and_token_IDs_exact':True,
 'heldout_original_semantic_probe_pass_sets_equal':True,
 'actual_binary_identity_pinned':True,
 'task_quality_limitations_disclosed':True,
 'original_strict_counter_failure_preserved':True,
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_proof(q, expected_env):
    """The root supplies actual completed evidence; pending/old proofs are rejected."""
    require(q.get('status') == ROOT_STATUS, 'HC root qualification is incomplete')
    require(q.get('serving_elf') == ELF and q.get('base_elf') == R1_ELF and q.get('build_base_elf') == BUILD_BASE_ELF,
            'candidate/selected rollback/canonical donor identities must be distinct and exact')
    require(q.get('candidate_sources') == RUNTIME_SOURCES, 'HC root proof must select all three source paths')
    require(q.get('inherited_R1_root_proof_sha256') == R1_ROOT_PROOF_SHA, 'wrong inherited R1 runtime qualification')
    require(q.get('inherited_R1_qualification_sha256') == R1_QUALIFICATION_SHA, 'wrong selected R1 release')
    require(q.get('qualified_runtime_flags') == expected_env, 'HC flags differ from selected R1 plus the three opt-ins')
    require(q.get('qualified_native_args') == QUALIFIED_NATIVE_ARGS, 'native policy differs from tested HC args')
    require(q.get('default_OFF') is True, 'runtime feature must remain default OFF')
    require(q.get('libraries') == FOUR_LIBRARIES and q.get('N4_kernel_object_sha256') == N4_SHA,
            'HC library/kernel provenance mismatch')
    require(q.get('root_gate_decisions') == DECISIONS, 'HC root qualification decisions incomplete')
    analysis = q.get('analysis', {})
    require({'shadow','abba','state','heldout'} <= set(analysis), 'missing HC analyses')
    for key, (_gate, digest, status) in KNOWN_ANALYSIS.items():
        require(analysis[key].get('status') == status and q.get('analysis_sha256', {}).get(key) == digest,
                'known HC analysis or its frozen hash differs: ' + key)
    require(analysis['heldout'].get('status') == HELDOUT_STATUS, 'HC C0/N1 HTTP replay is not complete')
    require(q.get('analysis_sha256',{}).get('heldout') == HELDOUT_ANALYSIS_SHA,
            'heldout replay must match the explicitly completed root analysis')
    gates=q.get('gates',{})
    require(set(gates)=={v[0]for v in KNOWN_ANALYSIS.values()}|{HELDOUT_GATE}, 'wrong HC gate inventory')
    decision=q.get('production_decision',{})
    require(decision.get('scope')=='same-policy stock T1 HC short runtime update', 'wrong qualification scope')
    for key in ('frozen_tests_or_budgets_changed','full_task_correctness_claim','all_AgentOps_tasks_passed_claim',
                'new_profile_selected','KNOWN_PP4_selected','HTTP_budget_policy_changed'):
        require(decision.get(key) is False, 'unqualified policy/claim: '+key)
    require(bool(decision.get('known_stock_model_limitations')), 'inherited task-quality limits must stay explicit')
    require(decision.get('diagnostic_feedback_policy')=='frozen-save-subtest-address-and-socketserver-loopback-port-v1',
            'feedback policy changed')
    require(q.get('original_UD_HC194_BF16_INT8_KV_preserved') is True and q.get('T2_snapshots_imported') is False,
            'model/cache format scope changed')
    require(q.get('logical_layers')==48 and q.get('owners')==4 and q.get('loop_adapter') is False and
            q.get('native_MTP_width')==2 and q.get('context_configured')==393216 and
            q.get('context_semantically_tested')==262144 and q.get('reserves_mib')==[1600,2300],
            'runtime geometry/reserves changed')
    require(q.get('production_promoted') is False, 'root proof cannot pre-claim a deployment')
    return q

QUALIFIED_NATIVE_ARGS = ['--serve', '--no-prefill-borrow', '--pack', '/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203/pack', '--native', '/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203/native-view/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf', '--ple-io', 'mmap', '--mmap-experts', '--expert-profile', '/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203/expert-profile.bin', '--expert-cache', '3300', '--kv', 'int8', '--kv-resident', '32768', '--max-context', '393216', '--rope-scaling', 'yarn', '--rope-scale', '1.5', '--yarn-orig-ctx', '262144', '--prefill', '4096', '--layer-split', '10,23,36', '--trim-stage-weights', '--vram-reserve-mib', '1600', '--vram-reserve-later-mib', '2300', '--pipeline-windows', '2', '--adapt-every', '0', '--pcie-frac', '0', '--aux-cpus', '16-31', '--mtp', '/b3/mtp', '--mtp-draft-vocab', '/b3/mtp/draft_vocab_cyrillic.bin', '--spec', '6', '--mtp-max-t', '2', '--mtp-window', '16384', '--conversation-cache-mib', '2048', '--conversation-cache-slots', '6', '--conversation-cache-min-tokens', '4096', '--suffix-draft', '0']
