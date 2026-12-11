#!/usr/bin/env python3
"""Check the Python model against independently compiled pinned C++ sources."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import pair_ownership_budget as B


def need(condition, why):
    if not condition:
        raise AssertionError(why)


def validate():
    root = Path(__file__).resolve().parents[2]
    source_hashes = {}

    def source(commit, path):
        raw = subprocess.check_output(['git', '-C', str(root), 'show', f'{commit}:{path}'])
        source_hashes[f'{commit}:{path}'] = hashlib.sha256(raw).hexdigest()
        return raw

    with tempfile.TemporaryDirectory(prefix='qwen4-pair-model-') as name:
        tmp = Path(name)
        for path in ('collective_window_plan.hpp', 'test_collective_window_plan.cpp'):
            (tmp / path).write_bytes(source(B.SOURCE_FLOOR, 'bench/qwen4_decode/' + path))
        subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-pedantic',
                        str(tmp / 'test_collective_window_plan.cpp'), '-o', str(tmp / 'plan')], check=True)
        rows = [json.loads(x) for x in subprocess.check_output([str(tmp / 'plan')], text=True).splitlines()]
        need(rows[-1]['status'] == 'CPU_PLAN_PASS' and rows[-1]['plans'] == 16, 'independent C++ plan failed')
        for row in rows[:-1]:
            model = B.phase_census(row['ranks_per_pair'], row['T'])
            for cpp, py in [('phases', 'ordered_phases'), ('remote_write_bytes', 'peer_payload_bytes'),
                            ('cached_receive_bytes', 'cached_receive_bytes'), ('nodes', 'transport_nodes_per_gpu')]:
                need(row[cpp] == model[py], f'CPU census disagreement: {row["T"]}/{row["ranks_per_pair"]}/{cpp}')

        (tmp / 'qwen4_q8_policy.hpp').write_bytes(source(B.SOURCE_FULL40, 'include/strata/kernels/qwen4_q8_policy.hpp'))
        (tmp / 'policy.cpp').write_text('''#include "qwen4_q8_policy.hpp"
#include <cstdio>
int main() {
    int shapes[][2]={{2048,8192},{2048,4096},{4096,2048},{2048,512},{512,2048}};
    for(int t=1;t<=8;++t) for(auto& shape:shapes) {
        auto p=strata::kernels::qwen4_q8_policy(shape[0],shape[1],t);
        std::printf("%d %d %d %d %d\\n",t,shape[0],shape[1],p.rows_per_wave?p.rows_per_wave:1,p.activation_lds);
    }
}
''')
        subprocess.run(['c++', '-std=c++17', '-O2', str(tmp / 'policy.cpp'), '-o', str(tmp / 'policy')], check=True)
        policies = subprocess.check_output([str(tmp / 'policy')], text=True).splitlines()
        for line in policies:
            t, k, n, r, lds = map(int, line.split())
            need(B.q8_policy(k, n, t) == (r, bool(lds)), 'partial-grid model changed full-shape Q8 dispatch')

    evidence = B.load_evidence(root / 'bench/qwen4_decode/receipts')
    captured = evidence['full40']['source_derived_budget']
    bank = B.foreign_moe_banks(captured['memory_estimate']['foreign_moe_banks_observed_bytes'])
    observed_banks = captured['per_rank_new_banks_bytes']
    modeled = B.banks(4)
    for expected, actual in [('hc_bf16_80', 'HC_BF16_bytes'), ('shared_q80_40_with_gate', 'shared_Q80_and_gate_bytes'),
                             ('router_bf16_40', 'router_BF16_bytes'), ('gdn_packed', 'GDN_packed_aligned_bytes')]:
        need(observed_banks[expected] == modeled[actual], 'packed bank bytes differ from pinned proven allocation')
    for tp in (2, 4):
        state = B.state_model(tp)
        need(state['bytes_per_rank'] == 16465920, 'persistent state capacity changed')
        need(state['canonical_import_plus_export_bytes'] == 131727360, 'boundary state omitted')
        for rank, heads in enumerate(state['value_heads_per_local_rank']):
            key_heads = list(range(rank * (16 // tp), (rank + 1) * (16 // tp)))
            need(sorted(h % 16 for h in heads) == sorted(key_heads * 2), 'paired key/value head relation lost')
    for bad in ([1, 2, 3], [0, 3, 3, 3], [3854565377, 3821010944, 3821010944, 3615490048]):
        try:
            B.foreign_moe_banks(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('malformed observed bank set accepted')
    for t in (2, 3):
        report = B.build_budget(evidence, t)
        need(report['transport']['TP2_PP2']['peer_payload_by_kind_bytes']['pair_handoff_R_BO_inject'] == t * 81952,
             'pending BO/injection omitted from pair handoff')
    return {
        'status': 'CPU_MODEL_SOURCE_CENSUS_PASS',
        'independent_CXX_phase_plans': 16,
        'independent_CXX_single_writer_words': rows[-1]['single_writer_words'],
        'independent_CXX_Q8_shape_width_policies': len(policies),
        'TP4_proven_bank_extents_reconstructed': True,
        'TP2_paired_head_and_whole_Q81_bijections': True,
        'malformed_foreign_bank_mutations_refused': 3,
        'exact_source_sha256': source_hashes,
        'model_sha256': hashlib.sha256(Path(B.__file__).read_bytes()).hexdigest(),
        'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'TP2_foreign_half_bytes': bank['proposed_TP2_foreign_half_banks_bytes'],
        'GPU_execution': False,
        'runtime_or_performance_claim': False,
    }


if __name__ == '__main__':
    print(json.dumps(validate(), indent=2, sort_keys=True))
