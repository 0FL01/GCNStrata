#!/usr/bin/env python3
"""Recompute planning budgets from retained evidence; never infer a device gain."""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RECEIPTS = REPO / 'bench/qwen4_decode/receipts'


def load(name):
    return json.loads((RECEIPTS / name).read_text())


def main():
    names = ['20261210-micro-min2-native-r6.json',
             'q8-policy-allwidth-component.json',
             '20261209-r2-q8-profile-and-qualification.json',
             '20261210-tree-qsa-batch-r6.json',
             '20261210-r8-micro-compute-observer.json']
    native, head, profile, tree, observer = [load(n) for n in names]
    widths = native['observed_noninitial_widths']
    counts, means = widths['counts'], widths['weighted_verify_commit_ms']
    work = native['full_adaptive28']['metrics']
    assert len(counts) == len(means) == 8 and sum(counts) == widths['total_windows'] == 4195
    verifier_ms = sum(n * ms for n, ms in zip(counts, means))
    residual_ms = work['tg_ms'] - verifier_ms
    decode_budget_ms = work['generated'] * 1000 / 200
    head_ms = {r['T']: r['candidate_us_median'] / 1000
               for r in head['selections'] if (r['K'], r['M']) == (2048, 248320)}
    assert set(head_ms) == set(range(1, 9))
    conditional_head_ms = sum(n * head_ms[t] for t, n in enumerate(counts, 1))
    tree_cases = {}
    for t in (4, 8):
        value = tree['native_clean_fixed_budget']['results'][str(t)]
        warm = value['arms']['on']['per_request'][1]
        # The initial canonical T1 emits one token before the reported windows.
        yield_per_window = (warm['generated'] - 1) / warm['noninitial_windows']
        tree_cases[str(t)] = {
            'historical_warm_generated_after_initial': warm['generated'] - 1,
            'historical_warm_noninitial_windows': warm['noninitial_windows'],
            'historical_warm_emitted_per_noninitial_window': yield_per_window,
            'historical_tree_window_ms': warm['noninitial_mean_ms'],
            'historical_added_tree_cost_ms': value['absolute_by_request'][1]['remaining_tree_minus_linear_ms_per_window'],
            'maximum_verifier_ms_for_200_at_this_yield_and_zero_other_cost': yield_per_window * 5,
            'selected_e12_mean_at_width_ms': means[t - 1],
            'same_yield_selected_cost_projection_is_not_a_measurement': True,
        }
    thresholds = {}
    for t in (2, 3):
        # Replicated body C remains serial. With ideal balanced routed work E/2,
        # C+E/2+H = baseline-E/2+H. H is all added uncovered work.
        thresholds[str(t)] = {
            'baseline_ms': means[t - 1],
            'routed_ms_required_for_15ms': {str(h): 2 * (means[t - 1] + h - 15) for h in (0, 1, 2)},
            'equation': 'C + E/2 + H = baseline - E/2 + H; ideal balance, unchanged body and dispatch',
            'routed_ms_currently_measured_on_this_profile': None,
        }
    result = {
        'schema': 'qwen4.verifier-next-planning-budget.v1',
        'status': 'CPU_BUDGET_ONLY_NO_CANDIDATE_EXECUTED',
        'source_receipt_sha256': {n: hashlib.sha256((RECEIPTS / n).read_bytes()).hexdigest() for n in names},
        'selected_identity': native['identity'],
        'fixed_recorded_schedule': {
            'generated': work['generated'], 'decode_ms': work['tg_ms'], 'noninitial_windows': sum(counts),
            'width_counts': counts, 'mean_verify_commit_ms': means,
            'weighted_verify_commit_ms': verifier_ms, 'unattributed_decode_residual_ms': residual_ms,
            'total_decode_budget_at_200_ms': decode_budget_ms,
            'decode_ms_to_save': work['tg_ms'] - decode_budget_ms,
            'mean_verify_commit_budget_ms_if_residual_unchanged': (decode_budget_ms - residual_ms) / sum(counts),
            'T2_T3_window_fraction': sum(counts[1:3]) / sum(counts),
            'T2_T3_verify_ms': sum(n * ms for n, ms in zip(counts[1:3], means[1:3])),
            'adaptive_or_changed_target_prediction': False,
        },
        'replicated_body_ep2_necessary_conditions': thresholds,
        'head_scoped_budget': {
            'matrix': [248320, 2048], 'format': 'Q8_0',
            'full_weight_bytes': 248320 * (2048 // 32) * 34,
            'foreign_quarter_bytes_each': (248320 // 4) * (2048 // 32) * 34,
            'q81_broadcast_bytes_per_window_token': 3 * (2048 // 32) * 36,
            'three_peer_top1_value_id_nf_return_bytes_per_window_token': 3 * 12,
            'retained_component_ms_by_width': head_ms,
            'retained_instrumented_source64_T4_kernel_ms': profile['target_head_T4']['mean_us'] / 1000,
            'ideal_four_way_component_saving_T2_T3_ms': [head_ms[t] * .75 for t in (2, 3)],
            'conditional_component_sum_at_recorded_widths_ms': conditional_head_ms,
            'conditional_ideal_four_way_save_at_recorded_widths_ms': conditional_head_ms * .75,
            'new_e12_in_situ_head_timing': None,
            'projected_counts_from_other_run_and_component_workload': True,
            'whole_gpu3_tail_is_head': False,
        },
        'tree_fixed_yield_necessary_conditions': tree_cases,
        'observer_scope': {
            'four_gpu_compute_overlap_proven': observer['four_gpu_overlap_proven'],
            'gpu3_tail_ms_bounds': observer['phase_budgets']['3']['totals']['tail_ms_bounds'],
            'tail_operator_attribution': None,
        },
        'limits': [
            'This recomputes source evidence and conditional arithmetic budgets, not any new latency.',
            'Do not add historical source64 operator costs to native e12 width costs as a measured model.',
            'Component head timing is a separate actual-weight/tiled-activation experiment.',
            'Tree yields belong to an older fixed-budget closed-loop trajectory, not future MICRO or adaptive acceptance.',
            'All new numerical candidates need coherent prefill/T1/spec/state and actual AgentOps quality/TTCR.',
        ],
    }
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
