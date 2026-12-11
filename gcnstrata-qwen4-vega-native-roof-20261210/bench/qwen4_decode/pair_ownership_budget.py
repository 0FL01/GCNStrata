#!/usr/bin/env python3
"""Source-bound TP2 x PP2 discriminator, with no inferred link rate or speedup.

This is an allocation/layout/scheduling model, not an inference runtime.
It consumes immutable public measurements and keeps its counterfactual timing
budgets separate from measured values. See docs/QWEN4_PAIR_OWNERSHIP_BUDGET.md.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

MIB = 1 << 20
SOURCE_FULL40 = '0ea16f317ceeb8cfe8d5090e4129812cb6d15fd8'
SOURCE_FLOOR = 'dd0cf04d478592c8073dea91a6c87e73c2a463b9'
RECEIPTS = {
    'micro': ('20261210-micro-min2-native-r6.json',
              '0e20ae96df73f435aba5200ed2f77fe3338a330fe141589efd614106bf9a9411'),
    'full40': ('20261210-full40-persistent-ownership-screen.json',
               'aa609f9ba0cc640a5c4eb8236a8ece013b725f49695f1fcb90d8d0906955e843'),
    'fused': ('20261210-full40-fused-collective-screen.json',
              '9baddacdad8a34d5f7064c833394b3f84c5a93c5fd1c7b0803df9e995a3e374d'),
}


def load_evidence(directory):
    result = {}
    for key, (name, expected) in RECEIPTS.items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'pinned measurement changed: {name}')
        result[key] = json.loads(raw)
    return result


def phase_census(tp, width):
    if tp not in (2, 4) or not 1 <= width <= 8:
        raise ValueError('TP2/TP4 and T1..8 only')
    phases = []

    def add(name, full_bytes, first, owner=None):
        consumers = tuple(range(first, first + tp))
        producers = consumers if owner is None else (owner,)
        phases.append((name, full_bytes, consumers, producers, owner is not None))

    add('initial_residual', width * 8192 * 4, 0, 0)
    for layer in range(40):
        first = 0 if tp == 4 else (layer // 20) * 2
        if tp == 2 and layer == 20:
            add('pair_handoff_R_BO_inject', width * (8192 + 2048 + 4) * 4, 2, 1)
        if layer == 1:
            add('post_PLE_residual', width * 8192 * 4, first, 0)
        add('HC_lo', width * 256 * 4, first)
        add('HC_mixed', width * 2048 * 4, first)
        if layer % 4 == 3:
            add('QSA_owner_BO', width * 2048 * 4, first, layer // 10)
        else:
            add('GDN_Q81', width * 128 * 36, first)
            add('GDN_BO', width * 2048 * 4, first)
        add('HC_lo', width * 256 * 4, first)
        add('HC_mixed', width * 2048 * 4, first)
        add('routed_Q81', width * 8 * 16 * 36, first)
        add('shared_Q81', width * 16 * 36, first)
        add('MoE_BO', width * 2048 * 4, first)

    payload, counts = {}, {}
    nodes = [0] * 4
    all_writes = cached_reads = 0
    for name, size, consumers, producers, broadcast in phases:
        shard = size if broadcast else size // tp
        peer = sum(shard * sum(p != c for c in consumers) for p in producers)
        payload[name] = payload.get(name, 0) + peer
        counts[name] = counts.get(name, 0) + 1
        all_writes += len(producers) * len(consumers) * shard
        cached_reads += len(consumers) * size
        for rank in producers:
            nodes[rank] += 2
        for rank in consumers:
            nodes[rank] += 2
    return {
        'tp': tp, 'width': width, 'ordered_phases': len(phases),
        'gathers': sum(not p[4] for p in phases),
        'broadcasts': sum(p[4] for p in phases),
        'phase_counts': counts, 'peer_payload_by_kind_bytes': payload,
        'peer_payload_bytes': sum(payload.values()),
        'all_payload_writes_including_self_bytes': all_writes,
        'cached_receive_bytes': cached_reads, 'transport_nodes_per_gpu': nodes,
        'kernel_contract': '16 CTA x256 producer/cached copy; signal and wait each1 CTA x64',
        'excluded': ['flag transactions', 'cache-line effects', 'compute kernels',
                     'request GDN import/export', 'transport scratch packing'],
    }


def foreign_moe_banks(observed):
    if len(observed) != 4 or any(type(x) is not int or x <= 0 for x in observed):
        raise ValueError('four positive integer foreign-quarter byte counts required')
    total, remainder = divmod(sum(observed), 3)
    owner_quarter = [total - x for x in observed]
    if remainder or any(x <= 0 or x % 16 for x in owner_quarter):
        raise ValueError('observations do not describe four aligned disjoint owner banks')
    reconstructed = [sum(owner_quarter[j] for j in range(4) if j != i) for i in range(4)]
    if reconstructed != observed:
        raise ValueError('foreign-quarter reconstruction failed')
    pair = [2 * owner_quarter[rank ^ 1] for rank in range(4)]
    return {
        'observed_TP4_foreign_quarter_banks_bytes': observed,
        'inferred_original_10_layer_quarter_bytes': owner_quarter,
        'proposed_TP2_foreign_half_banks_bytes': pair,
        'known_bank_saving_bytes': [a - b for a, b in zip(observed, pair)],
        'scope': 'exact byte algebra for this target; owner full banks remain borrowed; no TP2 pack/runtime proof',
    }


def align256(n):
    return (n + 255) & ~255


def gdn_bank_bytes(tp):
    # Exact0ea allocation order/alignment, generalized to paired half heads.
    n = 0
    for _ in range(30 if tp == 4 else 15):
        for size in (
            (8192 // tp) * 2176, (4096 // tp) * 2176,
            (2048 // tp) * 4352, (32 // tp) * 4096,
            (32 // tp) * 4096, (8192 // tp) * 16,
            128 * 4, (32 // tp) * 4, (32 // tp) * 4,
        ):
            n = align256(n) + size
    return n


def banks(tp):
    layers = 40 if tp == 4 else 20
    hc = 2 * layers * (
        ((256 // tp) * 8192 + 4 * (2048 // tp) * 256 + 4 * 8192) * 2 + 8192 * 4
    )
    shared = layers * (2 * (512 // tp) * 2176 + (2048 // tp) * 544 + 2048 * 2)
    router = layers * 256 * 2048 * 2
    gdn = gdn_bank_bytes(tp)
    return {'HC_BF16_bytes': hc, 'shared_Q80_and_gate_bytes': shared,
            'router_BF16_bytes': router, 'GDN_packed_aligned_bytes': gdn,
            'sum_bytes': hc + shared + router + gdn}


def state_model(tp):
    layers = 30 if tp == 4 else 15
    local_hk, local_hv = 16 // tp, 32 // tp
    per_layer = (128 * local_hv * 128 + (8192 // tp) * 3) * 4
    heads = [[rank * local_hk + h % local_hk + (h // local_hk) * 16
              for h in range(local_hv)] for rank in range(tp)]
    if sorted(x for h in heads for x in h) != list(range(32)):
        raise ValueError('value-head partition is not a bijection')
    blocks = [[4 * h + b for h in local for b in range(4)] for local in heads]
    if sorted(x for b in blocks for x in b) != list(range(128)):
        raise ValueError('whole Q8 block partition is not a bijection')
    return {'local_HK': local_hk, 'local_HV': local_hv,
            'value_heads_per_local_rank': heads,
            'whole_Q81_blocks_per_local_rank': blocks,
            'layers_per_rank': layers, 'bytes_per_layer': per_layer,
            'bytes_per_rank': layers * per_layer,
            'canonical_import_plus_export_bytes': 2 * 30 * (128 * 32 * 128 + 8192 * 3) * 4,
            'boundary_peer_fraction': (tp - 1) / tp,
            'no_boundary_time_scaling_claim': True}


def q8_policy(k, n, width):
    # Full matrix identity chooses a variant; partial extents are not a measured policy.
    if (k, n) == (4096, 2048):
        return 2, width <= 2
    if (k, n) == (512, 2048):
        return (2, False) if 2 <= width <= 5 else ((1, True) if width >= 6 else (1, False))
    if width == 1:
        return 1, False
    if (k, n) == (2048, 8192):
        return 2, width != 2
    if (k, n) == (2048, 4096):
        return 2, width >= 4
    if (k, n) == (2048, 512):
        return 1, True
    raise ValueError('unmodeled Q8 shape')


def compute_grids(tp, width):
    q8 = {}
    for name, k, n in [('GDN_QKV', 2048, 8192), ('GDN_Z', 2048, 4096),
                       ('GDN_output', 4096, 2048), ('shared_gate_up_each', 2048, 512),
                       ('shared_down', 512, 2048)]:
        r, lds = q8_policy(k, n, width)
        rows = n // tp
        q8[name] = {'full_K': k, 'output_rows_per_rank': rows, 'rows_per_wave': r,
                    'CTA_grid_x': math.ceil(rows / (4 * r)), 'threads_per_CTA': 256,
                    'dynamic_LDS_bytes': width * (k // 32) * 36 if lds else 0}
    groups_min, groups_max = 8, 8 * width
    gu_qk = (2 * (512 // tp)) // 8
    gu_iq = (2 * (512 // tp)) // 64
    down = (2048 // tp) // 8
    return {
        'scope': 'launched grids and source-bounded active-group ranges; not measured occupancy or time',
        'HC_norm': {'CTAs': width, 'threads_per_CTA': 256},
        'HC_down_plus_inject': {'CTAs': ((256 // tp) + 4) // 2, 'threads_per_CTA': 64,
                                'dynamic_LDS_bytes': 2 * width * 512 * 4},
        'HC_up_all_four_streams': {'CTAs': (2048 // tp) // 16, 'threads_per_CTA': 256,
                                  'static_LDS_bytes': width * (256 + 4 * 16) * 4},
        'Q8': q8,
        'routed_MoE': {
            'GU_rows_per_rank': 512 // tp, 'down_rows_per_rank': 2048 // tp,
            'K_GU': 2048, 'K_down': 512, 'launch_group_capacity': 8 * width,
            'actual_unique_groups_min_max': [groups_min, groups_max],
            'actual_unique_groups_measured': False,
            'Q4K_Q5K_GU_active_CTAs_min_max': [gu_qk * groups_min, gu_qk * groups_max],
            'IQ4_XS_GU_active_CTAs_min_max': [gu_iq * groups_min, gu_iq * groups_max],
            'IQ4_XS_GU_dynamic_LDS_bytes': 4 * 64 * 36,
            'Q5K_Q6K_down_active_CTAs_min_max': [down * groups_min, down * groups_max],
            'inactive_groups': 'grid.y >= actual groups returns; entries remain first-seen-grouped',
        },
        'limitation': 'CTA count does not establish register/LDS residency, CU utilization, or a compute speedup',
    }


def build_budget(evidence, width, target_ms=15.0, pair_floor_ms=None):
    if not 1 <= width <= 8 or not math.isfinite(target_ms) or target_ms <= 0:
        raise ValueError('valid width and finite positive target required')
    if pair_floor_ms is not None and (not math.isfinite(pair_floor_ms) or pair_floor_ms < 0):
        raise ValueError('finite nonnegative observed transport duration required')
    obs = evidence['micro']['observed_noninitial_widths']
    metric = evidence['micro']['full_adaptive28']['metrics']
    base = obs['weighted_verify_commit_ms'][width - 1]
    foreign = evidence['full40']['source_derived_budget']['memory_estimate']['foreign_moe_banks_observed_bytes']
    pair23_ms = sum(c * t for c, t in zip(obs['counts'][1:3], obs['weighted_verify_commit_ms'][1:3]))
    b4, b2 = banks(4), banks(2)
    bank = foreign_moe_banks(foreign)
    budget = target_ms - base / 2
    screen = {
        'measured_verifier_commit_output_ms': base,
        'target_ms': target_ms, 'required_saving_ms': base - target_ms,
        'required_saving_fraction': 1 - target_ms / base,
        'idealized_halving_of_every_measured_cost_ms': base / 2,
        'remaining_under_idealized_halving_ms': budget,
        'classification': 'planning screen, not an arithmetic lower bound or speed prediction',
        'why_optimistic': 'owner QSA/PLE/head, commit and serial work do not halve; clocks and old launch overhead also differ',
        'observed_zero_compute_pair_host_window_ms': pair_floor_ms,
        'zero_compute_duration_is_not_additive': True,
        'decision_rule': 'Only invest in an unchanged-phase TP2 runtime if the clean synthetic result fits the planning allowance; otherwise require a measured reduction in phase/barrier cost before rewriting the model',
    }
    if pair_floor_ms is not None:
        screen['fits_planning_allowance'] = pair_floor_ms < budget
    return {
        'schema': 'qwen4-pair-ownership-budget-v1',
        'status': 'CPU_MODEL_ONLY_NO_TP2_INFERENCE',
        'source_full40': SOURCE_FULL40, 'source_floor_probe': SOURCE_FLOOR,
        'evidence_receipts': {k: {'name': v[0], 'sha256': v[1]} for k, v in RECEIPTS.items()},
        'width': width, 'transport': {'TP4': phase_census(4, width), 'TP2_PP2': phase_census(2, width)},
        'assumptions': {'full_shape_Q8_policy': True, 'global_wave_LDS_override': False,
                        'all_10240_experts_resident': True, 'routed_topk': 8,
                        'resident_CU_count_used_for_timing_or_launch': False},
        'state': {'TP4': state_model(4), 'TP2_PP2': state_model(2)},
        'foreign_expert_banks': bank,
        'other_packed_banks_per_rank': {'TP4': b4, 'TP2_PP2': b2,
                                      'known_saving_bytes': b4['sum_bytes'] - b2['sum_bytes']},
        'capacity': {
            'canonical_prefill_banks_and_state_retained': True,
            'canonical_QSA_cells': 393216, 'canonical_QSA_global_bytes': 393216 * 10 * 1056,
            'QSA_replication_bytes_added': 0, 'required_reserve_bytes': 768 * MIB,
            'unqualified': ['new half-row bank copy/proof', 'graph and scratch footprint',
                            '350K execution and reserve', 'concurrent head and DFlash lifetime'],
            'no_predicted_free_VRAM_claim': True,
        },
        'compute_grids': {'TP4': compute_grids(4, width), 'TP2_PP2': compute_grids(2, width)},
        'timing_screen': screen,
        'adaptive_accounting': {
            'scope': 'counterfactual substitution of rounded logged segments with fixed recorded schedule/work, not a TG forecast',
            'native_pooled_tps': metric['pooled_tg_tps'], 'native_generated': metric['generated'],
            'native_tg_ms': metric['tg_ms'], 'all_noninitial_windows': obs['total_windows'],
            'T2_T3_windows': sum(obs['counts'][1:3]), 'T2_T3_logged_ms': pair23_ms,
            'if_only_T2_T3_were_free_pooled_tps': metric['generated'] * 1000 / (metric['tg_ms'] - pair23_ms),
            'goal_requires_ms_saving': metric['tg_ms'] - metric['generated'] * 1000 / 200,
            'implication': 'At fixed recorded schedule/work, other widths or draft costs must also improve; an adaptive schedule/acceptance redistribution requires a new measurement',
        },
        'not_claimed': ['runtime implementation', 'model numerical parity', 'capacity',
                        'real compute overlap', 'AgentOps throughput', 'production readiness'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=3)
    parser.add_argument('--target-ms', type=float, default=15.0)
    parser.add_argument('--pair-floor-ms', type=float)
    parser.add_argument('--receipts', type=Path, default=Path(__file__).with_name('receipts'))
    args = parser.parse_args()
    print(json.dumps(build_budget(load_evidence(args.receipts), args.width, args.target_ms,
                                  args.pair_floor_ms), indent=2, sort_keys=True))
