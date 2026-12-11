#!/usr/bin/env python3
"""Full40 HC/MoE ownership payload and retained-memory discriminator.

Source-derived bytes are separate from observed free VRAM and measured latency.
This model deliberately does not convert an unmeasured link rate into speedup.
"""
import argparse
import json

MIB = 1 << 20


def budget(width=4, max_width=8, cells=393216, graph_allowance_mib=256):
    if not 1 <= width <= max_width <= 8 or cells < 350000 or graph_allowance_mib < 0:
        raise ValueError('T1..T8, max_width >= width and full 350K residency required')
    # Each allgather copies the full original row image to three other ranks.
    wire = {
        'hc_low_rank_80': 80 * 3 * width * 256 * 4,
        'hc_mixed_80': 80 * 3 * width * 2048 * 4,
        'mixer_bo_30gdn_10qsa': 40 * 3 * width * 2048 * 4,
        'moe_bo_40': 40 * 3 * width * 2048 * 4,
        'gdn_whole_q81_30': 30 * 3 * width * (4096 // 32) * 36,
        'routed_whole_q81_40': 40 * 3 * width * 8 * (512 // 32) * 36,
        'shared_whole_q81_40': 40 * 3 * width * (512 // 32) * 36,
        'initial_residual': 3 * width * 8192 * 4,
        'post_ple_residual': 3 * width * 8192 * 4,
    }
    hc = 80 * ((64 * 8192 + 4 * 512 * 256 + 4 * 8192) * 2 + 8192 * 4)
    shared = 40 * (2 * 128 * (2048 // 32) * 34 + 512 * (512 // 32) * 34 + 2048 * 2)
    router = 40 * 256 * 2048 * 2
    # Per-phase uncached inboxes cannot be reused until every reader is done.
    # Retain cached outputs separately; never use uncached remote memory as a
    # repeated dot-product source (the R5 cached-copy screen was still slower).
    phase = {
        'hc_lo_cached_and_inbox': 2 * 80 * max_width * 256 * 4,
        'hc_mixed_cached_and_inbox': 2 * 80 * max_width * 2048 * 4,
        'mixer_and_moe_bo_cached_and_inbox': 2 * 80 * max_width * 2048 * 4,
        'hc_inject_cached': 80 * max_width * 4 * 4,
        'transient_residual_and_xn': 2 * max_width * 8192 * 4,
        'gdn_hq_per_layer_inboxes': 30 * max_width * (4096 // 32) * 36,
        'routed_hq_cached_and_inbox_upper': 2 * 40 * max_width * 8 * (512 // 32) * 36,
        'shared_hq_cached_and_inbox_upper': 2 * 40 * max_width * (512 // 32) * 36,
        'reusable_moe_gu_and_parts': max_width * 8 * (3 * 128 + 512) * 4,
    }
    # R5 actual banks retain owner originals: packing all40 again would add
    # roughly another1.2GB/card and must not silently enter this estimate.
    foreign_moe = [3854565376, 3821010944, 3821010944, 3615490048]
    observed_free = [4769, 4318, 4699, 2239]
    added = hc + shared + router + sum(phase.values())
    # Measured GDN rank allocation cost was288MiB at width2, not just weight
    # bytes. Add known width-dependent QKV/gate buffers beyond that width.
    gdn_width_extra = max(0, max_width - 2) * (2 * 30 * 2048 + 2 * 30 * 8) * 4
    estimate = [x - 288 - (added + gdn_width_extra) / MIB - graph_allowance_mib for x in observed_free]
    return {
        'schema': 'qwen4-full-ownership-budget-v1',
        'width': width, 'max_width_allocated': max_width, 'resident_cells': cells,
        'scope': 'one full40 persistent chain; exact full-K rows; canonical owner QSA/PLE; no timing prediction',
        'window_payload_bytes': wire, 'window_payload_total_bytes': sum(wire.values()),
        'request_boundary_gdn_import_export_bytes': 131727360,
        'wire_excludes': ['epoch flags', 'cache-line transactions', 'graph launch', 'request boundary state'],
        'per_rank_new_banks_bytes': {'hc_bf16_80': hc, 'shared_q80_40_with_gate': shared,
                                    'router_bf16_40': router, 'gdn_packed': 270366496},
        'per_rank_phase_storage_bytes': phase,
        'memory_estimate': {
            'foreign_moe_banks_observed_bytes': foreign_moe,
            'r5_after_t4_capture_free_mib': observed_free,
            'r6_gdn_width2_observed_allocation_mib': 288,
            'additional_width_dependent_gdn_bytes': gdn_width_extra,
            'graph_and_unmodeled_allowance_mib': graph_allowance_mib,
            'estimated_remaining_mib': estimate, 'required_reserve_mib': 768,
            'hardware_capacity_pass': False,
            'not_counted_as_free': 'canonical prefill expert banks, GDN state, owner QSA KV, head and DFlash remain resident',
        },
        'qsa_owner_int8_pool_bytes_retained': cells * 10 * 1056,
        'qsa_replication_added_bytes': 0,
        'evidence': {
            'r5_moe_tp_on_log_sha256': 'a68ca0633614deb8e24a766b7f8a36ef0038d831c39d65d2477cc8c0e4cf7dbc',
            'r5_moe_tp_warm_t4_ms': [26.989, 31.137],
            'r6_gdn_rank_warm_t4_ms': [26.978, 27.662],
            'r6_gdn_boundary_ms_inside_tg': {'import': 10.904, 'export': 16.925},
            'r6_micro040_warm_t8_ms': {'off': 47.037, 'g2': 34.627, 'g4': 34.003},
            'r6_micro040_warm_tg_ms': {'off': 2410.5, 'g2': 1826.7, 'g4': 1797.5},
            'r6_micro040_warm_work': {'generated': 128, 'accepted': 84, 'offered': 329, 'noninitial_windows': 47},
            'r6_micro040_raw_sha256': 'f9577f061d25b75ebf401169790d0a8bd37bb513290a4388944f8976724924df',
            'diagnostic_t4_scope': '44 instrumented windows; these clocks are not the clean27ms clock',
            'diagnostic_moe_ms': 7.51474404545, 'diagnostic_hc_ms': 4.68995504545,
            'ideal_4way_saving_upper_bound_ms': .75 * (7.51474404545 + 4.68995504545),
        },
        'falsification': {
            'same_elf_controls': ['selected linear', 'best qualified PP4 micro'],
            'required': ['native row bits and block bytes', 'actual T1 and accepted-prefix state',
                         'STOP/reset/park', '350K and10240resident experts with768MiB reserve',
                         'full actual28', 'same-head live AgentOps'],
            'stop_if': 'No material whole-window saving: do not repeat owner-return helpers or retune an unchanged dataflow',
            'topology_claim': 'four-rank peer access observed; link type and bandwidth are not assumed',
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=4)
    parser.add_argument('--max-width', type=int, default=8)
    parser.add_argument('--cells', type=int, default=393216)
    parser.add_argument('--graph-allowance-mib', type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(budget(args.width, args.max_width, args.cells, args.graph_allowance_mib), indent=2))
