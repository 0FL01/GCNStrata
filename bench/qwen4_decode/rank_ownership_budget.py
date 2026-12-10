#!/usr/bin/env python3
"""Source-derived bytes and measured Amdahl ceilings, never a timing predictor."""
import argparse
import json


def budget(width: int, cells: int) -> dict:
    if not 1 <= width <= 8 or cells < 1:
        raise ValueError("requires width 1..8 and positive resident cells")
    gdn = 30
    # Native Q8_0 row = K / 32 * 34; state = [128][32][128] + [8192][3].
    projected_weights = ((8192 + 4096) * (2048 // 32) + 2048 * (4096 // 32)) * 34
    state = (128 * 32 * 128 + 8192 * 3) * 4
    # First closed chain broadcasts original mixed FP32 input. Each rank
    # quantizes it locally, preserves whole-head Q8 blocks, allgathers only
    # those 36-byte blocks, and returns three foreign output-row quarters.
    publish = 3 * width * 2048 * 4
    block_gather = 3 * width * (4096 // 32) * 36
    result = 3 * width * (2048 // 4) * 4
    return {
        "schema": "qwen4-rank-ownership-budget-v1", "width": width, "resident_cells": cells,
        "scope": "source-derived payload, excludes protocol/cache traffic and does not predict latency",
        "gdn_chain": {
            "layers": gdn, "local_key_heads": 4, "local_value_heads": 8,
            "state_bytes_all_ranks": gdn * state,
            "canonical_state_bytes_retained": gdn * state,
            "rank_state_bytes": gdn * state // 4,
            "foreign_projection_bytes_all_ranks": gdn * projected_weights * 3 // 4,
            "full_projection_bytes": gdn * projected_weights,
            "packed_projection_bytes_added_all_ranks": gdn * projected_weights,
            "per_layer_wire_bytes": {"mixed_input": publish, "q8_blocks": block_gather, "output": result},
            "window_wire_bytes": gdn * (publish + block_gather + result),
            "request_boundary_state_bytes_both_directions": 2 * gdn * state,
            "window_state_or_history_wire_bytes": 0,
        },
        "qsa_kv": {
            "bytes_per_cell_per_layer": 2 * 256 * 2 + 2 * (256 // 64) * 2 * 2,
            "owner_islands_bytes": cells * 10 * 1056,
            "one_kv_head_on_each_of_four_ranks_bytes": cells * 10 * 2112,
            "additional_bytes_for_four_rank_query_partition": cells * 10 * 1056,
            "excludes": "pooled indexer, rope tables, page rounding, scratch, tree pages, drafter",
        },
        "exact_k_shard_barrier": {
            "moe_down_min_reduce_scatter_bytes_per_window": 40 * 3 * width * 8 * 2048 * 4,
            "reason": "each expert slot must finish original reduction before weight multiplication and top8 sum",
            "q8_metadata": "ds.sum is original FP32 values in native XOR order, not sum of integer codes",
            "lane_layouts": {"q8": "(column // 8) % 4", "q4k_q5k_q6k": "(column // 4) % 4",
                             "iq4xs": "(column // 32) % 4"},
        },
        "measured_diagnostic_amdahl_bound_ms": {
            "source": "20261210-q8-warm-rounds.json, 44 diagnostic T4 windows; not the clean 27ms screen",
            "routed_moe": 7.514744, "ideal_four_rank_moe_saving": 5.636058,
            "hc": 4.689955, "ideal_four_rank_hc_saving": 3.517466,
            "target_q8": 5.863392,
            "interpretation": "neither MoE-only nor HC-only can reach 10-15ms from the measured verifier",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--cells", type=int, default=393216)
    args = parser.parse_args()
    print(json.dumps(budget(args.width, args.cells), indent=2, sort_keys=True))
