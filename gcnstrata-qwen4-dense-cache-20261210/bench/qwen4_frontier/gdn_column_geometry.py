#!/usr/bin/env python3
"""CPU ownership/LDS arithmetic for the current Qwen4 quad2c source mapping.

This proves coverage of independent state columns, not device numeric parity,
register occupancy, actual launches or performance. Geometry is q4_lite only.
"""
import json


def prove(threads, tokens):
    state_rows, heads, key_heads, qrs = 128, 32, 16, 36
    cols = threads//2
    assert threads in (128, 256) and tokens in (4, 8, 16)
    assert state_rows % cols == 0 and (tokens*2*state_rows//4) % threads == 0
    blocks = heads*(state_rows//cols)
    owners, outputs = {}, set()
    for block in range(blocks):
        head, cb = divmod(block, state_rows//cols)
        assert 0 <= head % key_heads < key_heads
        for tid in range(threads):
            lane, wave = tid & 31, tid >> 5
            group = lane >> 3
            cl0 = wave*16+(lane & 7)
            for local in (cl0, cl0+8):
                col = cb*cols+local
                key = (head, col, group)
                assert 0 <= col < state_rows and key not in owners
                owners[key] = (block, tid)
                if group == 0:
                    assert (head,col) not in outputs
                    outputs.add((head,col))
            # All four ordered row groups for each column remain in one
            # logical 32-lane shuffle segment, including on wave64 hardware.
            src = lane & 7
            for g in range(4):
                partner = (tid//32)*32 + src + 8*g
                assert partner//32 == tid//32 and ((partner & 31) >> 3) == g
    assert set(owners) == {(h,c,g) for h in range(heads) for c in range(state_rows) for g in range(4)}
    assert outputs == {(h,c) for h in range(heads) for c in range(state_rows)}
    # Each element of the double-buffered Q/K float4 staging is covered once.
    staged = set()
    for tid in range(threads):
        for u in range(tokens*2*state_rows//4//threads):
            i = tid+u*threads
            tt, rem = divmod(i, 2*state_rows//4)
            part, r4 = divmod(rem, state_rows//4)
            key = (tt,part,r4)
            assert key not in staged
            staged.add(key)
    assert staged == {(t,p,r) for t in range(tokens) for p in range(2) for r in range(state_rows//4)}
    lds = 4*(2*tokens*2*(4*qrs) + 2*2*tokens + 2*tokens*cols)
    return {'threads': threads, 'tokens_per_tile': tokens, 'ctas': blocks,
            'physical_wave64_per_cta': threads//64,
            'total_physical_wave64': blocks*threads//64,
            'declared_shared_bytes': lds, 'conditional_64k_lds_ctas_per_cu': 65536//lds,
            'state_row_groups_owned_exactly_once': len(owners),
            'output_columns_owned_exactly_once': len(outputs),
            'shared_qk_float4_slots_covered': len(staged),
            'gpu_or_numeric_claim': False}


if __name__ == '__main__':
    print(json.dumps({'scope':'CPU mapping only; conditional 64KiB LDS limit, no VGPR/ISA/launch proof',
                      'variants':[prove(t,h) for t,h in ((256,16),(128,4),(128,8),(128,16))]}, indent=2))
