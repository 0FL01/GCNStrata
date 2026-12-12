"""Compile the checkout's actual HIP bodies, not diagnostic duplicates."""
from pathlib import Path
import sys
root = Path(sys.argv[1])
fast = (root / 'dflash2_qwen_fast.cuh').read_text()
core = (root / 'dflash2_qwen.cu').read_text()
def body(src, marker):
    start = src.index(marker)
    return src[start:src.index('\n}', start)+2]+'\n'
part = body(fast, 'template<bool Provisional>\n__global__ void __launch_bounds__(256) attend3_part_kernel')
first = next(x.strip() for x in core[core.index('void block_packed('):].splitlines() if 'const int64_t first =' in x)
slot = part[part.index('size_t slot ='):part.index('kv = reinterpret_cast')]
mask = next(x.strip() for x in part.splitlines() if 'const bool ok =' in x)
print('int64_t start_pos(int64_t lo, int64_t p, bool full_ring) { constexpr int n=8; constexpr bool empty=false;',first,'return first; }')
print('template<bool Provisional> int slot_of(int64_t lo0,int kk,int n_ring,int tail){',slot,'return slot;}')
print('bool visible(int key, int n_keys, int n_ring, int qi, bool full_ring){constexpr bool causal=true;',mask,'return ok;}')
print('#ifdef GPU')
print(body(core,'__device__ __forceinline__ float sum_wave('),part,body(core,'__global__ void attention_merge('))
print('#endif')
