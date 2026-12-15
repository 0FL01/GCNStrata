"""Emit a standalone HIP translation unit from b98f4e16, without editing runtime sources."""
from hashlib import sha256
from pathlib import Path

here = Path(__file__).resolve().parent
cuda = here.parents[2] / 'src/kernels/cuda'


def source(name, digest):
    data = (cuda / (name + '.cu')).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'{name} changed: review kernel slices before regenerating')
    lines = data.decode().splitlines(True)
    return lambda start, end: ''.join(lines[start-1:end])


mm = source('native_mmvq', '9d42d8b4ff4e4eac8b028ecceb9fb7a44861626454b55aca3862922459dc2e53')
v = source('verify_kernels', '77ac09d010db1440b6462cce573218712fc8483c1d035dbbafc6567e60a0c0b2')
print('''#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace strata::kernels;
template<class, int> struct SmallTraits;
''')
print(mm(59,60), mm(69,72), mm(109,112), mm(360,365), mm(1132,1155))
front = mm(3804,3851)
print(front)
print(front.replace('gdn_front_wave(', 'ordered_front(int base, ')
      .replace(', row = blockIdx.x * 4 + (threadIdx.x >> 6);', ''';
    const int j = (base + blockIdx.x) * 4 + (threadIdx.x >> 6);
    const int r0 = (j >> 8) * 128 + (j & 127);
    const int y0 = r0 + ((j & 128) ? 4096 : 0);
    const int zr = r0 + ((j & 128) ? 2048 : 0);''')
      .replace('(2 * row)', 'y0').replace('(2 * row + 1)', '(y0 + 2048)')
      .replace('2 * row + r', 'y0 + 2048 * r').replace('+ row', '+ zr'))
print(v(27,27), v(29,30), v(38,69), v(95,150).replace(' = kVerifyMaxT', ''))
conv, burst = v(170,181), v(424,470)
print(conv, v(417,419), burst, v(299,313), v(670,701))
# Expand every compact eight-head stripe back into its original 16-head stripe.
print('''__device__ __forceinline__ int expand8(int i, int offset) {
    return 16 * (i / 8) + offset + i % 8;
}''')
print(conv.replace('gdn_micro2_conv_ab_kernel(', 'half_conv(int offset, ')
      .replace('b = blockIdx.x;', 'b = expand8(blockIdx.x, offset);'))
print(burst.replace('gdn_burst_kernel(', 'half_burst(int offset, ')
      .replace('head = blockIdx.x,', 'head = expand8(blockIdx.x, offset),'))
print((here / 'probe.cpp').read_text())
