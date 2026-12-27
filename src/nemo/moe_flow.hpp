#pragma once
// Included inside nemo after moe.hpp. Shared expert up+activate -> down as one
// flow dispatch: Down holds its weights in registers while Up drains.
namespace moe_detail {
constexpr int flow_up = hidden / flow::rows, flow_down = embed / flow::rows;

__global__ void __launch_bounds__(flow::threads)
expert_chain(const q8i::I* __restrict__ up, const q8i::I* __restrict__ down, const q8i::F* __restrict__ x,
             float* h, float* y, unsigned* gates, unsigned origin, unsigned lifted) {
    __shared__ q8i::I codes[2*hidden/32];
    __shared__ float scales[hidden/32];
    __shared__ unsigned slot;
    const int t = threadIdx.x, l = t%32;
    unsigned ticket = 0;
    if (!t) ticket = atomicAdd(gates, 1u);
    {
        q8i::F in[flow::loads<embed/32>];
        flow::load<embed/32>(x, in);
        flow::encode<embed/32>(in, codes, scales);
    }
    if (!t) slot = ticket - origin;
    __syncthreads();
    const int role = int(__builtin_amdgcn_readfirstlane(slot));
    if (role < flow_up) {
        const int row = role*flow::rows + t/32;
        flow::Panel<embed/32> panel;
        panel.fetch(up, hidden, row, l);
        const float z = panel.dot(codes, scales, l);
        if (!l) h[row] = Activated::out(z);
        flow::publish(gates + flow::stride);
        return;
    }
    const int row = (role - flow_up)*flow::rows + t/32;
    flow::Panel<hidden/32> panel;
    panel.fetch(down, embed, row, l);
    flow::wait(gates + flow::stride, lifted);
    q8i::F in[flow::loads<hidden/32>];
    flow::load<hidden/32>(reinterpret_cast<const q8i::F*>(h), in);
    flow::encode<hidden/32>(in, codes, scales);
    __syncthreads();
    const float z = panel.dot(codes, scales, l);
    if (!l) y[row] = z;
}

inline void launch_expert(const void* up, const void* down, const float* x, float* h, float* y,
                          flow::Gates& g, hipStream_t s) {
    expert_chain<<<flow_up + flow_down, flow::threads, 0, s>>>(
        static_cast<const q8i::I*>(up), static_cast<const q8i::I*>(down), reinterpret_cast<const q8i::F*>(x),
        h, y, g.device, g.tickets, g.first + flow_up);
    g.accepted(flow_up + flow_down, flow_up, 0);
}
} // namespace moe_detail
