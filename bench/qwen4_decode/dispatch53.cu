// Shape-only HIP replay. Input: device T variant nodes, then per node
// blocks threads LDS dependency_count dependency_index... in topological order.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <stdexcept>

namespace {
void ck(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void require(bool ok) { if (!ok) throw std::runtime_error("invalid graph"); }
__global__ void noop53() { asm volatile("s_nop 0"); }
struct Node {
    int grid, block, lds;
    std::vector<int> deps;
};
float price(const std::vector<Node>& seq, int mode, hipStream_t stream) {
    hipGraph_t graph;
    ck(hipGraphCreate(&graph, 0));
    std::vector<hipGraphNode_t> nodes;
    for (const auto& n : seq) {
        std::vector<hipGraphNode_t> deps;
        for (auto k : n.deps) deps.push_back(nodes.at(k));
        hipKernelNodeParams p{};
        p.func = reinterpret_cast<void*>(noop53);
        p.gridDim = dim3(mode ? n.grid : 1);
        p.blockDim = dim3(mode ? n.block : 64);
        p.sharedMemBytes = mode == 2 ? n.lds : 0;
        hipGraphNode_t node;
        ck(hipGraphAddKernelNode(&node, graph, deps.empty() ? nullptr : deps.data(), deps.size(), &p));
        nodes.push_back(node);
    }
    hipGraphExec_t exec;
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    hipEvent_t begin, end;
    ck(hipEventCreate(&begin)); ck(hipEventCreate(&end));
    std::vector<float> times;
    for (int i = 0; i < 10; ++i) {
        ck(hipEventRecord(begin, stream));
        for (int r = 0; r < 8; ++r) ck(hipGraphLaunch(exec, stream));
        ck(hipEventRecord(end, stream));
        ck(hipEventSynchronize(end));
        float ms;
        ck(hipEventElapsedTime(&ms, begin, end));
        if (i) times.push_back(ms * 125.f);
    }
    ck(hipEventDestroy(begin)); ck(hipEventDestroy(end));
    ck(hipGraphExecDestroy(exec)); ck(hipGraphDestroy(graph));
    std::sort(times.begin(), times.end());
    return times.at(4);
}
}
int main() {
    int d, t, v, count;
    while (std::scanf("%d%d%d%d", &d, &t, &v, &count) == 4) {
        require(count > 0 && count <= 10000);
        std::vector<Node> seq(count);
        int j = 0;
        for (auto& n : seq) {
            int m;
            require(std::scanf("%d%d%d%d", &n.grid, &n.block, &n.lds, &m) == 4);
            require(n.grid > 0 && n.block > 0 && n.block <= 1024 && n.lds >= 0 && m >= 0 && m <= j);
            n.deps.resize(m);
            for (int& k : n.deps) require(std::scanf("%d", &k) == 1 && k >= 0 && k < j);
            ++j;
        }
        ck(hipSetDevice(d));
        hipStream_t s;
        ck(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        for (int mode : {0,1,2,2,1,0}) {
            float us = price(seq, mode, s);
            std::printf("%d %d %d %d %d %.3f\n", d, t, v, count, mode, us);
            std::fflush(stdout);
        }
        ck(hipStreamDestroy(s));
    }
    return std::feof(stdin) ? 0 : 1;
}
