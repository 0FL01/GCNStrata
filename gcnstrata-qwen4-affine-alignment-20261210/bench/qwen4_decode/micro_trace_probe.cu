// Standalone graph/mailbox/clock ABI oracle. Its integer body is synthetic:
// this executable never establishes Q8 model compute or multi-GPU overlap.
#if !defined(STRATA_Q4_MICRO_TRACE_BUILD) || !STRATA_Q4_MICRO_TRACE_BUILD
#error "Standalone trace probe requires explicit STRATA_Q4_MICRO_TRACE_BUILD=1"
#endif
#include <cuda_runtime.h>
#include "../../src/kernels/cuda/qwen4_micro_trace.cuh"
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace strata::kernels;
using micro_trace_detail::check;
__global__ void body(uint32_t* output, int loops) {
    const unsigned long long first = micro_trace_detail::begin();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t v = uint32_t(row);
    for (int i = 0; i < loops; ++i) v = v*1664525u+1013904223u;
    output[row] = v;
    micro_trace_detail::end(first, 0, 2048, 8192, 2, 4);
}
int main() {
    try {
        check(cudaSetDevice(0), "probe logical device0");
        std::string err;
        if (!qwen4_micro_trace_prepare(0,err)) throw std::runtime_error(err);
        cudaStream_t stream{};
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"probe stream");
        int32_t* position = nullptr;
        uint32_t* output = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&position),sizeof(int32_t)),"probe position");
        check(cudaMalloc(reinterpret_cast<void**>(&output),8192*sizeof(uint32_t)),"probe output");
        const int32_t pos = 2048;
        check(cudaMemcpy(position,&pos,sizeof(pos),cudaMemcpyHostToDevice),"probe position init");
        cudaGraph_t graph{}; cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"probe capture");
        qwen4_micro_trace_phase(MicroTracePhase::StageEntry,-1,position,stream);
        for (int g = 0; g < 4; ++g) {
            for (auto p : {MicroTracePhase::GroupEntry,MicroTracePhase::WaitDone,MicroTracePhase::PayloadDone})
                qwen4_micro_trace_phase(p,g,position,stream);
            body<<<32,256,0,stream>>>(output,1000);
            qwen4_micro_trace_phase(MicroTracePhase::ComputeDone,g,position,stream);
            qwen4_micro_trace_phase(MicroTracePhase::PublishDone,g,position,stream);
        }
        qwen4_micro_trace_phase(MicroTracePhase::StageDone,-1,position,stream);
        check(cudaStreamEndCapture(stream,&graph),"probe capture end");
        check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"probe instantiate");
        for (int i = 0; i < 4; ++i) check(cudaGraphLaunch(exec,stream),"probe replay");
        check(cudaStreamSynchronize(stream),"probe drain");
        std::vector<uint32_t> actual(8192);
        check(cudaMemcpy(actual.data(),output,actual.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost),"probe output read");
        for (unsigned row = 0; row < actual.size(); ++row) {
            uint32_t expected = row;
            for (int i = 0; i < 1000; ++i) expected = expected*1664525u+1013904223u;
            if (actual[row] != expected) throw std::runtime_error("probe arithmetic mismatch");
        }
        qwen4_micro_trace_finish(0);
        check(cudaGraphExecDestroy(exec),"probe exec release");
        check(cudaGraphDestroy(graph),"probe graph release");
        check(cudaStreamDestroy(stream),"probe stream release");
        check(cudaFree(position),"probe position release");
        check(cudaFree(output),"probe output release");
        std::puts("PASS_GRAPH_MAILBOX_ARITHMETIC; raw calibration/log coverage requires reader admission");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"PROBE_FAIL %s\n",e.what());
        return 1;
    }
}
