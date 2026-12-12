#pragma once
#include "dflash2_qwen.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::core {
// No draft head and no return path to the live ask. The caller serializes
// windows. Probe output is compared only AFTER the fresh canonical ask.
class VerdictBody {
    static constexpr int width = dflash2_qwen::kWidth;
    static constexpr size_t hidden = 8*width*sizeof(float);
    static constexpr size_t tap_bytes = 2*width*sizeof(float);
    static constexpr size_t box_bytes = 384 + 5*tap_bytes;
    std::unique_ptr<dflash2_qwen::Drafter> draft;
    uint32_t *host=nullptr, *dev[4]{}, *counter[4]{};
    float *input=nullptr, *result=nullptr, *reference=nullptr;
    int64_t position=0, submitted=0, done=0;
    int next[2]{}, rows=0, correction=0;
    bool active=false, audit=false;
    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    static int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
public:
    void init(const char* mode, const char* path, const std::string& target) {
        audit=!std::strcmp(mode,"audit");
        active=audit || !std::strcmp(mode,"run");
        if (!active && std::strcmp(mode,"mirror")) throw std::invalid_argument("VERDICT16_BODY: mirror/run/audit");
        const OnDevice on(0);
        dflash2_qwen::Borrow options;
        options.host_embed=true;
        options.body_only=true;
        draft=std::make_unique<dflash2_qwen::Drafter>(path,target,0,options);
        check(cudaHostAlloc((void**)&host,box_bytes,cudaHostAllocMapped|cudaHostAllocPortable));
        std::memset(host,0,box_bytes);
        check(cudaMallocHost((void**)&input,5*tap_bytes));
        if (audit) {
            check(cudaMallocHost((void**)&result,hidden));
            check(cudaMallocHost((void**)&reference,hidden));
        }
        for (int k : {0,2,3}) {
            const OnDevice owner(k);
            check(cudaHostGetDevicePointer((void**)&dev[k],host,0));
            check(cudaMalloc((void**)&counter[k],64));
            check(cudaMemset(counter[k],0,64));
        }
        std::fprintf(stderr,"VERDICT16_BODY_READY mode=%s fp32=1 layers=5 B=8 discard=1\n",mode);
    }
    ~VerdictBody() {
        const OnDevice on(0);
        if (draft && cudaStreamSynchronize(draft->stream())!=cudaSuccess) {
            (void)draft.release(); return;
        }
        draft.reset();
        for (int k : {0,2,3}) if (counter[k]) {
            const OnDevice owner(k);
            if (cudaFree(counter[k])!=cudaSuccess) return;
        }
        for (void* p : {(void*)host,(void*)input,(void*)result,(void*)reference}) if (p) cudaFreeHost(p);
    }
    void reset() { draft->reset(); rows=0; }
    void mirror(const float* taps, int64_t p, int n) { draft->mirror(taps,p,n); }
    bool drain() const {
        const OnDevice on(0);
        return cudaStreamSynchronize(draft->stream())==cudaSuccess;
    }
    // One writer per tap. Leave the normal D2D tap staging intact.
    void capture(int device, int tap, const float* src, cudaStream_t stream) const {
        if (device!=(tap<3?2:3)) throw std::logic_error("VERDICT16 tap owner");
        kernels::head_split_publish(src,tap_bytes,dev[device]+96+tap*2*width,dev[device]+16*tap,
                                    counter[device]+tap,stream);
    }
    void begin(int64_t p, const int32_t* tokens, int T) {
        position=p;
        submitted=done=rows=0;
        if (T<4 || (T&1)) return;
        next[0]=tokens[1]; next[1]=tokens[2];
        // Clear only the host doorbells, after all prior readers and writers drained.
        for (int i=0;i<6;++i) __atomic_store_n(host+16*i,0u,__ATOMIC_RELEASE);
    }
    void launch(const uint32_t* picks) {
        if (!active) return;
        kernels::HeadPick pair[2];
        std::memcpy(pair,picks,sizeof pair);
        if (pair[0].bad || pair[1].bad) return;
        rows=pair[0].id!=next[0] ? 1 : pair[1].id!=next[1] ? 2 : 0;
        if (!rows) return;
        correction=pair[rows-1].id;
        submitted=now();
        for (int tap=0;tap<5;++tap) {
            if (!__atomic_load_n(host+16*tap,__ATOMIC_ACQUIRE)) throw std::runtime_error("VERDICT16 missing tap");
            for (int r=0;r<rows;++r) std::memcpy(input+(5*r+tap)*width,
                host+96+(2*tap+r)*width,width*sizeof(float));
        }
        const OnDevice on(0);
        draft->provisional(input,position,rows,correction,result);
        // Zero payload; only the coherent completion flag is published.
        kernels::head_split_publish(counter[0]+4,0,dev[0]+96,dev[0]+80,counter[0],draft->stream());
    }
    void poll() {
        if (submitted && !done && __atomic_load_n(host+80,__ATOMIC_ACQUIRE)) done=now();
    }
    bool finish(uint32_t seq, int rejected, int64_t merged) {
        if (!submitted) return true;
        poll();
        const bool observed=done!=0;
        if (!drain() || rows!=rejected || !__atomic_load_n(host+80,__ATOMIC_ACQUIRE)) return false;
        const auto joined=now();
        std::fprintf(stderr,"VERDICT16_BODY seq=%u rows=%d ready=%d elapsed_us=%lld exposed_us=%lld\n",
                     seq,rows,int(observed),(long long)(((observed?done:joined)-submitted)/1000),
                     (long long)((joined-merged)/1000));
        return true;
    }
    float* audit_output(int64_t p, int anchor, int B) const {
        return audit && submitted && B==8 && p==position+rows && anchor==correction ? reference : nullptr;
    }
    void compare() const {
        if (std::memcmp(reference,result,hidden)) throw std::runtime_error("VERDICT16 hidden mismatch");
        std::fprintf(stderr,"VERDICT16_BODY_EXACT rows=%d floats=%d\n",rows,8*width);
    }
};
} // namespace strata::core
