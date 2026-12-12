#pragma once
#include "dflash2_qwen.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::core {
// Single outstanding window. PP2/3 publish taps, PP3 owns the only committed
// context encoder, PP0 returns raw FP32 pre-norm residuals. No host payload copy.
class VerdictBody {
    using Draft = dflash2_qwen::Drafter;
    static constexpr int width = dflash2_qwen::kWidth;
    static constexpr size_t taps = 96, residual = taps+5*2*width, kv = residual+8*width;
    static constexpr size_t box_bytes = kv*4+Draft::verdict_kv_bytes;
    std::unique_ptr<Draft> draft;
    Draft* canonical=nullptr; // declared before this object in generate
    uint32_t *host=nullptr, *dev[4]{}, *counter[4]{};
    int64_t position=0, lo=-1, hi=-1;
    int next[2]{}, rows=0, correction=0;
    uint32_t epoch=0;
    bool active=false, submitted=false, approved=false, poisoned=false;
    bool use=false, audit=false, credit=false;
    struct Stats {
        unsigned pairs=0, rejects=0, launches=0, ready=0, bad=0, eligible=0, used=0, exact=0;
        unsigned fresh=0, reused=0;
        double fresh_ms=0, reused_ms=0;
    } stats;
    static void check(cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    static bool drain(int device, cudaStream_t stream) noexcept {
        const OnDevice on(device);
        int current=-1;
        return cudaGetDevice(&current)==cudaSuccess && current==device && cudaStreamSynchronize(stream)==cudaSuccess;
    }
public:
    void init(const char* mode, const char* path, const std::string& target, Draft& owner) {
        audit=!std::strcmp(mode,"check");
        credit=!std::strcmp(mode,"credit");
        use=audit || credit || !std::strcmp(mode,"use");
        if (!use && std::strcmp(mode,"sham")) throw std::invalid_argument("VERDICT16_BODY: sham/use/credit/check");
        canonical=&owner;
        const OnDevice on(0);
        dflash2_qwen::Borrow options;
        options.host_embed=true;
        options.body_only=true;
        draft=std::make_unique<Draft>(path,target,0,options);
        check(hipHostMalloc((void**)&host,box_bytes,hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent));
        std::memset(host,0,box_bytes);
        for (int k : {0,2,3}) {
            const OnDevice owner_device(k);
            check(cudaHostGetDevicePointer((void**)&dev[k],host,0));
            if (k) {
                check(cudaMalloc((void**)&counter[k],64));
                check(cudaMemset(counter[k],0,64));
            }
        }
        std::fprintf(stderr,"VERDICT16_USE_READY mode=%s fp32=1 layers=5 B=8 mapped=%zu kv=committed\n",mode,box_bytes);
    }
    ~VerdictBody() {
        // Both readers can have outstanding work after partial submission. On
        // failed owner cleanup never free a mailbox still named by a graph.
        const bool reader_ok=!canonical || drain(3,canonical->stream());
        const bool body_ok=!draft || drain(0,draft->stream());
        if (!body_ok) (void)draft.release();
        else draft.reset();
        if (!reader_ok || !body_ok || poisoned) return;
        for (int k : {2,3}) if (counter[k]) {
            const OnDevice owner(k);
            if (cudaFree(counter[k])!=cudaSuccess) return;
        }
        if (host) (void)cudaFreeHost(host);
    }
    void abort_window() noexcept {
        poisoned=true; approved=false;
        if (draft) (void)drain(0,draft->stream());
    }
    void gap() {
        draft->reset(); lo=hi=-1; approved=false;
    }
    void reset(bool enabled) {
        gap(); active=enabled; stats={};
    }
    // Queued behind the canonical append on its own stream. The ordinary
    // context sync MUST complete before a new verification or consumption.
    void publish_context(int64_t p, int n) {
        if (!active) return;
        if (hi>=0 && hi!=p) throw std::logic_error("VERDICT16 context discontinuity");
        canonical->export_kv(dev[3]+kv,p,n);
        hi=p+n;
        lo=std::max(lo<0 ? p : lo,hi-dflash2_qwen::kWindow);
    }
    void capture(int device, int tap, const float* src, cudaStream_t stream) const {
        if (device!=(tap<3?2:3)) throw std::logic_error("VERDICT16 tap owner");
        kernels::head_split_publish(src,2*width*sizeof(float),dev[device]+taps+tap*2*width,dev[device]+16*tap,
                                    counter[device]+tap,stream);
    }
    void begin(int64_t p, const int32_t* tokens, int T) {
        position=p;
        approved=submitted=false;
        if (T<4 || (T&1)) return;
        if (!++epoch) ++epoch;
        next[0]=tokens[1]; next[1]=tokens[2];
        // Prior graph, provisional stream and consumer have all joined.
        for (int i=0;i<6;++i) __atomic_store_n(host+16*i,0u,__ATOMIC_RELEASE);
    }
    void launch(const uint32_t* picks) {
        if (!active || poisoned || hi!=position || lo<0 || lo>=hi) return;
        kernels::HeadPick pair[2];
        std::memcpy(pair,picks,sizeof pair);
        if (pair[0].bad || pair[1].bad) return;
        rows=pair[0].id!=next[0] ? 1 : pair[1].id!=next[1] ? 2 : 0;
        if (!rows) return;
        correction=pair[rows-1].id;
        if (correction<0 || correction>=dflash2_qwen::kVocab) return;
        for (int tap=0;tap<5;++tap)
            if (!__atomic_load_n(host+16*tap,__ATOMIC_ACQUIRE)) return;
        submitted=true;
        ++stats.launches;
        draft->provisional(reinterpret_cast<const float*>(dev[0]+taps),dev[0]+kv,lo,position,rows,correction,
                           reinterpret_cast<float*>(dev[0]+residual),dev[0]+80,epoch);
    }
    bool finish(int rejected) {
        ++stats.pairs;
        stats.rejects+=rejected!=0;
        if (!submitted) return true;
        const bool on_time=__atomic_load_n(host+80,__ATOMIC_ACQUIRE)==epoch;
        if (!drain(0,draft->stream()) || __atomic_load_n(host+80,__ATOMIC_ACQUIRE)!=epoch) return false;
        const bool bad=__atomic_load_n(host+81,__ATOMIC_ACQUIRE)!=0;
        stats.ready+=on_time;
        stats.bad+=bad;
        approved=on_time && !bad && rows==rejected;
        return true;
    }
    // One-shot lease. Called only AFTER successful ver.commit, finite guard,
    // EOS/STOP check, and canonical context append including the kept prefix.
    const float* take(int64_t p, int kept, int accepted, int anchor, int B, bool stopped) {
        const bool ok=approved;
        approved=false;
        if (!ok || stopped || poisoned || !active || B!=8 || position!=p || rows!=kept ||
            accepted+1!=rows || hi!=p+kept || correction!=anchor ||
            __atomic_load_n(host+80,__ATOMIC_ACQUIRE)!=epoch || __atomic_load_n(host+81,__ATOMIC_ACQUIRE)) return nullptr;
        ++stats.eligible;
        if (!use) return nullptr;
        ++stats.used;
        return reinterpret_cast<const float*>(dev[3]+residual);
    }
    bool valid_proposal(const dflash2_qwen::Result& r) {
        bool ok=r.steps==7;
        for (auto v:r.tokens) ok &= v>=0 && v<dflash2_qwen::kVocab;
        for (auto v:r.top_ids) ok &= v>=0 && v<dflash2_qwen::kVocab;
        for (auto v:r.unary) ok &= std::isfinite(v);
        for (auto v:r.prob) ok &= v==1.f;
        if (!ok) { ++stats.bad; --stats.used; }
        return ok;
    }
    void compare(int anchor, int64_t p, const dflash2_qwen::Result& result) {
        if (!audit) return;
        const auto fresh=canonical->ask(anchor,p,8);
        const auto same=[](const auto& a, const auto& b) { return !std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0])); };
        if (result.steps!=fresh.steps || !same(result.tokens,fresh.tokens) || !same(result.prob,fresh.prob) ||
            !same(result.top_ids,fresh.top_ids) || !same(result.unary,fresh.unary))
            throw std::runtime_error("VERDICT16 B8 exact proposal mismatch");
        ++stats.exact;
    }
    bool price_credit() const { return credit && active && !poisoned; }
    void price(bool reused, double ms) {
        if (reused) { ++stats.reused; stats.reused_ms+=ms; }
        else { ++stats.fresh; stats.fresh_ms+=ms; }
    }
    void report() const {
        std::fprintf(stderr,"VERDICT16_USE pairs=%u rejects=%u launches=%u ready=%u bad=%u eligible=%u used=%u exact=%u fresh=%u reused=%u fresh_ms=%.6f reused_ms=%.6f\n",
            stats.pairs,stats.rejects,stats.launches,stats.ready,stats.bad,stats.eligible,stats.used,stats.exact,
            stats.fresh,stats.reused,stats.fresh_ms,stats.reused_ms);
    }
};
} // namespace strata::core
