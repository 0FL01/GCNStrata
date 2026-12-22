#pragma once

// Opt-in D13 head dispatch queue (NEMO_D13_QUEUE=1/2/3). Keeps arithmetic and
// reduction order identical to the stock path while cutting host wakeup,
// serial 4-GPU dispatch skew, and small SDMA input/output transfers.
namespace d13_queue {
static_assert(width % 1024 == 0 && sizeof(top_detail::Best) == sizeof(uint64_t));
static_assert(sizeof(unit_draw::Tile) % sizeof(uint64_t) == 0);

__global__ void copy_f4(float4* __restrict__ dst, const float4* __restrict__ src, int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) dst[i]=src[i];
}
// Every wave drains its own coherent PCIe writes before the CTA barrier so
// lane 0 only publishes `epoch` after all payload stores are system-visible.
__global__ void relay_signal_u64(volatile uint64_t* __restrict__ dst, const uint64_t* __restrict__ src,
                                 int n, uint32_t* __restrict__ flag, uint32_t epoch) {
    for (int i=threadIdx.x;i<n;i+=blockDim.x) dst[i]=src[i];
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x) __hip_atomic_store(flag,epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void signal_best2(volatile uint64_t* __restrict__ dst0, const uint64_t* __restrict__ src0,
                             volatile uint64_t* __restrict__ dst1, const uint64_t* __restrict__ src1,
                             int n, uint32_t* __restrict__ flag, uint32_t epoch) {
    int i=threadIdx.x;
    if (i<n) {
        dst0[i]=src0[i];
        if (dst1) dst1[i]=src1[i];
    }
    __threadfence_system();
    __syncthreads();
    if (!i) __hip_atomic_store(flag,epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}

#include "head_submit.hpp"

inline void wait_mask(uint32_t* const flags[4], uint32_t epoch, unsigned mask,
                      const int devices[4], const hipStream_t streams[4]) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
    unsigned pending=mask;
    unsigned polls=0;
    while (pending) {
        for (int d=0;d<4;++d) {
            if ((pending&(1u<<d)) && __atomic_load_n(flags[d],__ATOMIC_ACQUIRE)==epoch)
                pending&=~(1u<<d);
        }
        if (!pending) return;
        if ((++polls&65535u)==0) {
            for (int d=0;d<4;++d) {
                if (!(pending&(1u<<d))) continue;
                HIP_OK(hipSetDevice(devices[d]));
                hipError_t st=hipStreamQuery(streams[d]);
                if (st!=hipErrorNotReady) {
                    HIP_OK(st);
                    if (__atomic_load_n(flags[d],__ATOMIC_ACQUIRE)!=epoch)
                        throw std::runtime_error("d13 queue: stream finished without completion signal");
                    pending&=~(1u<<d);
                }
            }
            if (pending && std::chrono::steady_clock::now()>=deadline) {
                // A poisoned cross-device wait cannot be drained safely in a destructor.
                std::fprintf(stderr,"d13 queue: stalled mask=%x epoch=%u\n",pending,epoch);
                std::fflush(stderr);
                std::_Exit(124);
            }
        }
        pause_cpu();
    }
}
} // namespace d13_queue

// One read-only quarter of output.weight per GPU. Only 12 KiB of input and
// one candidate per device cross PCIe on the greedy path. The row reduction
// stays local: neither the arithmetic nor the finite/tie policy changes.
// Do not start a new target projection until the current scores are consumed.
struct SplitHead {
    static constexpr int rows=vocab/4;
    static_assert(vocab % 4 == 0 && rows % 1024 == 0 && width % 32 == 0);
    struct Part {
        hipStream_t stream{};
        void* w=nullptr;
        float *input=nullptr,*scores=nullptr;
        top_detail::Best* picks=nullptr;
    } part[4];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // DMA certificates are scratch for one projection. The preceding
    // request predicts eligibility; sample() checks the actual parameters.
    unit_draw::Tile* unit=nullptr;
    bool anticipate=false, current=false;
    long direct=0, fallback=0;
    struct Queue {
        static constexpr int unit_tiles=rows/unit_draw::size;
        static constexpr int max_stride=(rows/topk_detail::tile)*(topk_detail::keep+1);
        static constexpr size_t off_hidden=0;
        static constexpr size_t off_done=width*sizeof(float);
        static constexpr size_t off_best=off_done+4*16*sizeof(uint32_t);
        static constexpr size_t off_out=off_best+64;
        static constexpr size_t bytes=off_out+4*size_t(max_stride)*sizeof(top_detail::Best);
        static_assert(off_done%64==0 && off_best%64==0 && off_out%64==0);
        static_assert(max_stride>=rows/topk_detail::tile*topk_detail::keep);
        static_assert(unit_tiles*sizeof(unit_draw::Tile)<=
                      (rows/256+1+rows/topk_detail::tile*topk_detail::keep+topk_detail::capacity)*sizeof(top_detail::Best));
        unsigned char* base=nullptr;
        float* hidden=nullptr;
        uint32_t* done[4]={};
        top_detail::Best *best=nullptr, *out=nullptr;
        float* dev_hidden[4]={};
        uint32_t* dev_done[4]={};
        top_detail::Best *dev_best[4]={}, *dev_out[4]={};
        unit_draw::Tile* dev_unit[4]={};
        hipEvent_t ev_ready{};
        uint32_t epoch=0;
        uint64_t launches=0;
        std::unique_ptr<d13_queue::ParallelSubmit> submit;
        void cleanup() noexcept {
            submit.reset();
            (void)hipSetDevice(3);
            if (ev_ready) { (void)hipEventDestroy(ev_ready); ev_ready={}; }
            if (base) { (void)hipHostFree(base); base=nullptr; }
        }
        Queue(unit_draw::Tile* unit_host, bool parallel) {
            try {
                HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&base),bytes,
                                     hipHostMallocPortable|hipHostMallocMapped|hipHostMallocCoherent));
                std::memset(base,0,bytes);
                hidden=reinterpret_cast<float*>(base+off_hidden);
                for (int d=0;d<4;++d) done[d]=reinterpret_cast<uint32_t*>(base+off_done)+d*16;
                best=reinterpret_cast<top_detail::Best*>(base+off_best);
                out=reinterpret_cast<top_detail::Best*>(base+off_out);
                for (int d=0;d<4;++d) {
                    HIP_OK(hipSetDevice(d));
                    void* p=nullptr;
                    HIP_OK(hipHostGetDevicePointer(&p,base,0));
                    auto* db=static_cast<unsigned char*>(p);
                    dev_hidden[d]=reinterpret_cast<float*>(db+off_hidden);
                    dev_done[d]=reinterpret_cast<uint32_t*>(db+off_done)+d*16;
                    dev_best[d]=reinterpret_cast<top_detail::Best*>(db+off_best);
                    dev_out[d]=reinterpret_cast<top_detail::Best*>(db+off_out);
                    if (unit_host) {
                        void* up=nullptr;
                        HIP_OK(hipHostGetDevicePointer(&up,unit_host,0));
                        dev_unit[d]=static_cast<unit_draw::Tile*>(up)+d*unit_tiles;
                    }
                }
                HIP_OK(hipSetDevice(3));
                HIP_OK(hipEventCreateWithFlags(&ev_ready,hipEventDisableTiming));
                if (parallel) submit=std::make_unique<d13_queue::ParallelSubmit>(0,1,2);
            } catch (...) {
                cleanup();
                throw;
            }
        }
        ~Queue() { cleanup(); }
    };
    std::unique_ptr<Queue> q;
    bool queued() const { return bool(q); }
    uint64_t queue_launches() const { return q ? q->launches : 0; }
    void reset_queue_stats() { if (q) q->launches=0; }
    SplitHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages) {
        constexpr size_t bytes=size_t(rows)*width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=4*bytes) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        for (int d=0;d<4;++d) {
            stages[d]->select();
            auto& pool=stages[d]->global;
            auto& p=part[d];
            p.w=pool.reserve(bytes);
            HIP_OK(hipMemcpy(p.w,raw+d*bytes,bytes,hipMemcpyHostToDevice));
            repack_plane(p.w,bytes,width,rows);
            p.input=pool.alloc(width);
            p.scores=pool.alloc(rows);
            p.picks=static_cast<top_detail::Best*>(pool.reserve(topk_detail::scratch_bytes(rows)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),width*4+4*sizeof(*best),hipHostMallocPortable));
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
        if (mi50_plan()) HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&unit),unit_draw::count*sizeof(*unit),
                                           hipHostMallocPortable|hipHostMallocCoherent|(d13_queue_mode()?hipHostMallocMapped:0)));
        if (d13_queue_mode()) q=std::make_unique<Queue>(unit,d13_queue_mode()==3);
    }
    ~SplitHead() {
        if (q) {
            for (int d=0;d<4;++d) {
                (void)hipSetDevice(d);
                (void)hipStreamSynchronize(part[d].stream);
            }
            q.reset();
        }
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(part[d].stream);
        }
        (void)hipHostFree(pinned);
        if (unit) {
            std::cerr<<"unit direct="<<direct<<" fallback="<<fallback<<"\n";
            (void)hipHostFree(unit);
        }
    }
    int reduce_unit() {
        constexpr int tiles=rows/unit_draw::size;
        int winner=0;
        for (int d=0;d<4;++d) {
            top_detail::Best local{-__builtin_inff(),-1};
            for (int i=d*tiles;i<(d+1)*tiles;++i) {
                const auto& t=unit[i];
                if (t.id<0 || t.id/unit_draw::size!=i) return -1;
                if (t.peak>local.score) local={t.peak,t.id-d*rows};
            }
            best[d]=local;
            if (local.score>best[winner].score) winner=d;
        }
        current=true;
        return winner*rows+best[winner].id;
    }
    int unit_projection() {
        constexpr int tiles=rows/unit_draw::size;
        if (tiles*sizeof(*unit)>topk_detail::scratch_bytes(rows)) throw std::runtime_error("unit tile scratch");
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            auto* host=unit+d*tiles;
            auto* out=reinterpret_cast<unit_draw::Tile*>(p.picks);
            unit_draw::reduce<<<tiles/4,256,0,p.stream>>>(p.scores,out,d*rows);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(host,out,tiles*sizeof(*unit),hipMemcpyDeviceToHost,p.stream));
        }
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(part[d].stream));
        }
        return reduce_unit();
    }
    static constexpr int count=rows/topk_detail::tile*topk_detail::keep;
    static_assert(rows%(4*topk_detail::tile)==0);
    bool ranked=false; // the current projection also populated the shared host shortlist

    // D12 only. Borrow pinned refinement space beyond the live shortlist.
    // Cache the scalar, never the scratch: sampling can reuse it immediately.
    top_detail::Best* margin_host=nullptr;
    double margin=-1;
    template<int K> int reduce_margin(top_detail::Best* host) {
        static_assert(K>=2 && K<=topk_detail::keep);
        constexpr int tiles=rows/topk_detail::tile, stride=tiles*(K+1);
        double first=-__builtin_inf(), second=first;
        int winner=0;
        for (int d=0;d<4;++d) {
            auto* items=margin_host+d*stride;
            top_detail::Best local{-__builtin_inff(),-1};
            for (int i=0;i<tiles*K;i+=K) {
                auto x=items[i];
                if (x.id<d*rows || x.id>=(d+1)*rows) return -1; // special tile
                x.id-=d*rows;
                if (x.score>local.score || (x.score==local.score && x.id<local.id)) local=x;
                // The two global leaders are among the first two per tile.
                // Equal scores at distinct IDs must give a zero gap.
                if (x.score>first) { second=first; first=x.score; winner=d; }
                else if (x.score>second) second=x.score;
                second=std::max(second,double(items[i+1].score));
            }
            best[d]=local;
            if (host) std::copy_n(items,tiles*K,host+d*tiles*K);
        }
        double mass=0;
        for (int d=0;d<4;++d) {
            auto* items=margin_host+d*stride;
            auto* sums=reinterpret_cast<const double*>(items+tiles*K);
            for (int i=0;i<tiles;++i) mass+=sums[i]*std::exp(double(items[i*K].score)-first);
        }
        if (!(mass>=1 && mass<=vocab && std::isfinite(second) && second<=first))
            throw std::runtime_error("invalid D12 target reduction");
        margin=-std::expm1(second-first)/mass;
        return winner*rows+best[winner].id;
    }
    template<int K> int measure(top_detail::Best* host) {
        static_assert(K>=2 && K<=topk_detail::keep);
        constexpr int tiles=rows/topk_detail::tile, stride=tiles*(K+1);
        static_assert((topk_detail::candidates+4*stride)*sizeof(top_detail::Best)<=topk_detail::host_bytes);
        topk_detail::collect<K,true>(shards(),margin_host);
        return reduce_margin<K>(host);
    }
    int reduce_ranked(top_detail::Best* host) {
        bool special=false;
        int winner=0;
        for (int d=0;d<4;++d) {
            best[d]={-__builtin_inff(),-1};
            for (int i=0;i<count;i+=topk_detail::keep) {
                const auto& x=host[d*count+i];
                if (x.id<d*rows || x.id>=(d+1)*rows) { special=true; break; }
                // Stripes interleave tiles: ties must compare token IDs.
                int local=x.id-d*rows;
                if (x.score>best[d].score || (x.score==best[d].score && local<best[d].id))
                    best[d]={x.score,local};
            }
            if (best[d].score>best[winner].score) winner=d;
        }
        if (special) return -1;
        ranked=true;
        return winner*rows+best[winner].id;
    }
    int finish_top1() {
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            top_detail::reduce<<<rows/1024,256,0,p.stream>>>(p.scores,p.picks);
            HIP_OK(hipGetLastError());
            auto* result=p.picks+rows/256;
            top_detail::finish<rows><<<1,64,0,p.stream>>>(p.picks,result);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(best+d,result,sizeof(*best),hipMemcpyDeviceToHost,p.stream));
        }
        int winner=0;
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(part[d].stream));
            if (best[d].id<0 || best[d].id>=rows) throw std::runtime_error("invalid sharded scores");
            if (best[d].score>best[winner].score) winner=d;
        }
        return winner*rows+best[winner].id;
    }

    int project(const float* hidden, hipStream_t source) {
        // Called with source device selected; do not touch stage scratch.
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        return project_host(pinned);
    }
    int project_host(const float* hidden, top_detail::Best* host=nullptr) {
        ranked=false;
        margin=-1;
        // Start all four long reads before queuing any reductions or receipts.
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            HIP_OK(hipMemcpyAsync(p.input,hidden,width*4,hipMemcpyHostToDevice,p.stream));
            q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
        }
        current=false;
        if (unit && anticipate && !host && !margin_host) {
            int id=unit_projection();
            if (id>=0) return id;
        }
        if (margin_host) {
            int id=host ? measure<topk_detail::keep>(host) : measure<2>(nullptr);
            if (id>=0) {
                ranked=host!=nullptr;
                return id;
            }
            // As below, retry special tiles through the finite check.
        } else if (host) {
            // On a special value retry via the ordinary finite-checking
            // reduction; subnormals will take the dense path at draw time.
            topk_detail::collect(shards(),host);
            int id=reduce_ranked(host);
            if (id>=0) return id;
        }
        return finish_top1();
    }
    template<class OnStage3>
    int project_stage3(const float* dev_hidden3, hipStream_t stage3_stream,
                       float* host_hidden_out, top_detail::Best* host, OnStage3&& on_stage3) {
        ranked=false;
        margin=-1;
        current=false;
        enum class Kind { Unit, Margin4, Margin2, Ranked, Top1 };
        Kind kind=Kind::Top1;
        if (unit && anticipate && !host && !margin_host) kind=Kind::Unit;
        else if (margin_host) kind=host ? Kind::Margin4 : Kind::Margin2;
        else if (host) kind=Kind::Ranked;
        const uint32_t ep=d13_queue::advance(q->epoch,q->done);
        ++q->launches;

        auto launch_shard=[&](int d, bool wait_ev, bool set_dev) {
            if (set_dev) HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            if (wait_ev) HIP_OK(hipStreamWaitEvent(p.stream,q->ev_ready,0));
            const float* in=d==3 ? dev_hidden3 : p.input;
            if (d!=3) {
                d13_queue::copy_f4<<<width/1024,256,0,p.stream>>>(
                    reinterpret_cast<float4*>(p.input),
                    reinterpret_cast<const float4*>(q->dev_hidden[d]),width/4);
                HIP_OK(hipGetLastError());
            }
            q8_plane(p.w,in,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
            switch (kind) {
            case Kind::Unit: {
                constexpr int tiles=rows/unit_draw::size;
                auto* out=reinterpret_cast<unit_draw::Tile*>(p.picks);
                unit_draw::reduce<<<tiles/4,256,0,p.stream>>>(p.scores,out,d*rows);
                HIP_OK(hipGetLastError());
                d13_queue::relay_signal_u64<<<1,256,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_unit[d]),
                    reinterpret_cast<const uint64_t*>(out),
                    tiles*int(sizeof(unit_draw::Tile)/sizeof(uint64_t)),q->dev_done[d],ep);
                break;
            }
            case Kind::Margin4: {
                constexpr int K=topk_detail::keep, tiles=rows/topk_detail::tile, stride=tiles*(K+1);
                auto* out=p.picks+rows/256+1;
                topk_detail::shortlist<K,true><<<tiles/4,256,0,p.stream>>>(p.scores,out,d*rows);
                HIP_OK(hipGetLastError());
                d13_queue::relay_signal_u64<<<1,256,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_out[d]+d*stride),
                    reinterpret_cast<const uint64_t*>(out),stride,q->dev_done[d],ep);
                break;
            }
            case Kind::Margin2: {
                constexpr int K=2, tiles=rows/topk_detail::tile, stride=tiles*(K+1);
                auto* out=p.picks+rows/256+1;
                topk_detail::shortlist<K,true><<<tiles/4,256,0,p.stream>>>(p.scores,out,d*rows);
                HIP_OK(hipGetLastError());
                d13_queue::relay_signal_u64<<<1,256,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_out[d]+d*stride),
                    reinterpret_cast<const uint64_t*>(out),stride,q->dev_done[d],ep);
                break;
            }
            case Kind::Ranked: {
                constexpr int tiles=rows/topk_detail::tile;
                auto* out=p.picks+rows/256+1;
                topk_detail::shortlist<topk_detail::keep,false><<<tiles/4,256,0,p.stream>>>(p.scores,out,d*rows);
                HIP_OK(hipGetLastError());
                d13_queue::relay_signal_u64<<<1,256,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_out[d]+d*count),
                    reinterpret_cast<const uint64_t*>(out),count,q->dev_done[d],ep);
                break;
            }
            case Kind::Top1: {
                top_detail::reduce<<<rows/1024,256,0,p.stream>>>(p.scores,p.picks);
                HIP_OK(hipGetLastError());
                auto* result=p.picks+rows/256;
                top_detail::finish<rows><<<1,64,0,p.stream>>>(p.picks,result);
                HIP_OK(hipGetLastError());
                d13_queue::signal_best2<<<1,64,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_best[d]+d),
                    reinterpret_cast<const uint64_t*>(result),
                    nullptr,nullptr,1,q->dev_done[d],ep);
                break;
            }
            }
            HIP_OK(hipGetLastError());
        };

        auto drain_error=[&] {
            (void)hipSetDevice(3);
            (void)hipStreamSynchronize(stage3_stream);
            for (int d=0;d<4;++d) {
                (void)hipSetDevice(d);
                (void)hipStreamSynchronize(part[d].stream);
            }
        };

        try {
            HIP_OK(hipSetDevice(3));
            // Finish the 3-CTA coherent hidden publish before firing ev_ready so
            // GPU 3's 4096-CTA q8_plane cannot starve copy_f4 and delay GPUs 0..2.
            d13_queue::copy_f4<<<width/1024,256,0,stage3_stream>>>(
                reinterpret_cast<float4*>(q->dev_hidden[3]),
                reinterpret_cast<const float4*>(dev_hidden3),width/4);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(q->ev_ready,stage3_stream));
            if (q->submit) {
                launch_shard(3,true,true);
                HIP_OK(hipEventSynchronize(q->ev_ready));
                on_stage3();
                struct Job { decltype(launch_shard)* fn; } job{&launch_shard};
                q->submit->run(
                    [](void* p,int d){ (*static_cast<Job*>(p)->fn)(d,false,false); },
                    &job,
                    [&]{ std::memcpy(host_hidden_out,q->hidden,width*sizeof(float)); });
            } else {
                for (int d:{0,1,2,3}) launch_shard(d,true,true);
                HIP_OK(hipEventSynchronize(q->ev_ready));
                on_stage3();
                std::memcpy(host_hidden_out,q->hidden,width*sizeof(float));
            }
            const int devs[4]={0,1,2,3};
            const hipStream_t streams[4]={part[0].stream,part[1].stream,part[2].stream,part[3].stream};
            d13_queue::wait_mask(q->done,ep,0xFu,devs,streams);
        } catch (...) {
            drain_error();
            throw;
        }

        switch (kind) {
        case Kind::Unit: {
            int id=reduce_unit();
            if (id>=0) return id;
            break;
        }
        case Kind::Margin4: {
            constexpr int K=topk_detail::keep, stride=(rows/topk_detail::tile)*(K+1);
            std::memcpy(margin_host,q->out,4*size_t(stride)*sizeof(top_detail::Best));
            int id=reduce_margin<K>(host);
            if (id>=0) { ranked=true; return id; }
            break;
        }
        case Kind::Margin2: {
            constexpr int K=2, stride=(rows/topk_detail::tile)*(K+1);
            std::memcpy(margin_host,q->out,4*size_t(stride)*sizeof(top_detail::Best));
            int id=reduce_margin<K>(nullptr);
            if (id>=0) return id;
            break;
        }
        case Kind::Ranked: {
            std::memcpy(host,q->out,4*size_t(count)*sizeof(top_detail::Best));
            int id=reduce_ranked(host);
            if (id>=0) return id;
            break;
        }
        case Kind::Top1: {
            std::memcpy(best,q->best,4*sizeof(top_detail::Best));
            int winner=0;
            for (int d=0;d<4;++d) {
                if (best[d].id<0 || best[d].id>=rows) throw std::runtime_error("invalid sharded scores");
                if (best[d].score>best[winner].score) winner=d;
            }
            return winner*rows+best[winner].id;
        }
        }
        return finish_top1();
    }
    std::array<cdf_detail::Shard,4> shards() const {
        std::array<cdf_detail::Shard,4> shards;
        for (int d=0;d<4;++d) {
            const auto& p=part[d];
            shards[d]={d,p.stream,p.scores,p.picks};
        }
        return shards;
    }
    int sample_full(int winner, double* host, double temp, uint64_t seed) const {
        return cdf_detail::sample(shards(),best[winner/rows].score,host,temp,seed);
    }
    void gather(float* scores) {
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemcpy(scores+d*rows,part[d].scores,rows*4,hipMemcpyDeviceToHost));
        }
    }
};

// Draft-only greedy projection shares immutable target quarters, not scores.
// Exact runner-up: each wave produced one winner. Only that winning
// wave could hide a better runner-up than the other waves' maxima.
namespace top_detail {
template<int Size> __global__ void finish_pair(const float* raw,const Best* parts,Best* result){
    int t=threadIdx.x;
    Best first=parts[t];
    for(int i=64;i<Size/256;i+=64) first=better(first,parts[i+t]);
    first=fold(first);
    Best next{-__builtin_inff(),vocab};
    for(int i=t;i<Size/256;i+=64) if(parts[i].id!=first.id) next=better(next,parts[i]);
    int base=(first.id&~1023)+(first.id&192)+t;
    if(first.id>=0) for(int j=base;j<base+1024;j+=256) if(j!=first.id) next=better(next,{raw[j],j});
    next=fold(next);
    if(!t){ result[0]=first; result[1]=next; }
}
}
struct DraftHead {
    float gap=0;
    bool pair=false;
    static constexpr int lexical=131072; // steady proposals score this many IDs
    static constexpr int parts=4;
    static constexpr int device[parts]={0,1,2,3};
    static constexpr int first[parts]={0,65536,131072,196608};
    static constexpr int count[parts]={65536,65536,65536,65536};
    static_assert(first[3]+count[3]==vocab);
    struct Part {
        hipStream_t stream{};
        void* w=nullptr;
        float *input=nullptr,*scores=nullptr;
        top_detail::Best* picks=nullptr;
    } part[parts];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // Restart layout: quarters 0-1 on GPU 0 and 2-3 on GPU 3, which are idle
    // while a restarting target token crosses stages 1 and 2. Extra copies of
    // quarter 1 (GPU 0) and quarter 2 (GPU 3) use the host parts' inputs.
    struct Extra { void* w=nullptr; float* scores=nullptr; top_detail::Best* picks=nullptr; } extra[parts];
    static constexpr int host_of[parts]={0,0,3,3};
    bool restart=false; // set by the session around picks made during a restart
    // Steady (chained) proposals score a lexical half of the vocabulary: every
    // ASCII token first, then the others by ID (priority i vs 8i), 131072 IDs
    // in ascending order, a quarter per GPU. Restarts keep the full vocabulary;
    // verification and the target are untouched. Any committed token outside
    // the half (other scripts: Cyrillic, CJK, ...) switches steady proposals
    // back to the full vocabulary for the next `window` tokens.
    static constexpr int small=lexical/4, window=64;
    std::vector<int> lex;
    std::vector<unsigned char> inlex;
    int foreign=window;
    void note(const int* ids, int n) {
        for (int i=0;i<n;++i) {
            if (ids[i]<0 || ids[i]>=vocab || !inlex[ids[i]]) foreign=window;
            else if (foreign) --foreign;
        }
    }
    void* shortw[parts]={};
    struct Queue {
        static constexpr size_t off_hidden=0;
        static constexpr size_t off_done=width*sizeof(float);
        static constexpr size_t off_best=off_done+4*16*sizeof(uint32_t);
        static constexpr size_t bytes=off_best+2*parts*sizeof(top_detail::Best);
        static_assert(off_done%64==0 && off_best%64==0);
        static_assert(device[0]==0 && device[1]==1 && device[2]==2 && device[3]==3);
        unsigned char* base=nullptr;
        uint32_t* done[4]={};
        top_detail::Best* best=nullptr;
        float* dev_hidden[4]={};
        uint32_t* dev_done[4]={};
        top_detail::Best* dev_best[4]={};
        hipEvent_t ev_ready{};
        uint32_t epoch=0;
        uint64_t launches=0;
        std::unique_ptr<d13_queue::ParallelSubmit> submit;
        void cleanup() noexcept {
            submit.reset();
            (void)hipSetDevice(device[0]);
            if (ev_ready) { (void)hipEventDestroy(ev_ready); ev_ready={}; }
            if (base) { (void)hipHostFree(base); base=nullptr; }
        }
        explicit Queue(bool parallel) {
            try {
                HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&base),bytes,
                                     hipHostMallocPortable|hipHostMallocMapped|hipHostMallocCoherent));
                std::memset(base,0,bytes);
                for (int i=0;i<parts;++i) done[i]=reinterpret_cast<uint32_t*>(base+off_done)+i*16;
                best=reinterpret_cast<top_detail::Best*>(base+off_best);
                for (int i=0;i<parts;++i) {
                    HIP_OK(hipSetDevice(device[i]));
                    void* p=nullptr;
                    HIP_OK(hipHostGetDevicePointer(&p,base,0));
                    auto* db=static_cast<unsigned char*>(p);
                    dev_hidden[i]=reinterpret_cast<float*>(db+off_hidden);
                    dev_done[i]=reinterpret_cast<uint32_t*>(db+off_done)+i*16;
                    dev_best[i]=reinterpret_cast<top_detail::Best*>(db+off_best);
                }
                HIP_OK(hipSetDevice(device[0]));
                HIP_OK(hipEventCreateWithFlags(&ev_ready,hipEventDisableTiming));
                if (parallel) submit=std::make_unique<d13_queue::ParallelSubmit>(device[1],device[2],device[3]);
            } catch (...) {
                cleanup();
                throw;
            }
        }
        ~Queue() { cleanup(); }
    };
    std::unique_ptr<Queue> q;
    uint64_t queue_launches() const { return q ? q->launches : 0; }
    void reset_queue_stats() { if (q) q->launches=0; }
    // `target` (the SplitHead) already holds every full quarter on its own GPU
    // with the identical repack; share those immutable weights (separate
    // streams, inputs, scores and picks) instead of a second 204 MiB copy.
    DraftHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages, const SplitHead* target) {
        if (!target) throw std::runtime_error("missing split head");
        constexpr size_t row=width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=size_t(vocab)*row) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        {
            const auto& ascii=model.ascii_tokens();
            if (ascii.size()!=size_t(vocab)) throw std::runtime_error("missing token table");
            std::vector<int> order(vocab);
            std::iota(order.begin(),order.end(),0);
            auto key=[&](int i){ return ascii[i] ? int64_t(i) : int64_t(i)*8; };
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){ return key(a)<key(b); });
            lex.assign(order.begin(),order.begin()+lexical);
            std::sort(lex.begin(),lex.end());
            inlex.assign(vocab,0);
            for (int id:lex) inlex[id]=1;
        }
        for (int i=0;i<parts;++i) {
            auto& stage=*stages[device[i]];
            stage.select();
            auto& p=part[i];
            {
                std::vector<unsigned char> data(size_t(small)*row);
                for (int j=0;j<small;++j) std::memcpy(data.data()+size_t(j)*row,raw+size_t(lex[i*small+j])*row,row);
                shortw[i]=stage.global.reserve(data.size());
                HIP_OK(hipMemcpy(shortw[i],data.data(),data.size(),hipMemcpyHostToDevice));
                repack_plane(shortw[i],data.size(),width,small);
            }
            p.w=target->part[device[i]].w;
            p.input=stage.global.alloc(width);
            p.scores=stage.global.alloc(count[i]);
            p.picks=static_cast<top_detail::Best*>(stage.global.reserve((count[i]/256+2)*sizeof(top_detail::Best)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        for (int i:{1,2}) {
            auto& stage=*stages[host_of[i]];
            stage.select();
            auto& x=extra[i];
            const size_t bytes=size_t(count[i])*row;
            x.w=stage.global.reserve(bytes);
            HIP_OK(hipMemcpy(x.w,raw+size_t(first[i])*row,bytes,hipMemcpyHostToDevice));
            repack_plane(x.w,bytes,width,count[i]);
            x.scores=stage.global.alloc(count[i]);
            x.picks=static_cast<top_detail::Best*>(stage.global.reserve((count[i]/256+2)*sizeof(top_detail::Best)));
        }
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),width*4+2*parts*sizeof(*best),hipHostMallocPortable));
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
        const int mode=d13_queue_mode();
        if (mode==1 || mode==3) q=std::make_unique<Queue>(mode==3);
    }
    ~DraftHead() {
        if (q) {
            for (int i=0;i<parts;++i) {
                (void)hipSetDevice(device[i]);
                (void)hipStreamSynchronize(part[i].stream);
            }
            q.reset();
        }
        for (int i=0;i<parts;++i) {
            (void)hipSetDevice(device[i]);
            (void)hipStreamDestroy(part[i].stream);
        }
        (void)hipHostFree(pinned);
    }
    int finish_pick(bool full, int n) {
        int winner=0;
        for (int i=0;i<parts;++i) {
            if (best[2*i].id<0 || best[2*i].id>=n) throw std::runtime_error("invalid draft scores");
            if (best[2*i].score>best[2*winner].score) winner=i;
        }
        if(pair){
            int k=2*winner+1;
            for(int j=0;j<parts;++j) if(j!=winner && (best[2*j].score>best[k].score || (best[2*j].score==best[k].score && 2*j<k))) k=2*j;
            gap=best[2*winner].score-best[k].score;
        }
        if (!full) return lex[size_t(winner)*small+best[2*winner].id];
        return first[winner]+best[2*winner].id;
    }
    int project_queued(const float* hidden, hipStream_t source) {
        const bool full=restart || foreign>0;
        const int n=full ? count[0] : small;
        const int words=pair ? 2 : 1;
        const uint32_t ep=d13_queue::advance(q->epoch,q->done);
        ++q->launches;

        auto launch_reduce=[&](hipStream_t s, float* scores, top_detail::Best* picks) {
            top_detail::reduce<<<n/1024,256,0,s>>>(scores,picks);
            auto* result=picks+n/256;
            if (pair) {
                if (full) top_detail::finish_pair<65536><<<1,64,0,s>>>(scores,picks,result);
                else top_detail::finish_pair<small><<<1,64,0,s>>>(scores,picks,result);
            } else if (full) top_detail::finish<65536><<<1,64,0,s>>>(picks,result);
            else top_detail::finish<small><<<1,64,0,s>>>(picks,result);
            HIP_OK(hipGetLastError());
            return result;
        };

        auto launch_gpu=[&](int at, bool wait_ev, bool set_dev) {
            if (set_dev) HIP_OK(hipSetDevice(device[at]));
            auto& p=part[at];
            if (wait_ev) HIP_OK(hipStreamWaitEvent(p.stream,q->ev_ready,0));
            const float* in=at==0 ? hidden : p.input;
            if (at!=0) {
                d13_queue::copy_f4<<<width/1024,256,0,p.stream>>>(
                    reinterpret_cast<float4*>(p.input),
                    reinterpret_cast<const float4*>(q->dev_hidden[at]),width/4);
                HIP_OK(hipGetLastError());
            }
            if (restart) {
                const int m=at==0 ? 1 : 2;
                q8_plane(p.w,in,p.scores,width,n,p.stream);
                q8_plane(extra[m].w,in,extra[m].scores,width,n,p.stream);
                HIP_OK(hipGetLastError());
                auto* res0=launch_reduce(p.stream,p.scores,p.picks);
                auto* res1=launch_reduce(p.stream,extra[m].scores,extra[m].picks);
                d13_queue::signal_best2<<<1,64,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_best[at]+2*at),
                    reinterpret_cast<const uint64_t*>(res0),
                    reinterpret_cast<volatile uint64_t*>(q->dev_best[at]+2*m),
                    reinterpret_cast<const uint64_t*>(res1),words,q->dev_done[at],ep);
            } else {
                void* w=full ? p.w : shortw[at];
                q8_plane(w,in,p.scores,width,n,p.stream);
                HIP_OK(hipGetLastError());
                auto* res=launch_reduce(p.stream,p.scores,p.picks);
                d13_queue::signal_best2<<<1,64,0,p.stream>>>(
                    reinterpret_cast<volatile uint64_t*>(q->dev_best[at]+2*at),
                    reinterpret_cast<const uint64_t*>(res),
                    nullptr,nullptr,words,q->dev_done[at],ep);
            }
            HIP_OK(hipGetLastError());
        };

        auto drain_error=[&] {
            (void)hipSetDevice(device[0]);
            (void)hipStreamSynchronize(source);
            for (int i=0;i<parts;++i) {
                if (restart && host_of[i]!=device[i]) continue;
                (void)hipSetDevice(device[i]);
                (void)hipStreamSynchronize(part[i].stream);
            }
        };

        try {
            HIP_OK(hipSetDevice(device[0]));
            d13_queue::copy_f4<<<width/1024,256,0,source>>>(
                reinterpret_cast<float4*>(q->dev_hidden[0]),
                reinterpret_cast<const float4*>(hidden),width/4);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(q->ev_ready,source));
            if (q->submit) {
                launch_gpu(0,true,true);
                HIP_OK(hipEventSynchronize(q->ev_ready));
                struct Job { decltype(launch_gpu)* fn; bool restart; } job{&launch_gpu,restart};
                q->submit->run(
                    [](void* p,int d){
                        auto* j=static_cast<Job*>(p);
                        if (!j->restart || d==3) (*j->fn)(d,false,false);
                    },
                    &job,[]{});
            } else {
                if (restart) {
                    launch_gpu(3,true,true);
                    launch_gpu(0,true,true);
                } else {
                    for (int at:{3,1,2,0}) launch_gpu(at,true,true);
                }
                HIP_OK(hipEventSynchronize(q->ev_ready));
            }
            const int devs[4]={device[0],device[1],device[2],device[3]};
            const hipStream_t streams[4]={part[0].stream,part[1].stream,part[2].stream,part[3].stream};
            const unsigned mask=restart ? ((1u<<0)|(1u<<3)) : 0xFu;
            d13_queue::wait_mask(q->done,ep,mask,devs,streams);
        } catch (...) {
            drain_error();
            throw;
        }
        std::memcpy(best,q->best,2*parts*sizeof(top_detail::Best));
        return finish_pick(full,n);
    }
    int project(const float* hidden, hipStream_t source) {
        if (q) return project_queued(hidden,source);
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        const bool full=restart || foreign>0;
        const int n=full ? count[0] : small;
        constexpr int order[parts]={0,3,1,2}; // host parts load their input first
        for (int i:order) {
            const bool moved=restart && host_of[i]!=device[i];
            const int at=moved ? host_of[i] : i;
            auto& p=part[at];
            HIP_OK(hipSetDevice(device[at]));
            void* w=moved ? extra[i].w : part[i].w;
            float* scores=moved ? extra[i].scores : part[i].scores;
            if (!moved) HIP_OK(hipMemcpyAsync(p.input,pinned,width*4,hipMemcpyHostToDevice,p.stream));
            if (!full) w=shortw[i];
            q8_plane(w,p.input,scores,width,n,p.stream);
        }
        // Match SplitHead: issue every shard's weight read before queuing
        // reductions and host receipts. Moved quarters share a host stream.
        for (int i:order) {
            const bool moved=restart && host_of[i]!=device[i];
            const int at=moved ? host_of[i] : i;
            auto& p=part[at];
            HIP_OK(hipSetDevice(device[at]));
            float* scores=moved ? extra[i].scores : part[i].scores;
            top_detail::Best* picks=moved ? extra[i].picks : part[i].picks;
            top_detail::reduce<<<n/1024,256,0,p.stream>>>(scores,picks);
            auto* result=picks+n/256;
            if(pair){
                if(full) top_detail::finish_pair<65536><<<1,64,0,p.stream>>>(scores,picks,result);
                else top_detail::finish_pair<small><<<1,64,0,p.stream>>>(scores,picks,result);
            } else if (full) top_detail::finish<65536><<<1,64,0,p.stream>>>(picks,result);
            else top_detail::finish<small><<<1,64,0,p.stream>>>(picks,result);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(best+2*i,result,(pair?2:1)*sizeof(*best),hipMemcpyDeviceToHost,p.stream));
        }
        for (int i=0;i<parts;++i) {
            if (restart && host_of[i]!=device[i]) continue;
            HIP_OK(hipSetDevice(device[i]));
            HIP_OK(hipStreamSynchronize(part[i].stream));
        }
        return finish_pick(full,n);
    }
};
