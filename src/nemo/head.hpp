#pragma once

// A sampled target needs both an all-logit validity check and ranked
// candidates. Publish them together, without a separate greedy reduction.
// A negative first ID requests the ordinary reduction (including its error
// policy) and dense sampling for subnormal or nonfinite inputs.
__global__ void target_candidates(const float* scores, top_detail::Best* out, int base) {
    using topk_detail::Best;
    using topk_detail::tile;
    using topk_detail::keep;
    int wave=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    Best items[tile/64];
    bool special=false;
#pragma unroll
    for (int j=0;j<tile/64;++j) {
        int i=wave*tile+j*64+lane;
        items[j]={scores[i],base+i};
        unsigned bits=__float_as_uint(items[j].score)&0x7fffffffu;
        special|=bits>=0x7f800000u || (bits && bits<0x00800000u);
    }
    if (__any(special)) {
        if (!lane) out[wave*keep].id=-1;
        return;
    }
#pragma unroll
    for (int r=0;r<keep;++r) {
        Best best=items[0];
#pragma unroll
        for (int j=1;j<tile/64;++j) best=top_detail::better(best,items[j]);
        best=top_detail::fold(best);
        if (!lane) out[wave*keep+r]=best;
#pragma unroll
        for (int j=0;j<tile/64;++j)
            if (items[j].id==best.id) items[j].score=-__builtin_inff();
    }
}

// One read-only quarter of output.weight per GPU. Only 12 KiB of input and
// one candidate per device cross PCIe on the greedy path. The row reduction
// stays local: neither the arithmetic nor the finite/tie policy changes.
// A single owner alternates draft and target; no subsequent prediction may
// start until the target score has been consumed or snapshotted.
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
    }
    ~SplitHead() {
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(part[d].stream);
        }
        (void)hipHostFree(pinned);
    }
    static constexpr int count=rows/topk_detail::tile*topk_detail::keep;
    static_assert(rows%(4*topk_detail::tile)==0);
    const top_detail::Best* candidates=nullptr; // borrowed until the next draw/projection

    int project(const float* hidden, hipStream_t source) {
        // Called with source device selected; do not touch stage scratch.
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        return project_host(pinned);
    }
    int project_host(const float* hidden, top_detail::Best* host=nullptr) {
        candidates=nullptr;
        // Start all four long reads before queuing any reductions or receipts.
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            HIP_OK(hipMemcpyAsync(p.input,hidden,width*4,hipMemcpyHostToDevice,p.stream));
            q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
        }
        if (host) {
            for (int d=0;d<4;++d) {
                HIP_OK(hipSetDevice(d));
                auto& p=part[d];
                auto* out=p.picks+rows/256+1;
                target_candidates<<<rows/(4*topk_detail::tile),256,0,p.stream>>>(p.scores,out,d*rows);
                HIP_OK(hipGetLastError());
                HIP_OK(hipMemcpyAsync(host+d*count,out,count*sizeof(*host),hipMemcpyDeviceToHost,p.stream));
            }
            bool special=false;
            int winner=0;
            for (int d=0;d<4;++d) {
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipStreamSynchronize(part[d].stream));
                best[d]={-__builtin_inff(),-1};
                for (int i=0;i<count;i+=topk_detail::keep) {
                    const auto& x=host[d*count+i];
                    if (x.id<0) { special=true; break; }
                    // Tiles and shards are in ascending vocabulary order.
                    if (x.score>best[d].score) best[d]={x.score,x.id-d*rows};
                }
                if (best[d].score>best[winner].score) winner=d;
            }
            if (!special) {
                candidates=host;
                return winner*rows+best[winner].id;
            }
        }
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
    int draw_candidates(int winner, std::vector<float>& scores, double temp, double p, int k,
                        uint64_t seed, double min_p) const {
        const double peak=best[winner/rows].score;
        const double floor=min_p>0 ? std::log(min_p) : -__builtin_inf();
        auto excluded=[&](float x){return (double(x)-peak)/temp<floor;};
        std::vector<int> order;
        order.reserve(4*count);
        float bound=-__builtin_inff();
        for (int i=0;i<4*count;i+=topk_detail::keep) {
            // A whole sorted tile can fail min-p. Don't scatter its scores
            // into the host mirror or put its IDs through partial_sort.
            if (excluded(candidates[i].score)) continue;
            for (int j=0;j<topk_detail::keep;++j) {
                auto x=candidates[i+j];
                scores[x.id]=x.score;
                order.push_back(x.id);
            }
            bound=std::max(bound,candidates[i+topk_detail::keep-1].score);
        }
        // If every omitted row strictly fails the very same min-p test,
        // rank k itself need not be certified. Otherwise keep the original
        // strict rank check (or request dense replay for too few rows).
        if (excluded(bound)) {
            bound=-__builtin_inff();
            k=std::min(k,int(order.size()));
        } else if (int(order.size())<k) return -1;
        return sample_cpu(scores,temp,p,k,seed,min_p,std::move(order),bound);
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
