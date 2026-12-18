#pragma once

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
    bool ranked=false; // the current projection also populated the shared host shortlist

    int project(const float* hidden, hipStream_t source) {
        // Called with source device selected; do not touch stage scratch.
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        return project_host(pinned);
    }
    int project_host(const float* hidden, top_detail::Best* host=nullptr) {
        ranked=false;
        // Start all four long reads before queuing any reductions or receipts.
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            HIP_OK(hipMemcpyAsync(p.input,hidden,width*4,hipMemcpyHostToDevice,p.stream));
            q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
        }
        if (host) {
            // On a special value retry via the ordinary finite-checking
            // reduction; subnormals will take the dense path at draw time.
            topk_detail::collect(shards(),host);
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
            if (!special) {
                ranked=true;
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

// Draft-only greedy projection over GPUs 0, 1 and 3: in a hit cycle GPU 2 runs
// the target's stage while the draft predicts. Exact Q8 rows and the same
// earliest-ID tie rule as SplitHead, so the proposal is unchanged.
struct DraftHead {
    static constexpr int parts=3;
    static constexpr int device[parts]={0,1,3};
    static constexpr int first[parts]={0,81920,163840};
    static constexpr int count[parts]={81920,81920,98304};
    static_assert(first[2]+count[2]==vocab && count[0]%16384==0 && count[2]%16384==0);
    struct Part {
        hipStream_t stream{};
        void* w=nullptr;
        float *input=nullptr,*scores=nullptr;
        top_detail::Best* picks=nullptr;
    } part[parts];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    DraftHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages) {
        constexpr size_t row=width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=size_t(vocab)*row) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        for (int i=0;i<parts;++i) {
            auto& stage=*stages[device[i]];
            stage.select();
            auto& p=part[i];
            const size_t bytes=size_t(count[i])*row;
            p.w=stage.global.reserve(bytes);
            HIP_OK(hipMemcpy(p.w,raw+size_t(first[i])*row,bytes,hipMemcpyHostToDevice));
            repack_plane(p.w,bytes,width,count[i]);
            p.input=stage.global.alloc(width);
            p.scores=stage.global.alloc(count[i]);
            p.picks=static_cast<top_detail::Best*>(stage.global.reserve((count[i]/256+1)*sizeof(top_detail::Best)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),width*4+parts*sizeof(*best),hipHostMallocPortable));
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
    }
    ~DraftHead() {
        for (int i=0;i<parts;++i) {
            (void)hipSetDevice(device[i]);
            (void)hipStreamDestroy(part[i].stream);
        }
        (void)hipHostFree(pinned);
    }
    int project(const float* hidden, hipStream_t source) {
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        for (int i=0;i<parts;++i) {
            HIP_OK(hipSetDevice(device[i]));
            auto& p=part[i];
            HIP_OK(hipMemcpyAsync(p.input,pinned,width*4,hipMemcpyHostToDevice,p.stream));
            q8_plane(p.w,p.input,p.scores,width,count[i],p.stream);
            top_detail::reduce<<<count[i]/1024,256,0,p.stream>>>(p.scores,p.picks);
            auto* result=p.picks+count[i]/256;
            if (count[i]==81920) top_detail::finish<81920><<<1,64,0,p.stream>>>(p.picks,result);
            else top_detail::finish<98304><<<1,64,0,p.stream>>>(p.picks,result);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(best+i,result,sizeof(*best),hipMemcpyDeviceToHost,p.stream));
        }
        int winner=0;
        for (int i=0;i<parts;++i) {
            HIP_OK(hipSetDevice(device[i]));
            HIP_OK(hipStreamSynchronize(part[i].stream));
            if (best[i].id<0 || best[i].id>=count[i]) throw std::runtime_error("invalid draft scores");
            if (best[i].score>best[winner].score) winner=i;
        }
        return first[winner]+best[winner].id;
    }
};
