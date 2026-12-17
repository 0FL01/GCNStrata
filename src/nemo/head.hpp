#pragma once

// One read-only quarter of output.weight per GPU. Only 12 KiB of input and
// one candidate per device cross PCIe on the greedy path. The row reduction
// stays local: neither the arithmetic nor the finite/tie policy changes.
// A single owner alternates draft and target; no subsequent prediction may
// start until the target score has been consumed or snapshotted.
struct SplitHead {
    static constexpr int rows=vocab/4;
    struct Part {
        hipStream_t stream{};
        void* w=nullptr;
        float *input=nullptr,*scores=nullptr;
        top_detail::Best* picks=nullptr;
    } part[4],draft;
    static constexpr int draft_device=1;
    int draft_rows=0;
    float* draft_input=nullptr;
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
            repack_plane(p.w,bytes);
            p.input=pool.alloc(width);
            p.scores=pool.alloc(rows);
            p.picks=static_cast<top_detail::Best*>(pool.reserve(topk_detail::scratch_bytes(rows)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        // Only Lookahead may use this prefix. GPU 1's target shard starts
        // at ID 65536; repack from raw ID 0 with scales after exactly K rows.
        const char* k=use_mtp ? std::getenv("NEMO_DRAFT_K") : nullptr;
        if (k) {
            const std::string mode(k);
            if (mode=="16") draft_rows=16384;
            else if (mode=="32") draft_rows=32768;
            else if (mode=="64") draft_rows=65536;
        }
        if (draft_rows) {
            stages[draft_device]->select();
            auto& pool=stages[draft_device]->global;
            const size_t n=size_t(draft_rows)*width/32*sizeof(QBlock);
            draft.w=pool.reserve(n);
            HIP_OK(hipMemcpy(draft.w,raw,n,hipMemcpyHostToDevice));
            repack_plane(draft.w,n);
            draft.input=pool.alloc(width);
            draft.scores=pool.alloc(draft_rows);
            draft.picks=static_cast<top_detail::Best*>(pool.reserve((draft_rows/256+1)*sizeof(*draft.picks)));
            HIP_OK(hipStreamCreateWithFlags(&draft.stream,hipStreamNonBlocking));
            std::cerr<<"draft_head_gpu="<<draft_device<<" rows="<<draft_rows<<'\n';
        }
        const size_t host_bytes=width*4+4*sizeof(*best);
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),host_bytes+(draft_rows?width*4:0),hipHostMallocPortable));
        if (draft_rows) draft_input=pinned+host_bytes/sizeof(float);
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
    }
    ~SplitHead() {
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(part[d].stream);
        }
        if (draft.stream) {
            (void)hipSetDevice(draft_device);
            (void)hipStreamDestroy(draft.stream);
        }
        (void)hipHostFree(pinned);
    }
    int propose(const float* hidden, hipStream_t source) {
        if (!draft_rows) return project(hidden,source);
        HIP_OK(hipMemcpyAsync(draft_input,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        HIP_OK(hipSetDevice(draft_device));
        auto& p=draft;
        HIP_OK(hipMemcpyAsync(p.input,draft_input,width*4,hipMemcpyHostToDevice,p.stream));
        q8_plane(p.w,p.input,p.scores,width,draft_rows,p.stream);
        HIP_OK(hipGetLastError());
        if (draft_rows==16384) return top_detail::argmax<16384>(p.scores,p.picks,p.stream);
        if (draft_rows==32768) return top_detail::argmax<32768>(p.scores,p.picks,p.stream);
        return top_detail::argmax<65536>(p.scores,p.picks,p.stream);
    }
    int project(const float* hidden, hipStream_t source) {
        // Called with source device selected; do not touch stage scratch.
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            HIP_OK(hipMemcpyAsync(p.input,pinned,width*4,hipMemcpyHostToDevice,p.stream));
            q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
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
