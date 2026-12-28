// The draft device owns the complete MTP layer and the append-only MTP KV.
// DraftHead has its own streams and scores. Only the tracer hands a row to
// the unsplit GPU 3 head and copies the full logits back to the host.
__global__ void unpack_rows(const QBlock* packed, float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=__half2float(packed[i/32].d)*packed[i/32].q[i%32];
}
struct Lookahead {
    Stage &owner, &last;
    DraftHead* draft_head;
    float *head_input;
    std::array<float,width> handoff;
    hipStream_t projection{};
    Layer layer;
    MTP mtp;
    const QBlock* table;
    static constexpr int blocks=width/32;
    std::vector<QBlock> rows;
    QBlock* encoded;
    float *h,*e,*logits;
    std::vector<float> scores;
    q8i::BatchStream batch_stream;
    hipStream_t stream{};
    uint64_t attempts=0,accepted=0;
    int hits=0;
    unsigned links=0; // host staging row of the next chain
    Lookahead(Model& model,int ctx,Stage& stage,Stage& tail,DraftHead* head):
        owner(stage),last(tail),draft_head(head),layer(model,"mtp.",ctx,stage.scratch),
        mtp(layer),
        table(static_cast<const QBlock*>(model.data("token_embd.weight"))),
        rows(tile_rows*blocks) {
        // The MI50 target and draft gather into distinct buffers from
        // the same read-only GGUF mapping. Lock only this tensor; the
        // Model mapping outlives all streams and munmap releases the lock.
        if (std::getenv("NEMO_LOCK_EMBED") && ::mlock(table,model.bytes("token_embd.weight")))
            throw std::runtime_error("Nemo: cannot lock MTP embedding table");
        encoded=static_cast<QBlock*>(layer.reserve(rows.size()*sizeof(QBlock)));
        h=layer.alloc(tile_rows*width); e=layer.alloc(tile_rows*width);
        stream=batch_stream.open();
        size_t free,total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"mtp_gpu="<<owner.device<<" free_mib="<<(free>>20)<<'\n';
        if (draft_head) return;
        last.select();
        scores.resize(vocab);
        head_input=last.global.alloc(width);
        logits=last.global.alloc(vocab);
        HIP_OK(hipStreamCreateWithFlags(&projection,hipStreamNonBlocking));
    }
    ~Lookahead() {
        (void)hipSetDevice(last.device);
        if (projection) (void)hipStreamDestroy(projection);
        (void)hipSetDevice(owner.device);
        std::cerr<<"mtp_verified="<<attempts<<" accepted="<<accepted<<'\n';
    }
    // Keep the accepted-hit count in saved state. Pipe3 drafts on every
    // eligible token, including immediately after a miss.
    void reset_policy() { hits=0; }
    void observe(bool hit) {
        ++attempts; accepted+=hit; hits+=hit;
    }
    // Steady C drafts first; a masked restart drafts after stage 0 published.
    // An unmasked restart overlaps stage 0 and must stay private. The stream
    // pair already overlaps; one more stream could share a hardware queue
    // with the first. Appends stay on the private stream: prefill overlaps.
    // Each step or step+chain ends in project(), which drains lead() before stage 0 runs.
    bool exclusive=false; // written only by the owner before launching the workers
    bool paired() const { return exclusive && !trace && draft_head && owner.fork && mi50_plan(); }
    hipStream_t lead() const { return paired() ? owner.stream : stream; }
    Fork* side() const { return paired() ? owner.fork.get() : nullptr; }
    void prepare(const float* hidden,const int* ids,int n,hipStream_t s) {
        owner.select();
        for (int i=0;i<n;++i) std::copy_n(table+size_t(ids[i])*blocks,blocks,rows.data()+i*blocks);
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),n*blocks*sizeof(QBlock),hipMemcpyHostToDevice,s));
        HIP_OK(hipMemcpyAsync(h,hidden,n*width*4,hipMemcpyHostToDevice,s));
        unpack_rows<<<n*width/256,256,0,s>>>(encoded,e);
    }
    int project(int pos,lexical::Pick mode=lexical::Pick::steady) {
        HIP_OK(hipGetLastError());
        if (draft_head) {
            int winner=draft_head->project(mtp.x,lead(),mode);
            owner.select();
            return winner;
        }
        HIP_OK(hipMemcpyAsync(handoff.data(),mtp.x,width*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        last.select();
        HIP_OK(hipMemcpyAsync(head_input,handoff.data(),width*4,hipMemcpyHostToDevice,projection));
        q8_plane(last.head,head_input,logits,width,vocab,projection);
        HIP_OK(hipGetLastError());
        dump(pos+1,"mtp",-1,logits,vocab,projection);
        HIP_OK(hipMemcpyAsync(scores.data(),logits,vocab*4,hipMemcpyDeviceToHost,projection));
        HIP_OK(hipStreamSynchronize(projection));
        owner.select();
        return -1;
    }
    void append(const float* hidden,const int* ids,int pos,int n) {
        if (owner.latent) {
            // Shifted MTP pair: previous target hidden + the same continuous
            // vector as the current target (never the cursor placeholder).
            if(n!=1 || !owner.visual.rows.empty()) throw std::logic_error("invalid latent draft row");
            owner.select();
            HIP_OK(hipMemcpyAsync(e,owner.latent,width*4,hipMemcpyHostToDevice,stream));
            HIP_OK(hipMemcpyAsync(h,hidden,width*4,hipMemcpyHostToDevice,stream));
        } else {
            prepare(hidden,ids,n,stream);
            owner.visual.overlay(e,pos+1,n,1,stream);
        }
        if (trace) {
            for (int i=0;i<n;++i) {
                mtp.step(h+i*width,e+i*width,pos+i,true,stream);
                project(pos+i);
            }
        } else mtp.append_batch(h,e,pos,n,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    // Pipelined drafting: step() on a target hidden, chain() on the MTP head
    // input itself (row pos pairs the estimated hidden[pos] with token pos+1),
    // pick() projects the last step. predict() = step() + pick().
    void step(const float* hidden,int id,int pos) {
        const auto s=lead();
        prepare(hidden,&id,1,s);
        mtp.step(h,e,pos,true,s,side());
    }
    void chain(int id,int pos) {
        const auto s=lead();
        owner.select();
        HIP_OK(hipMemcpyAsync(h,mtp.x,width*4,hipMemcpyDeviceToDevice,s));
        // A step can feed several chains without an intervening host fence.
        // Keep each source row intact until the final pick drains them all.
        static_assert(tile_rows > 4);
        auto* second=rows.data()+blocks*(1+links++%4);
        std::copy_n(table+size_t(id)*blocks,blocks,second);
        HIP_OK(hipMemcpyAsync(encoded,second,blocks*sizeof(QBlock),hipMemcpyHostToDevice,s));
        unpack_rows<<<width/256,256,0,s>>>(encoded,e);
        mtp.step(h,e,pos,true,s,side());
    }
    int pick(int pos,lexical::Pick mode=lexical::Pick::steady) {
        int winner=project(pos,mode);
        if (draft_head) return winner;
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite draft logits");
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
    int predict(const float* hidden,int id,int pos,lexical::Pick mode) {
        step(hidden,id,pos);
        return pick(pos,mode);
    }
};
