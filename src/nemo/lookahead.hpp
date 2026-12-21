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
    hipStream_t stream{};
    uint64_t attempts=0,accepted=0;
    int hits=0;
    Lookahead(Model& model,int ctx,Stage& stage,Stage& tail,DraftHead* head):
        owner(stage),last(tail),draft_head(head),layer(model,"mtp.",ctx,stage.scratch),
        mtp(layer),
        table(static_cast<const QBlock*>(model.data("token_embd.weight"))),
        rows(tile_rows*blocks) {
        // Unlike the device-resident target, the draft gathers one GGUF
        // embedding per input ID on the host. Lock only this tensor; the
        // Model mapping outlives all streams and munmap releases the lock.
        if (std::getenv("NEMO_LOCK_EMBED") && ::mlock(table,model.bytes("token_embd.weight")))
            throw std::runtime_error("Nemo: cannot lock MTP embedding table");
        encoded=static_cast<QBlock*>(layer.reserve(rows.size()*sizeof(QBlock)));
        h=layer.alloc(tile_rows*width); e=layer.alloc(tile_rows*width);
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        q8i::workspace(stream);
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
        (void)hipStreamDestroy(stream);
        std::cerr<<"mtp_verified="<<attempts<<" accepted="<<accepted<<'\n';
    }
    // Keep the accepted-hit count in saved state. Pipe3 drafts on every
    // eligible token, including immediately after a miss.
    void reset_policy() { hits=0; }
    void observe(bool hit) {
        ++attempts; accepted+=hit; hits+=hit;
    }
    void prepare(const float* hidden,const int* ids,int n) {
        owner.select();
        for (int i=0;i<n;++i) std::copy_n(table+size_t(ids[i])*blocks,blocks,rows.data()+i*blocks);
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),n*blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        HIP_OK(hipMemcpyAsync(h,hidden,n*width*4,hipMemcpyHostToDevice,stream));
        unpack_rows<<<n*width/256,256,0,stream>>>(encoded,e);
    }
    int project(int pos) {
        HIP_OK(hipGetLastError());
        if (draft_head) {
            int winner=draft_head->project(mtp.x,stream);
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
        prepare(hidden,ids,n);
        owner.visual.overlay(e,pos+1,n,1,stream);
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
        prepare(hidden,&id,1);
        mtp.step(h,e,pos,true,stream);
    }
    void chain(int id,int pos) {
        owner.select();
        HIP_OK(hipMemcpyAsync(h,mtp.x,width*4,hipMemcpyDeviceToDevice,stream));
        std::copy_n(table+size_t(id)*blocks,blocks,rows.data());
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        unpack_rows<<<width/256,256,0,stream>>>(encoded,e);
        mtp.step(h,e,pos,true,stream);
    }
    int pick(int pos) {
        int winner=project(pos);
        if (draft_head) return winner;
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite draft logits");
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
    // At publication all Pipe3 workers have joined. Row pos is exactly
    // one past the committed pairs; it can contain a chained proposal.
    // Preserve both arrays, even that speculative row, on the MTP stream.
    // No continuation consumes mtp.x without first running a fresh step.
    float* saved_row=nullptr;
    Forecast forecast(const float* hidden,int close,int pos) {
        using namespace dsa_detail;
        owner.select();
        if(!saved_row) saved_row=layer.alloc(kv_stride+index_stride);
        auto& d=mtp.dsa;
        float* kv=d.cache+pos*kv_stride;
        float* index=d.index+pos*index_stride;
        auto copy=[&](float* dst,const float* src,int n) {
            HIP_OK(hipMemcpyAsync(dst,src,n*sizeof(float),hipMemcpyDeviceToDevice,stream));
        };
        copy(saved_row,kv,kv_stride);
        copy(saved_row+kv_stride,index,index_stride);
        step(hidden,close,pos);
        copy(kv,saved_row,kv_stride);
        copy(index,saved_row+kv_stride,index_stride);
        HIP_OK(hipGetLastError());
        Forecast result{};
        result.id=draft_head->project(mtp.x,stream,&result.gap); // fences restoration
        return result;
    }
    int predict(const float* hidden,int id,int pos) {
        step(hidden,id,pos);
        return pick(pos);
    }
};
