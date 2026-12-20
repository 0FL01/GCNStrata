// The draft device owns the complete MTP layer and the append-only MTP KV.
// Share GPU 3's read-only head. Dedicated input/output storage and a
// separate stream allow the target to reach GPU 3 before prediction ends.
// Its stage scratch is borrowed during *prefill*
// only. Single-token draft uses private buffers on an independent stream.
__global__ void unpack_rows(const QBlock* packed, float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=__half2float(packed[i/32].d)*packed[i/32].q[i%32];
}

// D8 C lab: low-rank residual correction of the chained MTP input,
// h = x + c + ((x - mu) Vt^T) M, loaded from NEMO_MTPC_W (rank NEMO_MTPC_R).
__global__ void mtpc_down(const float* x,const float* mu,const float* vt,float* z,int w) {
    const int r=blockIdx.x; float acc=0;
    for (int i=threadIdx.x;i<w;i+=blockDim.x) acc+=(x[i]-mu[i])*vt[size_t(r)*w+i];
    __shared__ float red[256]; red[threadIdx.x]=acc; __syncthreads();
    for (int o=128;o>0;o>>=1) { if (threadIdx.x<o) red[threadIdx.x]+=red[threadIdx.x+o]; __syncthreads(); }
    if (!threadIdx.x) z[r]=red[0];
}
__global__ void mtpc_up(const float* x,const float* z,const float* m,const float* c,float* h,int w,int rank) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x; if (i>=w) return;
    float acc=x[i]+c[i];
    for (int r=0;r<rank;++r) acc+=z[r]*m[size_t(r)*w+i];
    h[i]=acc;
}
struct Lookahead {
    Stage &owner, &last;
    SplitHead* split;
    DraftHead* draft_head;
    top_detail::Best* top_buffer=nullptr;
    int winner=-1;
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
    int window=0,hits=0,cooldown=0;
    Lookahead(Model& model,int ctx,Stage& stage,Stage& tail,SplitHead* head,DraftHead* own=nullptr):owner(stage),last(tail),split(head),draft_head(own),layer(model,"mtp.",ctx,stage.scratch),
        mtp(layer),
        table(static_cast<const QBlock*>(model.data("token_embd.weight"))),
        rows(tile_rows*blocks),scores(vocab) {
        // Unlike the device-resident target, the draft gathers one GGUF
        // embedding per input ID on the host. Lock only this tensor; the
        // Model mapping outlives all streams and munmap releases the lock.
        if (std::getenv("NEMO_LOCK_EMBED") && ::mlock(table,model.bytes("token_embd.weight")))
            throw std::runtime_error("Nemo: cannot lock MTP embedding table");
        encoded=static_cast<QBlock*>(layer.reserve(rows.size()*sizeof(QBlock)));
        h=layer.alloc(tile_rows*width); e=layer.alloc(tile_rows*width);
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        if (q8i::enabled) q8i::workspace(stream);
        size_t free,total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"mtp_gpu="<<owner.device<<" free_mib="<<(free>>20)<<'\n';
        if (split) return;
        last.select();
        if (top_detail::enabled)
            top_buffer=static_cast<top_detail::Best*>(last.global.reserve((vocab/256+1)*sizeof(top_detail::Best)));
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
    void reset_policy() { window=hits=cooldown=0; }
    // Cooldown pauses drafting when the miss path costs more than plain
    // decode. With three tokens in flight a restart (~9.7 ms) is no dearer
    // than a non-speculative step (~10.3 ms): the session turns it off.
    bool backoff=true;
    void observe(bool hit) {
        ++attempts; accepted+=hit; hits+=hit;
        if (!backoff) return;
        if (++window==16) {
            if (hits<6) cooldown=64;
            hits=window=0;
        }
    }
    bool enabled() {
        if (!cooldown) return true;
        --cooldown;
        return false;
    }
    void prepare(const float* hidden,const int* ids,int n) {
        owner.select();
        for (int i=0;i<n;++i) std::copy_n(table+size_t(ids[i])*blocks,blocks,rows.data()+i*blocks);
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),n*blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        HIP_OK(hipMemcpyAsync(h,hidden,n*width*4,hipMemcpyHostToDevice,stream));
        unpack_rows<<<n*width/256,256,0,stream>>>(encoded,e);
    }
    void project(int pos) {
        HIP_OK(hipGetLastError());
        if (draft_head) {
            winner=draft_head->project(mtp.x,stream);
            owner.select();
            return;
        }
        if (split) {
            winner=split->project(mtp.x,stream);
            owner.select();
            return;
        }
        HIP_OK(hipMemcpyAsync(handoff.data(),mtp.x,width*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        last.select();
        HIP_OK(hipMemcpyAsync(head_input,handoff.data(),width*4,hipMemcpyHostToDevice,projection));
        q8(last.head,head_input,logits,width,vocab,projection);
        HIP_OK(hipGetLastError());
        dump(pos+1,"mtp",-1,logits,vocab,projection);
        if (!trace && top_buffer) winner=top_detail::argmax(logits,top_buffer,projection);
        else HIP_OK(hipMemcpyAsync(scores.data(),logits,vocab*4,hipMemcpyDeviceToHost,projection));
        HIP_OK(hipStreamSynchronize(projection));
        owner.select();
    }
    void append(const float* hidden,const int* ids,int pos,int n) {
        prepare(hidden,ids,n);
        if (trace) {
            for (int i=0;i<n;++i) {
                mtp.step(h+i*width,e+i*width,pos+i,true,stream);
                project(pos+i);
            }
        } else mtp.append_batch(h,e,pos,n,stream);
        if ((!mtpc_init || mtpc) && n<=8) for (int i=0;i<n;++i) {
            if (!mtpc_init) { mtpc_init=true; if (const char* f=std::getenv("NEMO_MTPC_DUMP")) mtpc=std::fopen(f,"wb"); mtpc_x.resize(width); }
            if (!mtpc) break;
            int head[3]={3,pos+i,ids[i]}; std::fwrite(head,4,3,mtpc);
            std::fwrite(hidden+size_t(i)*width,4,width,mtpc);
            static const std::vector<float> zero(width,0.f); std::fwrite(zero.data(),4,width,mtpc);
        }
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    // Pipelined drafting: step() on a target hidden, chain() on the MTP head
    // input itself (row pos pairs the estimated hidden[pos] with token pos+1),
    // pick() projects the last step. predict() = step() + pick().
    // D8 C lab dump: NEMO_MTPC_DUMP=file records (kind,pos,id,hidden,mtp.x)
    // for fresh steps (kind 0, hidden = target hidden[pos]) and chained steps
    // (kind 1, hidden unused) so mtp.x can be paired offline with the target
    // hidden of the next position. Diagnostic only.
    FILE* mtpc=nullptr; bool mtpc_init=false; std::vector<float> mtpc_x;
    void mtpc_dump(int kind,int pos,int id,const float* hidden) {
        if (!mtpc_init) { mtpc_init=true; if (const char* f=std::getenv("NEMO_MTPC_DUMP")) mtpc=std::fopen(f,"wb"); mtpc_x.resize(width); }
        if (!mtpc) return;
        HIP_OK(hipMemcpyAsync(mtpc_x.data(),mtp.x,width*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        int head[3]={kind,pos,id}; std::fwrite(head,4,3,mtpc);
        static const std::vector<float> zero(width,0.f);
        std::fwrite(hidden?hidden:zero.data(),4,width,mtpc); std::fwrite(mtpc_x.data(),4,width,mtpc);
    }
    void step(const float* hidden,int id,int pos) {
        prepare(hidden,&id,1);
        mtp.step(h,e,pos,true,stream);
        mtpc_dump(0,pos,id,hidden);
    }
    float *mtpc_w=nullptr,*mtpc_z=nullptr; int mtpc_rank=0; bool mtpc_loaded=false;
    void mtpc_load() {
        mtpc_loaded=true; const char* f=std::getenv("NEMO_MTPC_W"); if (!f) return;
        mtpc_rank=std::atoi(std::getenv("NEMO_MTPC_R")?std::getenv("NEMO_MTPC_R"):"64");
        std::vector<float> w(size_t(width)*(2+2*mtpc_rank));
        FILE* fp=std::fopen(f,"rb"); if (!fp || std::fread(w.data(),4,w.size(),fp)!=w.size()) throw std::runtime_error("bad NEMO_MTPC_W");
        std::fclose(fp);
        mtpc_w=static_cast<float*>(layer.reserve(w.size()*4)); mtpc_z=layer.alloc(mtpc_rank);
        HIP_OK(hipMemcpy(mtpc_w,w.data(),w.size()*4,hipMemcpyHostToDevice));
        std::fprintf(stderr,"mtpc rank=%d\n",mtpc_rank);
    }
    void chain(int id,int pos) {
        owner.select();
        if (!mtpc_loaded) mtpc_load();
        if (mtpc_w) {
            const float *mu=mtpc_w,*vt=mtpc_w+width,*m=vt+size_t(mtpc_rank)*width,*c=m+size_t(mtpc_rank)*width;
            mtpc_down<<<mtpc_rank,256,0,stream>>>(mtp.x,mu,vt,mtpc_z,width);
            mtpc_up<<<width/256,256,0,stream>>>(mtp.x,mtpc_z,m,c,h,width,mtpc_rank);
        } else
        HIP_OK(hipMemcpyAsync(h,mtp.x,width*4,hipMemcpyDeviceToDevice,stream));
        std::copy_n(table+size_t(id)*blocks,blocks,rows.data());
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        unpack_rows<<<width/256,256,0,stream>>>(encoded,e);
        mtp.step(h,e,pos,true,stream);
        mtpc_dump(1,pos,id,nullptr);
    }
    int pick(int pos) {
        project(pos);
        if (split || draft_head || (!trace && top_buffer)) return winner;
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite draft logits");
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
    int predict(const float* hidden,int id,int pos) {
        prepare(hidden,&id,1);
        mtp.step(h,e,pos,true,stream);
        mtpc_dump(2,pos,id,hidden);
        project(pos);
        if (split || draft_head || (!trace && top_buffer)) return winner;
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite draft logits");
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
};
