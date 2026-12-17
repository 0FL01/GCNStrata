// GPU 2 owns the complete MTP layer, a replica of the Q8 vocabulary head
// and the append-only MTP KV. Its stage scratch is borrowed during *prefill*
// only. Single-token draft uses private buffers on an independent stream.
__global__ void unpack_rows(const QBlock* packed, float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=__half2float(packed[i/32].d)*packed[i/32].q[i%32];
}
struct Lookahead {
    Stage& owner;
    Layer layer;
    MTP mtp;
    const QBlock* table;
    static constexpr int blocks=width/32;
    std::vector<QBlock> rows;
    QBlock* encoded;
    float *h,*e,*logits,*dot_buf=nullptr;
    std::vector<float> scores;
    hipStream_t stream{};
    int attempts=0,accepted=0,window=0,hits=0,cooldown=0;
    Lookahead(Model& model,int ctx,Stage& stage):owner(stage),layer(model,"mtp.",ctx,stage.scratch),
        mtp(layer,stage.global.get("output.weight")),
        table(static_cast<const QBlock*>(model.data("token_embd.weight"))),
        rows(tile_rows*blocks),scores(vocab) {
        if (use_dot) dot_buf=layer.alloc(2000000);
        encoded=static_cast<QBlock*>(layer.reserve(rows.size()*sizeof(QBlock)));
        h=layer.alloc(tile_rows*width); e=layer.alloc(tile_rows*width); logits=layer.alloc(vocab);
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        size_t free,total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"mtp_gpu=2 free_mib="<<(free>>20)<<'\n';
    }
    ~Lookahead() {
        (void)hipSetDevice(owner.device);
        (void)hipStreamDestroy(stream);
        std::cerr<<"mtp_verified="<<attempts<<" accepted="<<accepted<<'\n';
    }
    void observe(bool hit) {
        ++attempts; accepted+=hit; hits+=hit;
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
        dot_tmp=dot_buf;
        for (int i=0;i<n;++i) std::copy_n(table+size_t(ids[i])*blocks,blocks,rows.data()+i*blocks);
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),n*blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        HIP_OK(hipMemcpyAsync(h,hidden,n*width*4,hipMemcpyHostToDevice,stream));
        unpack_rows<<<n*width/256,256,0,stream>>>(encoded,e);
    }
    void append(const float* hidden,const int* ids,int pos,int n) {
        prepare(hidden,ids,n);
        if (trace) {
            for (int i=0;i<n;++i) {
                mtp.step(h+i*width,e+i*width,pos+i,logits,stream);
                dump(pos+i+1,"mtp",-1,logits,vocab,stream);
            }
        } else mtp.append_batch(h,e,pos,n,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    int predict(const float* hidden,int id,int pos) {
        prepare(hidden,&id,1);
        mtp.step(h,e,pos,logits,stream);
        dump(pos+1,"mtp",-1,logits,vocab,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(scores.data(),logits,vocab*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
};
