#pragma once
// Included inside namespace nemo after runtime/session.hpp. The caller serializes
// all draft work and binds the lane's visual map before append.
struct SwarmMtp {
    static constexpr size_t kv=dsa_detail::kv_stride, ix=dsa_detail::index_stride;
    Lookahead& draft;
    const int capacity;
    std::vector<float,PinnedAlloc<float>> host;
    float* tile=nullptr;
    int rows=0;

    explicit SwarmMtp(Session& s):
        draft(s.draft && !trace ? *s.draft : throw std::runtime_error("swarm requires non-trace MTP")),
        capacity(s.ctx-1) {
        draft.owner.select();
        host.resize(capacity*(kv+ix));
        HIP_OK(hipMalloc(&tile,tile_rows*(kv+ix)*sizeof(float)));
    }
    SwarmMtp(const SwarmMtp&)=delete;
    SwarmMtp& operator=(const SwarmMtp&)=delete;
    ~SwarmMtp() {
        (void)hipSetDevice(draft.owner.device);
        (void)hipFree(tile);
    }

    // Row pos pairs hidden[pos] with token pos+1. As in Lookahead::append,
    // only the visual overlay needs the absolute position: neither append
    // kernel reads history or applies RoPE. Point a non-owning graph copy at
    // row zero of our tile, leaving even the live lane's pointers untouched.
    void append(const float* hidden,const int* ids,int pos,int n) {
        if (pos!=rows || n<0 || n>tile_rows || n>capacity-pos)
            throw std::runtime_error("invalid swarm MTP append");
        if (!n) return;
        static_assert(std::is_trivially_copyable_v<MTP>);
        auto view=draft.mtp;
        view.dsa.cache=tile;
        view.dsa.index=tile+tile_rows*kv;
        auto stream=draft.stream;
        draft.prepare(hidden,ids,n,stream);
        draft.owner.visual.overlay(draft.e,pos+1,n,1,stream);
        view.append_batch(draft.h,draft.e,0,n,stream);
        HIP_OK(hipGetLastError());
        transfer(view.dsa,pos,n,false);
        rows+=n;
    }

    // Explicit C1 handoff replaces the resident prefix. Save lane zero with
    // download first if it will be needed again. No uncommitted tail bytes.
    void upload(int tokens) {
        int n=coverage(tokens);
        if (n>rows) throw std::runtime_error("incomplete swarm MTP prefix");
        transfer(draft.mtp.dsa,0,n,true);
    }
    void download(int tokens) {
        int n=coverage(tokens);
        transfer(draft.mtp.dsa,0,n,false);
        rows=n;
    }
private:
    int coverage(int tokens) const {
        if (tokens<0 || tokens>capacity+1) throw std::runtime_error("invalid swarm MTP length");
        return tokens ? tokens-1 : 0;
    }
    void transfer(const DSA& device,int pos,int n,bool upload) {
        if (!n) return;
        draft.owner.select();
        auto copy=[&](float* gpu,float* ram,size_t stride) {
            ram+=pos*stride;
            HIP_OK(hipMemcpyAsync(upload?gpu:ram,upload?ram:gpu,n*stride*sizeof(float),
                                  upload?hipMemcpyHostToDevice:hipMemcpyDeviceToHost,draft.stream));
        };
        copy(device.cache,host.data(),kv);
        copy(device.index,host.data()+capacity*kv,ix);
        HIP_OK(hipStreamSynchronize(draft.stream));
    }
};
