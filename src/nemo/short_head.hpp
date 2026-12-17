#pragma once

// Lab only. Private Q8 planes on the MTP owner. No target shard, target
// scratch, head handoff or extra stream. The host map indexes only this
// request; every successful P (even complete reuse) replaces the entire tail.
struct ShortHead {
    static constexpr int tail=1024, blocks=width/32, scales=2*blocks;
    static constexpr size_t staging=tail*blocks*sizeof(QBlock);
    const int rows, fixed;
    const QBlock* raw;
    std::vector<int> base, ids, slot;
    int ring=-1, cursor=-1;
    unsigned char *weights, *host=nullptr;
    float* scores;
    top_detail::Best *picks, *parts;

    ShortHead(Layer& layer,int count,hipStream_t stream): rows(count),fixed(rows-tail),
        raw(static_cast<const QBlock*>(layer.model.data("output.weight"))),
        base(layer.model.draft_base(rows)),ids(base),slot(vocab,-1) {
        weights=static_cast<unsigned char*>(layer.reserve(size_t(rows)*blocks*sizeof(QBlock)));
        scores=layer.alloc(rows);
        size_t bytes=rows/256*sizeof(*parts);
        picks=static_cast<top_detail::Best*>(layer.reserve(bytes));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),staging+bytes,hipHostMallocPortable));
        parts=reinterpret_cast<top_detail::Best*>(host+staging);
        for (int i=0;i<fixed;++i) slot[ids[i]]=i;
        for (int i=0;i<fixed;i+=tail) {
            upload(i,tail,stream);
            HIP_OK(hipStreamSynchronize(stream));
        }
        std::cerr<<"mtp_short_rows="<<rows<<" adaptive="<<tail<<'\n';
    }
    ~ShortHead() { (void)hipHostFree(host); }

    // Host staging is reused only after the previous append/predict joins.
    // Match q8_plane exactly: Q bytes for ALL rows, then original half bits.
    void upload(int first,int n,hipStream_t stream) {
        auto* d=host+n*width;
        for (int i=0;i<n;++i) {
            auto* src=raw+size_t(ids[first+i])*blocks;
            for (int j=0;j<blocks;++j) {
                std::memcpy(host+i*width+j*32,src[j].q,32);
                std::memcpy(d+i*scales+j*2,&src[j].d,2);
            }
        }
        HIP_OK(hipMemcpyAsync(weights+first*width,host,n*width,hipMemcpyHostToDevice,stream));
        HIP_OK(hipMemcpyAsync(weights+rows*width+first*scales,d,n*scales,hipMemcpyHostToDevice,stream));
    }
    void clear() {
        for (int i=fixed;i<rows;++i) {
            slot[ids[i]]=-1;
            ids[i]=base[i];
        }
        ring=cursor=-1;
    }
    void prompt(const std::vector<int>& tokens,hipStream_t stream) {
        clear();
        // Descending last occurrence, then pin up to half the tail by
        // frequency. Ties prefer recency. No dependence on prefill chunks.
        std::vector<int> freq(vocab),recent;
        for (auto i=tokens.rbegin();i!=tokens.rend();++i)
            if (slot[*i]<0 && !freq[*i]++) recent.push_back(*i);
        auto hot=recent;
        int keep=std::min(int(hot.size()),tail/2);
        std::stable_sort(hot.begin(),hot.end(),[&](int a,int b){return freq[a]>freq[b];});
        auto put=[&](int i,int id) { ids[i]=id; slot[id]=i; };
        for (int i=0;i<keep;++i) put(fixed+i,hot[i]);
        // Fill backwards so the oldest unpinned row is evicted first.
        int end=rows;
        for (int id:recent) {
            if (slot[id]<0) put(--end,id);
            if (end==fixed+keep) break;
        }
        // Spare rows extend the ASCII base until displaced by sampled IDs.
        ring=cursor=fixed+keep;
        for (int i=fixed;end>ring;++i) if (slot[base[i]]<0) put(--end,base[i]);
        upload(fixed,tail,stream);
        HIP_OK(hipStreamSynchronize(stream));
    }
    // Only the actual sampled token, never a speculative proposal. Hits
    // cost a lookup; a new ID queues 3264 bytes on the same MTP stream.
    void sampled(int id,hipStream_t stream) {
        if (cursor<0) throw std::runtime_error("short head without prompt");
        if (slot[id]>=0) return;
        slot[ids[cursor]]=-1;
        ids[cursor]=id;
        slot[id]=cursor;
        upload(cursor,1,stream);
        if (++cursor==rows) cursor=ring;
    }
    int project(const float* hidden,hipStream_t stream) {
        q8_plane(weights,hidden,scores,width,rows,stream);
        HIP_OK(hipGetLastError());
        top_detail::reduce<<<rows/1024,256,0,stream>>>(scores,picks);
        HIP_OK(hipGetLastError());
        // 16..64 candidates. Avoid another dispatch and finish<Size>'s
        // 64-lane minimum. Draft ties prefer earlier packed slots.
        HIP_OK(hipMemcpyAsync(parts,picks,rows/256*sizeof(*parts),hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        auto best=parts[0];
        for (int i=0;i<rows/256;++i) {
            auto p=parts[i];
            if (p.id<0 || p.id>=rows) throw std::runtime_error("invalid short head scores");
            if (p.score>best.score || (p.score==best.score && p.id<best.id)) best=p;
        }
        return ids[best.id];
    }
};
