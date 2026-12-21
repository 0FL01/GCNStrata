#pragma once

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
        draw_detail::Tile* tiles=nullptr;
    } part[4];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // Lab: NEMO_CERTIFIED_DRAW=1. next_base predicts the next unrestricted
    // temperature; draw.base describes the summary of the live projection.
    const bool certified=[] {
        const char* p=std::getenv("NEMO_CERTIFIED_DRAW");
        return p && std::string_view(p)=="1";
    }();
    double next_base=0;
    draw_detail::Tile* tile_host=nullptr;
    draw_detail::Draw draw;
    int certified_id(double temp, uint64_t seed) {
        if (!draw.base) return -1;
        const int id=draw.pick(tile_host,temp,sampling_detail::uniform(seed));
        if (id>=0 || draw.block<0) return id;
        float peak=-__builtin_inff();
        for (int i=0;i<draw_detail::tiles;++i) peak=std::max(peak,tile_host[i].score);
        const int one=cdf_detail::settle(shards(),draw.block,nullptr,peak,temp,draw.target,draw.slack);
        if (one>=0) ++draw.one_pass;
        return one;
    }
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
            if (certified) p.tiles=static_cast<draw_detail::Tile*>(pool.reserve(rows/draw_detail::tile*sizeof(draw_detail::Tile)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        if (certified) HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&tile_host),draw_detail::tiles*sizeof(draw_detail::Tile),hipHostMallocPortable));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),width*4+4*sizeof(*best),hipHostMallocPortable));
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
    }
    ~SplitHead() {
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(part[d].stream);
        }
        (void)hipHostFree(pinned);
        if (tile_host) (void)hipHostFree(tile_host);
    }
    static constexpr int count=rows/topk_detail::tile*topk_detail::keep;
    static_assert(rows%(4*topk_detail::tile)==0);
    bool ranked=false; // the current projection also populated the shared host shortlist

    // D12 only. Borrow pinned refinement space beyond the live shortlist.
    // Cache the scalar, never the scratch: sampling can reuse it immediately.
    top_detail::Best* margin_host=nullptr;
    double margin=-1;
    template<int K> int measure(top_detail::Best* host) {
        static_assert(K>=2 && K<=topk_detail::keep);
        constexpr int tiles=rows/topk_detail::tile, stride=tiles*(K+1);
        static_assert((topk_detail::candidates+4*stride)*sizeof(top_detail::Best)<=topk_detail::host_bytes);
        topk_detail::collect<K,true>(shards(),margin_host);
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
        // Every path below synchronizes all four streams before returning.
        draw.base=certified ? next_base : 0;
        if (draw.base) for (int d=0;d<4;++d) {
            constexpr int n=rows/draw_detail::tile;
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            draw_detail::summarize<<<n/4,256,0,p.stream>>>(p.scores,p.tiles,d*rows,draw.base);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(tile_host+d*n,p.tiles,n*sizeof(draw_detail::Tile),hipMemcpyDeviceToHost,p.stream));
        }
        // A contiguous draw tile already carries its first maximum. Reuse
        // that receipt instead of another reduction, finish and DMA per GPU.
        // As with the top-k path, finish *every* stream before reporting a
        // bad projection. Leave the adaptive margin reduction unchanged.
        if (draw.base && !margin_host && !host) {
            for (int d=0;d<4;++d) {
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipStreamSynchronize(part[d].stream));
            }
            int winner=0;
            constexpr int n=rows/draw_detail::tile;
            for (int d=0;d<4;++d) {
                top_detail::Best local{-__builtin_inff(),-1};
                for (int i=0;i<n;++i) {
                    const auto& t=tile_host[d*n+i];
                    if (t.id/draw_detail::tile!=d*n+i || t.id<0 || !std::isfinite(t.score))
                        throw std::runtime_error("invalid draw summary");
                    if (t.score>local.score) local={t.score,t.id-d*rows};
                }
                best[d]=local;
                if (local.score>best[winner].score) winner=d;
            }
            return winner*rows+best[winner].id;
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
};
