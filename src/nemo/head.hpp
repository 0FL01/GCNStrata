#include "mini_c64.hpp"
#pragma once

namespace lex_detail {
// Optional overlapping target and lexical matrices. Score writes, not
// probabilities, are permuted back to canonical order before reduction.
using namespace plane_detail;
__global__ void __launch_bounds__(256) indexed(const Pair* q, const uint32_t* d,
        const Inputs* x, float* y, const uint16_t* order) {
    stream_four_rows<width/8,true>(q,d,x,y,blockIdx.x*16,order);
}
struct View {
    const Pair* q=nullptr;
    const uint32_t* scales=nullptr;
    const uint16_t* order=nullptr;
    void run(const float* x,float* y,int n,hipStream_t stream) const {
        auto* a=reinterpret_cast<const Inputs*>(x);
        if(order) indexed<<<n/16,256,0,stream>>>(q,scales,a,y,order);
        else streamed<width/8><<<n/16,256,0,stream>>>(q,scales,a,y);
    }
};
// One grid per hosting card. A CTA reads a single contiguous plane, not
// an indirect weight gather. GPU 3 scatters only the finished scores.
template<bool Indexed>
__global__ void __launch_bounds__(256) joined(View left,View right,const Inputs* x,float* y) {
    constexpr int half_rows=32768;
    int row=blockIdx.x*16;
    const bool second=row>=half_rows;
    const View v=second ? right : left;
    if constexpr (!Indexed) if (second) y+=half_rows;
    stream_four_rows<width/8,Indexed>(v.q,v.scales,x,y,row%half_rows,v.order);
}
// Two MINI ballots from a single stream of weight stripes. The MTP
// chain already leaves the fresh and chained inputs in distinct buffers.
// Keep the same octet FMAs and wave tree as stream_four_rows for both.
__global__ void __launch_bounds__(256) boost_rows(View v,const Inputs* fresh,const Inputs* child,
                                               float* first,float* second) {
    constexpr int n=width/8;
    const int lane=threadIdx.x%64, row=blockIdx.x*16+(threadIdx.x/64)*4;
    const auto* q=v.q+(row/2)*n;
    const auto* d=v.scales+(row/2)*(n/4);
    float a[4]={}, b[4]={};
    Stripe current=fetch_stripe<n>(q,d,fresh,lane);
    Inputs other=child[lane];
#pragma unroll
    for (int k=0;k<n;k+=64) {
        Stripe next;
        Inputs following;
        if (k+64<n) {
            next=fetch_stripe<n>(q,d,fresh,lane+k+64);
            following=child[lane+k+64];
        }
        __builtin_amdgcn_sched_barrier(0);
        float x[4]={}, y[4]={};
#pragma unroll
        for (int j=0;j<8;++j) {
#pragma unroll
            for (int r=0;r<4;++r) {
                const float w=float(current.v[r][j]);
                x[r]=fmaf(w,current.a[j],x[r]);
                y[r]=fmaf(w,other[j],y[r]);
            }
        }
#pragma unroll
        for (int r=0;r<4;++r) {
            const float scale=__half2float(current.scale[r]);
            a[r]=fmaf(scale,x[r],a[r]);
            b[r]=fmaf(scale,y[r],b[r]);
        }
        if (k+128<n) __builtin_amdgcn_sched_barrier(0);
        if (k+64<n) { current=next; other=following; }
    }
    store_tile(a,first,row,lane);
    store_tile(b,second,row,lane);
}
} // namespace lex_detail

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
        lex_detail::View full, hot;
    } part[4];
    std::vector<int> draft_order, cold_order;
    lex_detail::View cold, restart2; // optional overlapping GPU 3 views
    lex_detail::View restart1, joined2, joined3;
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // DMA certificates are scratch for one projection. The preceding
    // request predicts eligibility; sample() checks the actual parameters.
    unit_draw::Tile* unit=nullptr;
    bool anticipate=false, current=false;
    long direct=0, fallback=0;
    SplitHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages, bool overlap) {
        constexpr size_t bytes=size_t(rows)*width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=4*bytes) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        std::array<lexical::Bank,4> banks;
        std::vector<uint16_t> joined_order;
        if (use_mtp) {
            if (model.ascii_tokens().size()!=size_t(vocab)) throw std::runtime_error("missing token table");
            const auto ids=lexical::shortlist(model.ascii_tokens());
            banks=lexical::plan(vocab,ids);
            if (overlap) {
                cold_order=lexical::place_cold(vocab,ids,banks.back());
                joined_order=lexical::fold_restart(vocab,banks);
            }
        }
        // Load the Q1 restart replica on GPU 0 through the same packing
        // and canonical score map as Q1 itself. No additional hot plane.
        auto load=[&](int d,int device,Part& p) {
            stages[device]->select();
            auto& pool=stages[device]->global;
            if (use_mtp) {
                static_assert(rows==65536 && width==3072);
                const auto& bank=banks[d];
                constexpr size_t stride=bytes/rows;
                const size_t total=bank.tokens.size()*stride;
                // Reuse a small gather tile instead of clearing and touching a
                // host copy of every quarter before the first DMA can start.
                constexpr size_t batch=2048;
                auto data=std::make_unique<unsigned char[]>(stride*batch);
                p.w=pool.reserve(total);
                for(size_t i=0;i<bank.tokens.size();i+=batch) {
                    size_t size=std::min(batch,bank.tokens.size()-i);
                    for(size_t j=0;j<size;++j)
                        std::memcpy(data.get()+j*stride,raw+size_t(bank.tokens[i+j])*stride,stride);
                    HIP_OK(hipMemcpy(static_cast<unsigned char*>(p.w)+i*stride,data.get(),size*stride,hipMemcpyHostToDevice));
                }
                repack_plane(p.w,total,width,bank.tokens.size());
                auto* q=static_cast<const plane_detail::Pair*>(p.w);
                auto* scales=plane_detail::scale_tail(q,bank.tokens.size(),width/8);
                auto view=[&](int offset,int quarter=-1) {
                    uint16_t* order=nullptr;
                    if (quarter>=0) {
                        const auto dst=lexical::quarter_map(bank,offset,quarter,rows);
                        order=static_cast<uint16_t*>(pool.reserve(rows*sizeof(uint16_t)));
                        HIP_OK(hipMemcpy(order,dst.data(),rows*sizeof(uint16_t),hipMemcpyHostToDevice));
                    }
                    return lex_detail::View{q+offset*(width/16),scales+offset*(width/64),order};
                };
                p.hot=view(0);
                p.full=view(bank.spill,d);
                if (device!=d) { restart1=p.full; return; }
                if (d==3 && !cold_order.empty()) {
                    cold=view(rows/2);
                    const int end=int(bank.tokens.size());
                    restart2=view(end-rows-banks[2].spill,2);
                    auto* order=static_cast<uint16_t*>(pool.reserve(rows*sizeof(uint16_t)));
                    HIP_OK(hipMemcpy(order,joined_order.data(),rows*sizeof(uint16_t),hipMemcpyHostToDevice));
                    joined3=p.hot;
                    joined3.order=order;
                    joined2=view(end-rows/2);
                    joined2.order=order+rows/2;
                    std::cerr<<"mi50 deferred head rows="<<cold_order.size()<<" bytes="
                             <<total-(2*rows+bank.spill)*stride+rows*sizeof(uint16_t)<<'\n';
                }
                draft_order.insert(draft_order.end(),bank.tokens.begin(),bank.tokens.begin()+rows/2);
                if (std::getenv("NEMO_CHAIN_TIMES")) std::cerr<<"d16 lexical gpu="<<d<<" spill="<<bank.spill<<" bytes="<<total+2*rows<<"\n";
            } else {
                p.w=pool.reserve(bytes);
                HIP_OK(hipMemcpy(p.w,raw+d*bytes,bytes,hipMemcpyHostToDevice));
                repack_plane(p.w,bytes,width,rows);
            }
            p.input=pool.alloc(width);
            p.scores=pool.alloc(rows);
            p.picks=static_cast<top_detail::Best*>(pool.reserve(topk_detail::scratch_bytes(rows)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        };
        for (int d=0;d<4;++d) load(d,d,part[d]);
        if (overlap) {
            Part replica;
            load(1,0,replica);
        }
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),width*4+4*sizeof(*best),hipHostMallocPortable));
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
        if (mi50_plan()) HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&unit),unit_draw::count*sizeof(*unit),
                                           hipHostMallocPortable|hipHostMallocCoherent));
    }
    ~SplitHead() {
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(part[d].stream);
        }
        (void)hipHostFree(pinned);
        if (unit) {
            std::cerr<<"unit direct="<<direct<<" fallback="<<fallback<<"\n";
            (void)hipHostFree(unit);
        }
    }
    int unit_projection() {
        constexpr int tiles=rows/unit_draw::size;
        if (tiles*sizeof(*unit)>topk_detail::scratch_bytes(rows)) throw std::runtime_error("unit tile scratch");
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            auto* host=unit+d*tiles;
            auto* out=reinterpret_cast<unit_draw::Tile*>(p.picks);
            unit_draw::reduce<<<tiles/4,256,0,p.stream>>>(p.scores,out,d*rows);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(host,out,tiles*sizeof(*unit),hipMemcpyDeviceToHost,p.stream));
        }
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(part[d].stream));
        }
        int winner=0;
        for (int d=0;d<4;++d) {
            top_detail::Best local{-__builtin_inff(),-1};
            for (int i=d*tiles;i<(d+1)*tiles;++i) {
                const auto& t=unit[i];
                if (t.id<0 || t.id/unit_draw::size!=i) return -1;
                if (t.peak>local.score) local={t.peak,t.id-d*rows};
            }
            best[d]=local;
            if (local.score>best[winner].score) winner=d;
        }
        current=true;
        return winner*rows+best[winner].id;
    }
    static constexpr int count=rows/topk_detail::tile*topk_detail::keep;
    static_assert(rows%(4*topk_detail::tile)==0);
    bool ranked=false; // the current projection also populated the shared host shortlist

    // D12 only. Borrow pinned refinement space beyond the live shortlist.
    // Cache the scalar, never the scratch: sampling can reuse it immediately.
    top_detail::Best* margin_host=nullptr;
    double margin=-1;
    bool partial=false; // only the hot half is scored, in lexical order (ColdHead)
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
    // With a baton, hidden is its coherent row and S3 may still be running.
    // Every gated shard is queued now, with the reductions below behind it.
    int project_host(const float* hidden, top_detail::Best* host=nullptr, const Baton* baton=nullptr) {
        ranked=false;
        margin=-1;
        partial=false;
        auto start=[&](int d) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            if (baton) {
                baton->follow(3,p.stream);
                move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            } else HIP_OK(hipMemcpyAsync(p.input,hidden,width*4,hipMemcpyHostToDevice,p.stream));
            if (p.full.q) p.full.run(p.input,p.scores,rows,p.stream);
            else q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
        };
        // Start all four long reads before queuing any reductions or receipts.
        bool all=true;
        for (int d=0;d<4;++d) {
            if (!baton || baton->shard[d]) start(d);
            else all=false;
        }
        if (!all) {
            baton->settle(3);
            for (int d=0;d<4;++d) if (!baton->shard[d]) start(d);
        }
        current=false;
        if (unit && anticipate && !host && !margin_host) {
            int id=unit_projection();
            if (id>=0) return id;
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
    std::vector<int> mini_ids;
    lex_detail::View mini[2];
    size_t mini_calls=0, boost_calls=0, boost_forks=0;
    const bool boost=[] {
        const char* value=std::getenv("NEMO_D19_BOOST");
        return value && value[0]=='1' && !value[1];
    }();

    // Only the proposal changes; target sampling still consumes the original
    // seed once. The B uniform is for pos+1, the C uniform for pos+2.
    int runner=-1;
    int switched[2]={}, forecasts[2]={};
    int forecast(int first,double u,bool fresh) {
        if(u<0) return first;
        ++forecasts[fresh];
        double tail=fresh ? (gap<1 ? .4 : gap<2 ? .2 : gap<3 ? .05 : gap<4 ? .025 : 0.)
                          : (gap<.5f ? .4 : gap<1.5f ? .2 : gap<2 ? .1 : gap<3 ? .025 : 0.);
        if((runner<first ? u : 1-u)<tail) {++switched[fresh];return runner;}
        return first;
    }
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
        float *input=nullptr,*scores=nullptr;
        top_detail::Best* picks=nullptr;
        lex_detail::View full, hot;
    } part[parts];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // Restart layout: quarters 0-1 on GPU 0 and 2-3 on GPU 3, which are idle
    // while a restarting target token crosses stages 1 and 2. Extra copies of
    // quarter 1 (GPU 0) and quarter 2 (GPU 3) use the host parts' inputs.
    lex_detail::View joined2, joined3;
    struct Extra { lex_detail::View full; float* scores=nullptr; top_detail::Best* picks=nullptr; } extra[parts];
    static constexpr int host_of[parts]={0,0,3,3};
    std::vector<int> joined_lex;
    bool used_joined=false; // read after both workers join; reset after warmup
    // Steady (chained) proposals score a lexical half of the vocabulary: every
    // ASCII token first, then the others by ID (priority i vs 8i), 131072 IDs
    // in ascending order within each GPU shard. Deferred masked restarts join them;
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
    // `target` (the SplitHead) already holds every full quarter on its own GPU
    // with the identical repack; share those immutable weights (separate
    // streams, inputs, scores and picks) instead of a second 204 MiB copy.
    DraftHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages, const SplitHead* target) {
        if (!target) throw std::runtime_error("missing split head");
        constexpr size_t row=width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=size_t(vocab)*row) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        lex=target->draft_order;
        if (int(lex.size())!=lexical) throw std::runtime_error("bad draft head");
        if (target->joined2.q) {
            joined2=target->joined2;
            joined3=target->joined3;
            joined_lex=lex;
            std::sort(joined_lex.begin()+2*small,joined_lex.end());
        }
        inlex.assign(vocab,0);
        for (int id:lex) inlex[id]=1;
        for (int i=0;i<parts;++i) {
            auto& stage=*stages[device[i]];
            stage.select();
            auto& p=part[i];
            p.hot=target->part[i].hot;
            p.full=target->part[i].full;
            p.input=stage.global.alloc(boost && i==3 ? 2*width : width);
            p.scores=stage.global.alloc(count[i]);
            p.picks=static_cast<top_detail::Best*>(stage.global.reserve((count[i]/256+(boost ? 4 : 2))*sizeof(top_detail::Best)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        for (int i:{1,2}) {
            auto& stage=*stages[host_of[i]];
            stage.select();
            auto& x=extra[i];
            if (target->restart2.q) x.full=i==1 ? target->restart1 : target->restart2;
            else {
                const size_t bytes=size_t(count[i])*row;
                auto* w=stage.global.reserve(bytes);
                HIP_OK(hipMemcpy(w,raw+size_t(first[i])*row,bytes,hipMemcpyHostToDevice));
                repack_plane(w,bytes,width,count[i]);
                auto* q=static_cast<const plane_detail::Pair*>(w);
                x.full={q,plane_detail::scale_tail(q,count[i],width/8),nullptr};
            }
            x.scores=stage.global.alloc(count[i]);
            x.picks=static_cast<top_detail::Best*>(stage.global.reserve((count[i]/256+2)*sizeof(top_detail::Best)));
        }
        // A proposal-only view on the two outer cards. Use the same
        // ordering and global-ID tie rules as the wider restart projection.
        if (!joined_lex.empty()) {
            std::vector<bool> keep(vocab);
            auto sorted=lex;
            std::sort(sorted.begin(),sorted.end());
            for(int i=0;i<lexical;++i) keep[sorted[i]]=mini_c64::rank(i);
            for(int h:{0,1}) {
                auto& stage=*stages[3*h]; stage.select();
                constexpr size_t bytes=small*row;
                auto temp=std::make_unique<unsigned char[]>(bytes);
                size_t used=0;
                for(int j=0;j<2*small;++j) {
                    const int id=joined_lex[h*2*small+j];
                    if(!keep[id]) continue;
                    if(used==bytes) throw std::runtime_error("too many mini rows");
                    mini_ids.push_back(id);
                    std::memcpy(temp.get()+used,raw+size_t(id)*row,row);
                    used+=row;
                }
                if(used!=bytes || !std::is_sorted(mini_ids.end()-small,mini_ids.end())) throw std::runtime_error("invalid mini layout");
                void* w=stage.global.reserve(bytes);
                HIP_OK(hipMemcpy(w,temp.get(),bytes,hipMemcpyHostToDevice));
                repack_plane(w,bytes,width,small);
                auto* q=static_cast<const plane_detail::Pair*>(w);
                mini[h]={q,plane_detail::scale_tail(q,small,width/8),nullptr};
            }
        }
        const int words=boost ? 2*width : width;
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),words*4+2*parts*sizeof(*best),
                             hipHostMallocPortable|(boost ? hipHostMallocCoherent : 0)));
        best=reinterpret_cast<top_detail::Best*>(pinned+words);
    }
    ~DraftHead() {
        if (boost && std::getenv("NEMO_CHAIN_TIMES"))
            std::cerr<<"d19 boost_pairs="<<boost_calls<<" boost_forks="<<boost_forks<<"\n";
        if (mini_calls && std::getenv("NEMO_CHAIN_TIMES")) std::cerr<<"d19 minicalls="<<mini_calls<<"\n";
        for (int i=0;i<parts;++i) {
            (void)hipSetDevice(device[i]);
            (void)hipStreamDestroy(part[i].stream);
        }
        (void)hipHostFree(pinned);
    }
    // MTP owns hidden on GPU 0 through the final receipt. Its source stream
    // is already fenced; only GPU 3 needs a host-to-device input copy.
    void project_joined(const float* hidden) {
        static_assert(small==32768);
        constexpr int n=2*small;
        for (int d:{3,0}) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            if (d==3) {
                HIP_OK(hipMemcpyAsync(p.input,pinned,width*4,hipMemcpyHostToDevice,p.stream));
                lex_detail::joined<true><<<n/16,256,0,p.stream>>>(joined3,joined2,
                    reinterpret_cast<const plane_detail::Inputs*>(p.input),p.scores);
            } else {
                lex_detail::joined<false><<<n/16,256,0,p.stream>>>(p.hot,extra[1].full,
                    reinterpret_cast<const plane_detail::Inputs*>(hidden),p.scores);
            }
            HIP_OK(hipGetLastError());
        }
    }
    // Called on the paired MTP stream on GPU 0. No intervening fence or
    // projection between the two MTP steps. Only GPU 3 needs host staging.
    lexical::Ballots boost_pick(const float* fresh,const float* child,hipStream_t source) {
        using plane_detail::Inputs;
        static_assert(2*small==count[0] && 2*small==count[3] && parts==4);
        move_rows(pinned,fresh,width,hipMemcpyDeviceToHost,source);
        move_rows(pinned+width,child,width,hipMemcpyDeviceToHost,source);
        HIP_OK(hipStreamSynchronize(source));
        for (int h:{1,0}) {
            HIP_OK(hipSetDevice(3*h));
            auto& p=part[3*h];
            if (h) move_rows(p.input,pinned,2*width,hipMemcpyHostToDevice,p.stream);
            lex_detail::boost_rows<<<small/16,256,0,p.stream>>>(mini[h],
                reinterpret_cast<const Inputs*>(h?p.input:fresh),
                reinterpret_cast<const Inputs*>(h?p.input+width:child),p.scores,p.scores+small);
            auto* out=p.picks+2*small/256;
            for (int t:{0,1}) {
                auto* scores=p.scores+t*small;
                auto* picks=p.picks+t*(small/256);
                top_detail::reduce<<<small/1024,256,0,p.stream>>>(scores,picks);
                top_detail::finish_pair<small><<<1,64,0,p.stream>>>(scores,picks,out+2*t);
            }
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(best+4*h,out,4*sizeof(*best),hipMemcpyDeviceToHost,p.stream));
        }
        for (int d:{3,0}) { HIP_OK(hipSetDevice(d)); HIP_OK(hipStreamSynchronize(part[d].stream)); }
        ++boost_calls;
        return lexical::ballots(best,small,mini_ids.data());
    }
    int project(const float* hidden, hipStream_t source, nemo::lexical::Pick pick) {
        HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
        HIP_OK(hipStreamSynchronize(source));
        const bool compact=pick==nemo::lexical::Pick::compact;
        const bool restart=!compact && pick!=nemo::lexical::Pick::steady;
        const bool joined=pick==nemo::lexical::Pick::masked;
        const bool full=restart || foreign>0;
        if (compact) {
            if (full || mini_ids.empty()) throw std::runtime_error("mini eligibility");
            for (int h:{1,0}) {
                HIP_OK(hipSetDevice(3*h));
                auto& p=part[3*h];
                if (h) move_rows(p.input,pinned,width,hipMemcpyHostToDevice,p.stream);
                mini[h].run(h?p.input:hidden,p.scores,small,p.stream);
                HIP_OK(hipGetLastError());
                top_detail::reduce<<<small/1024,256,0,p.stream>>>(p.scores,p.picks);
                auto* out=p.picks+small/256;
                if (pair) top_detail::finish_pair<small><<<1,64,0,p.stream>>>(p.scores,p.picks,out);
                else top_detail::finish<small><<<1,64,0,p.stream>>>(p.picks,out);
                HIP_OK(hipGetLastError());
                HIP_OK(hipMemcpyAsync(best+2*h,out,(pair?2:1)*sizeof(*best),hipMemcpyDeviceToHost,p.stream));
            }
            for(int d:{3,0}) { HIP_OK(hipSetDevice(d)); HIP_OK(hipStreamSynchronize(part[d].stream)); }
            ++mini_calls;
            return nemo::lexical::merge<2>(best,small,mini_ids.data(),pair,runner,gap);
        }
        const int n=full ? count[0] : small;
        constexpr int order[parts]={0,3,1,2}; // host parts load their input first
        if (joined) project_joined(hidden);
        else for (int i:order) {
            const bool moved=restart && host_of[i]!=device[i];
            const int at=moved ? host_of[i] : i;
            auto& p=part[at];
            HIP_OK(hipSetDevice(device[at]));
            float* scores=moved ? extra[i].scores : part[i].scores;
            if (!moved) HIP_OK(hipMemcpyAsync(p.input,pinned,width*4,hipMemcpyHostToDevice,p.stream));
            (moved ? extra[i].full : full ? p.full : p.hot).run(p.input,scores,n,p.stream);
        }
        // Match SplitHead: issue every shard's weight read before queuing
        // reductions and host receipts. Moved quarters share a host stream.
        for (int j=0;j<(joined ? 2 : parts);++j) {
            const int i=order[j];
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
            HIP_OK(hipMemcpyAsync(best+2*(joined ? j : i),result,(pair?2:1)*sizeof(*best),hipMemcpyDeviceToHost,p.stream));
        }
        for (int i=0;i<parts;++i) {
            if (restart && host_of[i]!=device[i]) continue;
            HIP_OK(hipSetDevice(device[i]));
            HIP_OK(hipStreamSynchronize(part[i].stream));
        }
        if (joined) {
            const int id=nemo::lexical::merge<2>(best,n,joined_lex.data(),pair,runner,gap);
            used_joined=true;
            return id;
        }
        return nemo::lexical::merge(best,n,full ? nullptr : lex.data(),pair,runner,gap);
    }
};
