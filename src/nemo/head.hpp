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
    const uint16_t* bf16=nullptr;
    bf16_detail::Packed packed{};
    void run(const float* x,float* y,int n,hipStream_t stream) const {
        if(packed.low) return bf16_detail::run(packed,x,y,n,stream,order);
        if(bf16) return bf16_head(bf16,x,y,n,stream,order);
        auto* a=reinterpret_cast<const Inputs*>(x);
        if(order) indexed<<<n/16,256,0,stream>>>(q,scales,a,y,order);
        else streamed<width/8><<<n/16,256,0,stream>>>(q,scales,a,y);
    }
};

inline bool draft_q8_enabled() {
    const char* mode=std::getenv("NEMO_D17_DRAFT_Q8");
    if(!mode || std::string_view(mode)=="0") return false;
    if(std::string_view(mode)=="1") return true;
    throw std::runtime_error("invalid NEMO_D17_DRAFT_Q8");
}
inline bool pack_bf16(bool draft_q8) {
    const char* mode=std::getenv("NEMO_BF16_HEAD");
    if(!mode) return draft_q8;
    if(std::string_view(mode)=="direct") return false;
    if(std::string_view(mode)=="g256") return true;
    throw std::runtime_error("invalid NEMO_BF16_HEAD");
}
// Draft only. Symmetric Q8_0 blocks: FP32 amax/127, half storage,
// nearest integer (ties away from zero). Reject special BF16 inputs by
// their bits even in fast-math builds. A zero half scale yields a zero block.
inline _Float16 draft_block(const uint16_t* w,signed char* q) {
    unsigned peak=0;
    for(int j=0;j<32;++j) peak=std::max(peak,unsigned(w[j]&0x7fff));
    if(peak>=0x7f80) throw std::runtime_error("nonfinite BF16 draft weight");
    float amax=__builtin_bit_cast(float,peak<<16);
    float d=amax/127.0f;
    if(d>65504.0f) throw std::runtime_error("BF16 draft scale overflow");
    _Float16 scale=static_cast<_Float16>(d);
    if(!__builtin_bit_cast(uint16_t,scale)) {
        std::memset(q,0,32);
        return scale;
    }
    float inv=1.0f/d;
    for(int j=0;j<32;++j) {
        unsigned bits=unsigned(w[j])<<16;
        float x=__builtin_bit_cast(float,bits)*inv;
        int v=int(x+((bits>>31) ? -0.5f : 0.5f));
        q[j]=static_cast<signed char>(std::clamp(v,-127,127));
    }
    return scale;
}
// Write the final D16 paired layout on CPU, not an intermediate HBM
// matrix. Full and lexical views share these same octets and scale tail.
inline View upload_draft(Layer& pool,const unsigned char* raw,size_t n,const int* ids=nullptr) {
    if(!n || n%2) throw std::runtime_error("unpaired Q8 draft rows");
    constexpr int blocks=width/32;
    const size_t bytes=n*blocks*sizeof(QBlock);
    std::unique_ptr<signed char[]> data(new signed char[bytes]);
    auto* src=reinterpret_cast<const uint16_t*>(raw);
    constexpr int workers=4;
    auto encode=[&](int worker) {
        for(size_t i=n/2*worker/workers;i<n/2*(worker+1)/workers;++i) {
            size_t a=ids ? ids[2*i] : 2*i;
            size_t b=ids ? ids[2*i+1] : 2*i+1;
            for(int k=0;k<blocks;++k) {
                size_t block=i*blocks+k;
                signed char lo[32],hi[32];
                const _Float16 scale[2]={draft_block(src+a*width+32*k,lo),
                                         draft_block(src+b*width+32*k,hi)};
                auto* dst=data.get()+block*64;
                for(int j=0;j<4;++j) {
                    std::memcpy(dst+j*16,lo+j*8,8);
                    std::memcpy(dst+j*16+8,hi+j*8,8);
                }
                std::memcpy(data.get()+n*width+block*4,scale,4);
            }
        }
    };
    std::array<std::future<void>,workers-1> tasks;
    for(int t=1;t<workers;++t) tasks[t-1]=std::async(std::launch::async,encode,t);
    encode(0);
    for(auto& task:tasks) task.get();
    auto* q=static_cast<Pair*>(pool.reserve(bytes));
    HIP_OK(hipMemcpy(q,data.get(),bytes,hipMemcpyHostToDevice));
    if(std::getenv("NEMO_CHAIN_TIMES")) std::cerr<<"d17 draft q8 rows="<<n<<" bytes="<<bytes<<"\n";
    return {q,scale_tail(q,int(n),width/8),nullptr};
}

// Encode in physical order on the host. Only the final planes live in HBM;
// the full view advances past the spill without rebasing exception indices.
inline bf16_detail::Packed upload(Layer& pool,const unsigned char* raw,size_t n,
                                  const int* ids=nullptr) {
    constexpr int groups=bf16_detail::groups;
    if(n%2) throw std::runtime_error("unpaired BF16 rows");
    head_pack::Bank bank(n/2*groups);
    auto row=[&](size_t i) {
        size_t id=ids ? ids[i] : i;
        return reinterpret_cast<const uint16_t*>(raw)+id*width;
    };
    const bool stripe=bf16_detail::stripe();
    if(stripe && (ids || n!=65536)) throw std::runtime_error("expected four direct quarters");
    for(size_t i=0;i<n;i+=2) {
        const auto *a=row(i), *b=row(i+1);
        for(int g=0;g<groups;++g) {
            size_t pair=stripe ? (i/4*groups+g)*2+(i/2)%2 : i/2*groups+g;
            bank.encode(pair,a+g*256,b+g*256,stripe);
        }
    }
    size_t bytes=0;
    auto copy=[&](const auto& plane) {
        size_t size=plane.size()*sizeof(plane[0]);
        bytes+=size;
        auto* dst=size ? pool.reserve(size) : nullptr;
        if(size) HIP_OK(hipMemcpy(dst,plane.data(),size,hipMemcpyHostToDevice));
        return static_cast<decltype(plane.data())>(dst);
    };
    bf16_detail::Packed result{copy(bank.low),copy(bank.descriptor),copy(bank.exceptions),copy(bank.code)};
    if(std::getenv("NEMO_CHAIN_TIMES")) std::cerr<<"g256 rows="<<n<<" escaped_pairs="<<bank.exceptions.size()/64<<" bytes="<<bytes<<"\n";
    return result;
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
        lex_detail::View full, hot, draft_full;
    } part[4];
    std::vector<int> draft_order;
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // DMA certificates are scratch for one projection. The preceding
    // request predicts eligibility; sample() checks the actual parameters.
    unit_draw::Tile* unit=nullptr;
    bool anticipate=false, current=false;
    long direct=0, fallback=0;
    bool packed=false, draft_q8=false;
    SplitHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages) {
        const bool bf16=model.is_bf16("output.weight");
        draft_q8=lex_detail::draft_q8_enabled();
        packed=bf16 && lex_detail::pack_bf16(draft_q8);
        if(draft_q8 && !packed) throw std::runtime_error("D17 Q8 draft requires BF16 G256 target");
        const size_t stride=bf16 ? width*sizeof(uint16_t) : width/32*sizeof(QBlock);
        const size_t bytes=rows*stride;
        if (model.bytes("output.weight")!=4*bytes) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        std::array<lexical::Bank,4> banks;
        if (use_mtp) {
            if (model.ascii_tokens().size()!=size_t(vocab)) throw std::runtime_error("missing token table");
            banks=lexical::plan(vocab,lexical::shortlist(model.ascii_tokens()));
        }
        for (int d=0;d<4;++d) {
            stages[d]->select();
            auto& pool=stages[d]->global;
            auto& p=part[d];
            if (use_mtp) {
                static_assert(rows==65536 && width==3072);
                const auto& bank=banks[d];
                const size_t total=bank.tokens.size()*stride;
                if (bank.spill%2) throw std::runtime_error("unpaired head spill");
                if (draft_q8) {
                    // The target needs neither a spill nor an indexed store.
                    p.full.packed=lex_detail::upload(pool,raw+d*bytes,rows);
                    p.hot=lex_detail::upload_draft(pool,raw,bank.tokens.size(),bank.tokens.data());
                } else if (packed) {
                    p.hot.packed=lex_detail::upload(pool,raw,bank.tokens.size(),bank.tokens.data());
                    p.full.packed=p.hot.packed.offset(bank.spill);
                } else {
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
                }
                std::vector<uint16_t> dst(rows);
                for(int j=0;j<rows;++j) dst[j]=uint16_t(bank.tokens[bank.spill+j]-d*rows);
                auto* order=static_cast<uint16_t*>(pool.reserve(rows*sizeof(uint16_t)));
                HIP_OK(hipMemcpy(order,dst.data(),rows*sizeof(uint16_t),hipMemcpyHostToDevice));
                if (draft_q8) {
                    p.draft_full={p.hot.q+bank.spill*(width/16),p.hot.scales+bank.spill*(width/64),order};
                } else if (packed) p.full.order=order;
                else if (bf16) {
                    p.hot.bf16=static_cast<const uint16_t*>(p.w);
                    p.full.bf16=p.hot.bf16+bank.spill*width;
                    p.full.order=order;
                } else {
                    repack_plane(p.w,total,width,bank.tokens.size());
                    auto* q=static_cast<const plane_detail::Pair*>(p.w);
                    auto* scales=plane_detail::scale_tail(q,bank.tokens.size(),width/8);
                    p.hot={q,scales,nullptr};
                    p.full={q+bank.spill*(width/16),scales+bank.spill*(width/64),order};
                }
                draft_order.insert(draft_order.end(),bank.tokens.begin(),bank.tokens.begin()+rows/2);
                if (!packed && std::getenv("NEMO_CHAIN_TIMES")) std::cerr<<"d16 lexical gpu="<<d<<" spill="<<bank.spill<<" bytes="<<total+2*rows<<"\n";
            } else if (packed) {
                p.full.packed=lex_detail::upload(pool,raw+d*bytes,rows);
            } else {
                p.w=pool.reserve(bytes);
                HIP_OK(hipMemcpy(p.w,raw+d*bytes,bytes,hipMemcpyHostToDevice));
                if (bf16) p.full.bf16=static_cast<const uint16_t*>(p.w);
                else repack_plane(p.w,bytes,width,rows);
            }
            p.input=pool.alloc(width);
            p.scores=pool.alloc(rows);
            p.picks=static_cast<top_detail::Best*>(pool.reserve(topk_detail::scratch_bytes(rows)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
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
            if (p.full.q || p.full.bf16 || packed) p.full.run(p.input,p.scores,rows,p.stream);
            else q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
            HIP_OK(hipGetLastError());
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
    // Only the proposal changes; target sampling still consumes the original
    // seed once. The B uniform is for pos+1, the C uniform for pos+2.
    bool forecast_rank=false;
    int runner=-1;
    int switched[2]={}, forecasts[2]={};
    int forecast(int first,double u,bool fresh) {
        if(u<0) return first;
        ++forecasts[fresh];
        double tail=fresh ? (gap<1 ? .4 : gap<2 ? .2 : gap<3 ? .05 : gap<4 ? .025 : 0.)
                          : (gap<.5f ? .4 : gap<1.5f ? .2 : gap<2 ? .1 : gap<3 ? .025 : 0.);
        if((!forecast_rank && runner<first ? u : 1-u)<tail) {++switched[fresh];return runner;}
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
    struct Extra { lex_detail::View full, hot; float* scores=nullptr; top_detail::Best* picks=nullptr; } extra[parts];
    static constexpr int host_of[parts]={0,0,3,3};
    bool hot_restart=std::getenv("NEMO_D17_HOT");
    bool restart=false; // set by the session around picks made during a restart
    // Steady (chained) proposals score a lexical half of the vocabulary: every
    // ASCII token first, then the others by ID (priority i vs 8i), 131072 IDs
    // in ascending order within each GPU shard. Restarts keep the full vocabulary;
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
    // SplitHead owns the lexical banks. D17 can share each bank between
    // both draft views while keeping the target entirely separate.
    DraftHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages, const SplitHead* target) {
        if (!target) throw std::runtime_error("missing split head");
        const bool bf16=model.is_bf16("output.weight");
        const size_t row=bf16 ? width*sizeof(uint16_t) : width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=size_t(vocab)*row) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        lex=target->draft_order;
        if (int(lex.size())!=lexical) throw std::runtime_error("bad draft head");
        inlex.assign(vocab,0);
        for (int id:lex) inlex[id]=1;
        for (int i=0;i<parts;++i) {
            auto& stage=*stages[device[i]];
            stage.select();
            auto& p=part[i];
            p.hot=target->part[i].hot;
            p.full=target->draft_q8 ? target->part[i].draft_full : target->part[i].full;
            p.input=stage.global.alloc(width);
            p.scores=stage.global.alloc(count[i]);
            p.picks=static_cast<top_detail::Best*>(stage.global.reserve((count[i]/256+2)*sizeof(top_detail::Best)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        const auto banks=lexical::plan(vocab,lexical::shortlist(model.ascii_tokens()));
        for (int i:{1,2}) {
            auto& stage=*stages[host_of[i]];
            stage.select();
            auto& x=extra[i];
            const size_t bytes=size_t(count[i])*row;
            if (hot_restart) {
                // Match SplitHead physical row order and keep the full indexed
                // view for foreign scripts and all explicit forecast draws.
                const auto& b=banks[i];
                std::vector<uint16_t> dst(count[i]);
                for(int j=0;j<count[i];++j) dst[j]=uint16_t(b.tokens[b.spill+j]-first[i]);
                auto* order=static_cast<uint16_t*>(stage.global.reserve(count[i]*sizeof(uint16_t)));
                HIP_OK(hipMemcpy(order,dst.data(),count[i]*sizeof(uint16_t),hipMemcpyHostToDevice));
                if (target->draft_q8) {
                    x.hot=lex_detail::upload_draft(stage.global,raw,b.tokens.size(),b.tokens.data());
                    x.full={x.hot.q+b.spill*(width/16),x.hot.scales+b.spill*(width/64),order};
                } else if (target->packed) {
                    x.hot.packed=lex_detail::upload(stage.global,raw,b.tokens.size(),b.tokens.data());
                    x.full.packed=x.hot.packed.offset(b.spill);
                    x.full.order=order;
                } else {
                    if(bf16) throw std::runtime_error("direct BF16 restart");
                    const size_t total=b.tokens.size()*row;
                    std::vector<unsigned char> data(total);
                    for(size_t j=0;j<b.tokens.size();++j) std::memcpy(data.data()+j*row,raw+size_t(b.tokens[j])*row,row);
                    auto* q=static_cast<plane_detail::Pair*>(stage.global.reserve(total));
                    HIP_OK(hipMemcpy(q,data.data(),total,hipMemcpyHostToDevice));
                    repack_plane(q,total,width,b.tokens.size());
                    auto sc=plane_detail::scale_tail(q,b.tokens.size(),width/8);
                    x.hot={q,sc,nullptr};
                    x.full={q+b.spill*(width/16),sc+b.spill*(width/64),order};
                }
            } else if (target->draft_q8) {
                x.full=lex_detail::upload_draft(stage.global,raw+size_t(first[i])*row,count[i]);
            } else if (target->packed) {
                x.full.packed=lex_detail::upload(stage.global,raw+size_t(first[i])*row,count[i]);
            } else {
                auto* w=stage.global.reserve(bytes);
                HIP_OK(hipMemcpy(w,raw+size_t(first[i])*row,bytes,hipMemcpyHostToDevice));
                if (bf16) x.full.bf16=static_cast<const uint16_t*>(w);
                else {
                    repack_plane(w,bytes,width,count[i]);
                    x.full.q=static_cast<const plane_detail::Pair*>(w);
                    x.full.scales=plane_detail::scale_tail(x.full.q,count[i],width/8);
                }
            }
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
        const bool full=(restart && !hot_restart) || foreign>0;
        const int n=full ? count[0] : small;
        constexpr int order[parts]={0,3,1,2}; // host parts load their input first
        for (int i:order) {
            const bool moved=restart && host_of[i]!=device[i];
            const int at=moved ? host_of[i] : i;
            auto& p=part[at];
            HIP_OK(hipSetDevice(device[at]));
            float* scores=moved ? extra[i].scores : part[i].scores;
            if (!moved) HIP_OK(hipMemcpyAsync(p.input,pinned,width*4,hipMemcpyHostToDevice,p.stream));
            if (moved) (full ? extra[i].full : extra[i].hot).run(p.input,scores,n,p.stream);
            else (full ? p.full : p.hot).run(p.input,scores,n,p.stream);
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
        return nemo::lexical::merge(best,n,full ? nullptr : lex.data(),pair,runner,gap);
    }
};
