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
    } part[4];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // DMA certificates are scratch for one projection. The preceding
    // request predicts eligibility; sample() checks the actual parameters.
    unit_draw::Tile* unit=nullptr;
    bool anticipate=false, current=false;
    long direct=0, fallback=0;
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
            q8_plane(p.w,p.input,p.scores,width,rows,p.stream);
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
// Opt-in D13 restart draft head (NEMO_D13_RELAY=1 on mi50):
// Collapses both 65,536-row quarters per GPU (Q0+Q1 on GPU 0, Q2+Q3 on GPU 3)
// into one Q8 projection with fused 16-row CTA top-1/top-2 reduction, one
// 4-wave finalizer writing directly to coherent host memory, and a GPU-0
// compute relay + cross-device event instead of SDMA bounces.
namespace draft_relay {
using U2 = unsigned __attribute__((ext_vector_type(2)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
static_assert(sizeof(top_detail::Best) == sizeof(U2) && alignof(top_detail::Best) == 4);
static_assert(offsetof(top_detail::Best, score) == 0 && offsetof(top_detail::Best, id) == 4);
static_assert(sizeof(U4) == 2 * sizeof(top_detail::Best));

struct Top2 { float s0; int i0; float s1; int i1; };

__device__ __forceinline__ bool wins(float a_score, int a_id, float b_score, int b_id) {
    return bool((a_score > b_score) | ((a_score == b_score) & (a_id < b_id)));
}

// Branchless value-returning top-2 update (no struct references or private allocas).
__device__ __forceinline__ Top2 push_top2(Top2 p, float s, int id) {
    const bool gt0 = wins(s, id, p.s0, p.i0);
    const bool gt1 = wins(s, id, p.s1, p.i1);
    return {gt0 ? s : p.s0,
            gt0 ? id : p.i0,
            gt0 ? p.s0 : (gt1 ? s : p.s1),
            gt0 ? p.i0 : (gt1 ? id : p.i1)};
}

template<int N, int QuarterRows, bool PairOut>
__global__ void __launch_bounds__(256)
streamed_pair_top(const plane_detail::Pair* __restrict__ q0, const uint32_t* __restrict__ d0,
                  const plane_detail::Pair* __restrict__ q1, const uint32_t* __restrict__ d1,
                  const plane_detail::Inputs* __restrict__ x, void* __restrict__ out) {
    using namespace plane_detail;
    static_assert(N == 384 && QuarterRows % 16 == 0);
    constexpr int qblocks = QuarterRows / 16;
    __shared__ float sh_s[PairOut ? 8 : 4];
    __shared__ int sh_i[PairOut ? 8 : 4];
    const int blk = blockIdx.x;
    const bool hi = blk >= qblocks;
    const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 6));
    const int lane = threadIdx.x & 63;
    const int local_row = (hi ? blk - qblocks : blk) * 16 + 4 * wave;
    const Pair* q = (hi ? q1 : q0) + (local_row / 2) * N;
    const uint32_t* d = (hi ? d1 : d0) + (local_row / 2) * (N / 4);
    float acc[4] = {};
    Stripe current = fetch_stripe<N>(q, d, x, lane);
#pragma unroll
    for (int k = 0; k < N; k += 64) {
        Stripe next;
        if (k + 64 < N) next = fetch_stripe<N>(q, d, x, lane + k + 64);
        __builtin_amdgcn_sched_barrier(0);
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                dot[r] = fmaf(float(current.v[r][j]), current.a[j], dot[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] = fmaf(__half2float(current.scale[r]), dot[r], acc[r]);
        if (k + 128 < N) __builtin_amdgcn_sched_barrier(0);
        if (k + 64 < N) current = next;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = reduce_first(acc[r]);
    __builtin_amdgcn_sched_barrier(0);
    if (!lane) {
        const int base = blk * 16 + 4 * wave;
        if constexpr (PairOut) {
            Top2 p{-__builtin_inff(), vocab, -__builtin_inff(), vocab};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = acc[r];
                const bool ok = isfinite(v);
                p = push_top2(p, ok ? v : __builtin_inff(), ok ? (base + r) : -1);
            }
            sh_s[wave] = p.s0;
            sh_i[wave] = p.i0;
            sh_s[wave + 4] = p.s1;
            sh_i[wave + 4] = p.i1;
        } else {
            float s0 = -__builtin_inff();
            int i0 = vocab;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = acc[r];
                const bool ok = isfinite(v);
                const float cs = ok ? v : __builtin_inff();
                const int ci = ok ? (base + r) : -1;
                const bool take = wins(cs, ci, s0, i0);
                s0 = take ? cs : s0;
                i0 = take ? ci : i0;
            }
            sh_s[wave] = s0;
            sh_i[wave] = i0;
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        if constexpr (PairOut) {
            Top2 p{sh_s[0], sh_i[0], sh_s[4], sh_i[4]};
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                p = push_top2(p, sh_s[w], sh_i[w]);
                p = push_top2(p, sh_s[w + 4], sh_i[w + 4]);
            }
            static_cast<U4*>(out)[blk] = U4{
                __float_as_uint(p.s0), unsigned(p.i0),
                __float_as_uint(p.s1), unsigned(p.i1)};
        } else {
            float s0 = sh_s[0];
            int i0 = sh_i[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float cs = sh_s[w];
                const int ci = sh_i[w];
                const bool take = wins(cs, ci, s0, i0);
                s0 = take ? cs : s0;
                i0 = take ? ci : i0;
            }
            static_cast<U2*>(out)[blk] = U2{__float_as_uint(s0), unsigned(i0)};
        }
    }
}

template<int Blocks, bool PairOut>
__global__ void __launch_bounds__(256)
finish_cta(const void* __restrict__ in, void* __restrict__ out) {
    static_assert(Blocks % 256 == 0);
    __shared__ float sh_s[PairOut ? 8 : 4];
    __shared__ int sh_i[PairOut ? 8 : 4];
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    if constexpr (PairOut) {
        Top2 p{-__builtin_inff(), vocab, -__builtin_inff(), vocab};
        const auto* pairs = static_cast<const U4*>(in);
#pragma unroll 4
        for (int i = t; i < Blocks; i += 256) {
            const U4 raw = pairs[i];
            p = push_top2(p, __uint_as_float(raw[0]), int(raw[1]));
            p = push_top2(p, __uint_as_float(raw[2]), int(raw[3]));
        }
#pragma unroll
        for (int d = 32; d; d >>= 1) {
            const float as = __shfl_xor(p.s0, d, 64);
            const int ai = __shfl_xor(p.i0, d, 64);
            const float bs = __shfl_xor(p.s1, d, 64);
            const int bi = __shfl_xor(p.i1, d, 64);
            p = push_top2(p, as, ai);
            p = push_top2(p, bs, bi);
        }
        if (!lane) {
            sh_s[wave] = p.s0;
            sh_i[wave] = p.i0;
            sh_s[wave + 4] = p.s1;
            sh_i[wave + 4] = p.i1;
        }
    } else {
        float s0 = -__builtin_inff();
        int i0 = vocab;
        const auto* items = static_cast<const U2*>(in);
#pragma unroll 4
        for (int i = t; i < Blocks; i += 256) {
            const U2 raw = items[i];
            const float cs = __uint_as_float(raw[0]);
            const int ci = int(raw[1]);
            const bool take = wins(cs, ci, s0, i0);
            s0 = take ? cs : s0;
            i0 = take ? ci : i0;
        }
#pragma unroll
        for (int d = 32; d; d >>= 1) {
            const float cs = __shfl_xor(s0, d, 64);
            const int ci = __shfl_xor(i0, d, 64);
            const bool take = wins(cs, ci, s0, i0);
            s0 = take ? cs : s0;
            i0 = take ? ci : i0;
        }
        if (!lane) {
            sh_s[wave] = s0;
            sh_i[wave] = i0;
        }
    }
    __syncthreads();
    if (!t) {
        if constexpr (PairOut) {
            Top2 r{sh_s[0], sh_i[0], sh_s[4], sh_i[4]};
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                r = push_top2(r, sh_s[w], sh_i[w]);
                r = push_top2(r, sh_s[w + 4], sh_i[w + 4]);
            }
            *static_cast<U4*>(out) = U4{
                __float_as_uint(r.s0), unsigned(r.i0),
                __float_as_uint(r.s1), unsigned(r.i1)};
        } else {
            float s0 = sh_s[0];
            int i0 = sh_i[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float cs = sh_s[w];
                const int ci = sh_i[w];
                const bool take = wins(cs, ci, s0, i0);
                s0 = take ? cs : s0;
                i0 = take ? ci : i0;
            }
            *static_cast<U2*>(out) = U2{__float_as_uint(s0), unsigned(i0)};
        }
        __threadfence_system();
    }
}

inline void launch_half(const void* w0, const void* w1, const float* input,
                        void* scratch, top_detail::Best* host_out, bool pair, hipStream_t stream) {
    using namespace plane_detail;
    constexpr int qrows = vocab / 4;
    constexpr int n = width / 8;
    constexpr int blocks = (2 * qrows) / 16;
    static_assert(qrows == 65536 && n == 384 && blocks == 8192);
    static_assert(size_t(blocks) * sizeof(U4) <= size_t(qrows) * sizeof(float));
    auto* q0 = static_cast<const Pair*>(w0);
    auto* d0 = scale_tail(q0, qrows, n);
    auto* q1 = static_cast<const Pair*>(w1);
    auto* d1 = scale_tail(q1, qrows, n);
    auto* x = reinterpret_cast<const Inputs*>(input);
    if (pair) {
        streamed_pair_top<n, qrows, true><<<blocks, 256, 0, stream>>>(q0, d0, q1, d1, x, scratch);
        HIP_OK(hipGetLastError());
        finish_cta<blocks, true><<<1, 256, 0, stream>>>(scratch, host_out);
    } else {
        streamed_pair_top<n, qrows, false><<<blocks, 256, 0, stream>>>(q0, d0, q1, d1, x, scratch);
        HIP_OK(hipGetLastError());
        finish_cta<blocks, false><<<1, 256, 0, stream>>>(scratch, host_out);
    }
    HIP_OK(hipGetLastError());
}

inline int combine(const top_detail::Best* h0, const top_detail::Best* h1, bool pair, float& gap) {
    constexpr int half = vocab / 2;
    const top_detail::Best a0 = h0[0], a1 = h1[0];
    if (a0.id < 0 || a0.id >= half || a1.id < 0 || a1.id >= half ||
        !std::isfinite(a0.score) || !std::isfinite(a1.score))
        throw std::runtime_error("invalid draft scores");
    const int winner = a1.score > a0.score ? 1 : 0;
    const top_detail::Best top1 = winner ? a1 : a0;
    if (pair) {
        const top_detail::Best own = winner ? h1[1] : h0[1];
        const top_detail::Best other = winner ? a0 : a1;
        if (own.id < 0 || own.id >= half || own.id == top1.id || !std::isfinite(own.score))
            throw std::runtime_error("invalid draft scores");
        const bool other_wins = other.score > own.score || (other.score == own.score && winner == 1);
        const top_detail::Best top2 = other_wins ? other : own;
        gap = top1.score - top2.score;
    }
    return winner * half + top1.id;
}
} // namespace draft_relay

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
    // Opt-in D13 restart relay state (allocated only when NEMO_D13_RELAY=1 on mi50).
    static constexpr int relay_stride=8; // 64 bytes per GPU slot (distinct cachelines)
    const bool relay_enabled=d13_relay();
    hipEvent_t relay_ready{};
    float* relay_in=nullptr;
    top_detail::Best* relay_best=nullptr;
    long relay_top1=0, relay_pair=0, relay_steady=0;
    bool reported=false;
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
    void cleanup() noexcept {
        if (relay_ready) {
            (void)hipSetDevice(device[0]);
            (void)hipEventDestroy(relay_ready);
            relay_ready={};
        }
        if (relay_in) {
            (void)hipHostFree(relay_in);
            relay_in=nullptr;
            relay_best=nullptr;
        }
        for (int i=0;i<parts;++i) {
            if (part[i].stream) {
                (void)hipSetDevice(device[i]);
                (void)hipStreamDestroy(part[i].stream);
                part[i].stream={};
            }
        }
        if (pinned) {
            (void)hipHostFree(pinned);
            pinned=nullptr;
            best=nullptr;
        }
    }
    DraftHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages, const SplitHead* target) {
        if (!target) throw std::runtime_error("missing split head");
        if (relay_enabled) {
            if (!mi50_plan()) throw std::runtime_error("NEMO_D13_RELAY requires NEMO_DECODE_PLAN=mi50");
            if (!target->unit || !target->part[device[0]].w || !target->part[device[3]].w)
                throw std::runtime_error("NEMO_D13_RELAY requires a valid mi50 split head");
        }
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
        try {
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
            if (relay_enabled) {
                HIP_OK(hipSetDevice(device[0]));
                HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&relay_in),
                                     width*sizeof(float)+2*relay_stride*sizeof(*relay_best),
                                     hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
                relay_best=reinterpret_cast<top_detail::Best*>(relay_in+width);
                HIP_OK(hipEventCreateWithFlags(&relay_ready,hipEventDisableTiming));
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }
    void reset_stats() noexcept {
        relay_top1=relay_pair=relay_steady=0;
    }
    void report() {
        if (!relay_enabled || reported) return;
        reported=true;
        std::cerr<<"d13_relay enabled=1"
                 <<" calls="<<(relay_top1+relay_pair)
                 <<" top1="<<relay_top1
                 <<" pair="<<relay_pair
                 <<" steady="<<relay_steady<<'\n';
    }
    ~DraftHead() {
        report();
        cleanup();
    }
    int project_relay(const float* hidden, hipStream_t source) {
        HIP_OK(hipSetDevice(device[0]));
        relay_best[0].id=-1;
        relay_best[1].id=-1;
        relay_best[relay_stride].id=-1;
        relay_best[relay_stride+1].id=-1;
        // Relay hidden (already on GPU 0) to coherent host RAM for GPU 3;
        // GPU 0 reads hidden directly on source with zero CPU sync or H2D copy.
        move_rows(relay_in,hidden,width,hipMemcpyDeviceToHost,source);
        HIP_OK(hipEventRecord(relay_ready,source));
        HIP_OK(hipSetDevice(device[3]));
        HIP_OK(hipStreamWaitEvent(part[3].stream,relay_ready,0));
        move_rows(part[3].input,relay_in,width,hipMemcpyHostToDevice,part[3].stream);
        draft_relay::launch_half(extra[2].w,part[3].w,part[3].input,part[3].scores,
                                 relay_best+relay_stride,pair,part[3].stream);
        HIP_OK(hipSetDevice(device[0]));
        draft_relay::launch_half(part[0].w,extra[1].w,hidden,part[0].scores,
                                 relay_best,pair,source);
        HIP_OK(hipStreamSynchronize(source));
        HIP_OK(hipSetDevice(device[3]));
        HIP_OK(hipStreamSynchronize(part[3].stream));
        if (pair) ++relay_pair;
        else ++relay_top1;
        return draft_relay::combine(relay_best,relay_best+relay_stride,pair,gap);
    }
    int project(const float* hidden, hipStream_t source) {
        if (relay_enabled && restart) {
            int src_dev=-1;
            HIP_OK(hipGetDevice(&src_dev));
            if (src_dev!=device[0]) throw std::runtime_error("NEMO_D13_RELAY requires GPU 0 source stream");
            return project_relay(hidden,source);
        }
        if (relay_enabled) ++relay_steady;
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
