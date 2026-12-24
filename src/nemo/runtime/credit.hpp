#pragma once
// Included inside nemo. Lab replay for t2-credit: the log-probability, under
// the installed gate, of IDs that an ordinary T=1 request already sampled.

// Many hidden rows per read of the split LM head. Every FP32 operation matches
// q8_plane's streamed<384>: the same octet dots, 64 lane chains and lane tree.
// unit_draw::reduce then gives the tile masses unchanged, and the host adds
// them in pick's order, so log P has the same bits as the scalar path.
namespace credit_batch {
using plane_detail::Pair;
using plane_detail::Octet;
using plane_detail::Inputs;
constexpr int rows=SplitHead::rows, tiles=rows/unit_draw::size, octets=width/8;
constexpr int cap=128; // hidden rows per host synchronization
static_assert(octets%64==0 && rows%16==0 && tiles%4==0);

// Four vocabulary rows by T hidden rows per wave. The four waves share one
// stripe of inputs in LDS; weights are read once per T hidden rows.
template<int T>
__global__ void __launch_bounds__(256) project(const Pair* __restrict__ q, const uint32_t* __restrict__ d,
        const Inputs* __restrict__ x, float* __restrict__ y, int n) {
    constexpr int R=4, U=T*R, share=64/U;
    static_assert(T%4==0 && U<=64 && 64%U==0);
    __shared__ Inputs stripe[T*64];
    const int id=threadIdx.x, lane=id%64, row=R*(blockIdx.x*4+id/64), first=blockIdx.y*T;
    q+=(row/2)*octets;
    d+=(row/2)*(octets/4);
    float acc[U]={};
#pragma unroll 1
    for (int k=0;k<octets;k+=64) {
        Octet code[R];
        __half stored[R];
        plane_detail::load_pairs(q,d,octets,0,k+lane,code,stored);
        Inputs next[T/4];
#pragma unroll
        for (int i=0;i<T/4;++i) {
            const int at=id+256*i, t=first+at/64;
            next[i]=x[(t<n ? t : first)*octets+k+at%64];
        }
        __syncthreads(); // every wave has finished with the previous stripe
#pragma unroll
        for (int i=0;i<T/4;++i) stripe[id+256*i]=next[i];
        __syncthreads();
        float v[R][8], scale[R];
#pragma unroll
        for (int r=0;r<R;++r) {
            scale[r]=__half2float(stored[r]);
#pragma unroll
            for (int j=0;j<8;++j) v[r][j]=float(code[r][j]);
        }
#pragma unroll
        for (int t=0;t<T;++t) {
            const Inputs a=stripe[t*64+lane];
            float dot[R]={};
#pragma unroll
            for (int j=0;j<8;++j) {
#pragma unroll
                for (int r=0;r<R;++r) dot[r]=fmaf(v[r][j],a[j],dot[r]);
            }
#pragma unroll
            for (int r=0;r<R;++r) acc[t*R+r]=fmaf(scale[r],dot[r],acc[t*R+r]);
        }
    }
    // reduce_first's tree (partners 32, 16, 8, 4, 2, 1), but each lane ends
    // with a different output instead of reducing all of them into lane 0.
    const bool upper=lane&32;
#pragma unroll
    for (int i=0;i<U/2;++i) {
        const float send=upper ? acc[i] : acc[i+U/2];
        acc[i]=(upper ? acc[i+U/2] : acc[i])+__shfl_xor(send,32,64);
    }
    const float z=q8i::scatter<32,U/2>(acc,lane);
    const int u=lane/share, t=first+u/R;
    if (!(lane%share) && t<n) y[size_t(t)*rows+row+u%R]=z;
}

__global__ void pick_logits(const float* scores, const int* ids, float* out, int n, int shard) {
    const int t=threadIdx.x;
    if (t<n && ids[t]/rows==shard) out[t]=scores[size_t(t)*rows+ids[t]%rows];
}

enum class Mode { Scalar, Batch, Check };
inline Mode mode() {
    static const Mode value=[] {
        const char* p=std::getenv("NEMO_CREDIT_SCORE");
        const std::string_view name=p?p:"scalar";
        if(name=="scalar") return Mode::Scalar;
        if(name=="batch") return Mode::Batch;
        if(name=="check") return Mode::Check;
        throw std::runtime_error("invalid NEMO_CREDIT_SCORE");
    }();
    return value;
}

struct Result { float logit[cap]; unit_draw::Tile tile[cap*tiles]; };
struct Host { int ids[cap]; Result part[4]; };

// Device memory is borrowed from each stage's batch workspace. That is idle
// here: forward() fences every stage and the MTP append, and each block
// rewrites what it reads. Only the pinned receipts (3 MiB) are allocated.
struct Scorer {
    static_assert((size_t(cap)*(rows+width))*sizeof(float)+sizeof(Result)<=scratch_words*sizeof(float));
    Host* host=nullptr;
    Scorer() {
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),sizeof(Host),hipHostMallocPortable|hipHostMallocCoherent));
    }
    ~Scorer() { (void)hipHostFree(host); }
    Scorer(const Scorer&)=delete;
    Scorer& operator=(const Scorer&)=delete;
    static Scorer& get() { static Scorer scorer; return scorer; }

    template<int T> static void launch(const SplitHead::Part& p, const float* x, float* y, int n) {
        auto* q=static_cast<const Pair*>(p.w);
        project<T><<<dim3(rows/16,(n+T-1)/T),256,0,p.stream>>>(
            q,plane_detail::scale_tail(q,rows,octets),reinterpret_cast<const Inputs*>(x),y,n);
        HIP_OK(hipGetLastError());
    }
    // hidden: n contiguous pinned rows. hidden[j] predicts ids[j].
    void run(Session& s, const float* hidden, const int* ids, int n) {
        if (n<1 || n>cap) throw std::runtime_error("invalid credit tile");
        std::copy_n(ids,n,host->ids);
        const size_t receipt=sizeof(Result::logit)+size_t(n)*tiles*sizeof(unit_draw::Tile);
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            const auto& p=s.split->part[d];
            float* y=s.stages[d]->scratch;
            float* x=y+size_t(cap)*rows;
            auto* out=reinterpret_cast<Result*>(x+size_t(cap)*width);
            HIP_OK(hipMemcpyAsync(x,hidden,size_t(n)*width*sizeof(float),hipMemcpyHostToDevice,p.stream));
            const int full=n/16*16, rest=n-full;
            const float* tail=x+size_t(full)*width;
            float* tail_y=y+size_t(full)*rows;
            if (full) launch<16>(p,x,y,full);
            if (rest>8) launch<16>(p,tail,tail_y,rest);
            else if (rest>4) launch<8>(p,tail,tail_y,rest);
            else if (rest) launch<4>(p,tail,tail_y,rest);
            unit_draw::reduce<<<n*tiles/4,256,0,p.stream>>>(y,out->tile,0);
            HIP_OK(hipGetLastError());
            pick_logits<<<1,cap,0,p.stream>>>(y,host->ids,out->logit,n,d);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(host->part+d,out,receipt,hipMemcpyDeviceToHost,p.stream));
        }
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(s.split->part[d].stream));
        }
    }
    // False if any tile of row j needs the scalar path (as unit_projection).
    bool logp(int j, double& out) const {
        double mass=0;
        for (const auto& part:host->part)
            for (int i=j*tiles;i<(j+1)*tiles;++i) {
                const auto& t=part.tile[i];
                if (t.id<0 || t.id/unit_draw::size!=i) return false;
                mass+=t.mass;
            }
        const int id=host->ids[j];
        out=host->part[id/rows].logit[j]-std::log(mass);
        return true;
    }
    // Tiles of row j that differ from the scalar projection now in head.unit.
    int differ(const SplitHead& head, int j) const {
        int bad=0;
        for (int d=0;d<4;++d) for (int i=0;i<tiles;++i) {
            const auto &a=host->part[d].tile[j*tiles+i], &b=head.unit[d*tiles+i];
            bad+=std::memcmp(&a.mass,&b.mass,sizeof(a.mass)) || std::memcmp(&a.before,&b.before,sizeof(a.before)) ||
                 std::memcmp(&a.peak,&b.peak,sizeof(a.peak)) || a.id-j*rows!=b.id-d*rows;
        }
        return bad;
    }
};
} // namespace credit_batch

// Appends the IDs exactly as prefill does and never draws a token.
// Process options, read only here (GA/GS already require NEMO_CREDIT_LAB=1):
//   NEMO_CREDIT_SCORE=scalar|batch|check   default scalar. check scores every
//       row both ways and fails the process unless all tiles and log P agree.
//   NEMO_CREDIT_TIMES=1   one stderr line per GS; check always prints it.
struct CreditReplay {
    using Clock=std::chrono::steady_clock;
    long rows=0;
    double logp=0;
    Stage::CreditTrace gate;

    static double score(Session& s,const float* hidden,int id) {
        auto& head=*s.split;
        head.project_host(hidden);
        if(head.current) {
            float x;
            const int d=id/head.rows;
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemcpy(&x,head.part[d].scores+id%head.rows,sizeof(x),hipMemcpyDeviceToHost));
            double mass=0;
            for(int i=0;i<unit_draw::count;++i) mass+=head.unit[i].mass;
            return x-std::log(mass);
        }
        // Special tiles have no certified mass; use the full scores.
        static std::vector<float> all(vocab);
        head.gather(all.data());
        const double top=*std::max_element(all.begin(),all.end());
        double mass=0;
        for(double x:all) mass+=std::exp(x-top);
        return all[id]-top-std::log(mass);
    }

    // Aggregates only: nothing here identifies a token or its position.
    struct Audit {
        long special=0, kinds=0, values=0, tiles=0, tile_rows=0;
        double worst=0, batch=0, scalar=0;
        bool exact() const { return !kinds && !values && !tiles; }
    };
    struct Times { double forward=0, batch=0, scalar=0; };
    static double since(Clock::time_point t) {
        return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    }

    // hidden[j] predicts ids[j]. True if the split head was used, so that its
    // buffers no longer describe the committed tip.
    bool score_rows(Session& s,const float* hidden,const int* ids,int n,Audit& audit,Times& ms) {
        const auto mode=credit_batch::mode();
        auto& head=*s.split;
        bool touched=false;
        const auto scalar=[&](int j) {
            const auto begun=Clock::now();
            head.anticipate=true;
            const double x=score(s,hidden+size_t(j)*width,ids[j]);
            head.anticipate=false;
            touched=true;
            ms.scalar+=since(begun);
            return x;
        };
        if(mode==credit_batch::Mode::Scalar) {
            for(int j=0;j<n;++j) {
                logp+=scalar(j);
                audit.special+=!head.current;
            }
            return touched;
        }
        auto& batch=credit_batch::Scorer::get();
        std::array<double,credit_batch::cap> value;
        std::array<bool,credit_batch::cap> plain;
        for(int at=0;at<n;at+=credit_batch::cap) {
            const int count=std::min(credit_batch::cap,n-at);
            const auto begun=Clock::now();
            batch.run(s,hidden+size_t(at)*width,ids+at,count);
            for(int j=0;j<count;++j) plain[j]=batch.logp(j,value[j]);
            ms.batch+=since(begun);
            for(int j=0;j<count;++j) {
                audit.special+=!plain[j];
                if(mode==credit_batch::Mode::Batch) {
                    logp+=plain[j] ? value[j] : scalar(at+j);
                    continue;
                }
                const double want=scalar(at+j);
                logp+=want;
                if(plain[j]!=head.current) { ++audit.kinds; continue; }
                if(!plain[j]) continue; // both would take the full-score path
                const int bad=batch.differ(head,j);
                audit.tiles+=bad;
                audit.tile_rows+=bad>0;
                audit.values+=std::memcmp(&value[j],&want,sizeof(want))!=0;
                audit.batch+=value[j];
                audit.scalar+=want;
                const double gap=std::abs(value[j]-want);
                if(!(gap<=audit.worst)) audit.worst=gap;
            }
        }
        return touched;
    }

    // args_saved as in serve: live decode checkpoints after the first [ARGS],
    // where the client's next prompt usually diverges from the sampled IDs.
    static CreditReplay run(Session& s,const Tokens& ids,bool scored,bool& args_saved) {
        static const bool report=[] {
            const char* p=std::getenv("NEMO_CREDIT_TIMES");
            return p && p[0]=='1' && !p[1];
        }();
        const auto begun=Clock::now();
        const auto mode=credit_batch::mode();
        CreditReplay out;
        Audit audit;
        Times ms;
        auto& stage=*s.stages[1];
        std::vector<float> first(width);
        s.discard();
        stage.credit_trace={};
        for(size_t at=0;at<ids.size();) {
            const auto begin=ids.begin()+at;
            int n=int(std::min(ids.size()-at,size_t(s.chunk)));
            if(!args_saved) {
                auto hit=std::find(begin,begin+n,s.args_id);
                if(hit!=begin+n) n=int(hit-begin)+1;
            }
            // previous[j] predicts begin[j], but commit() replaces row 0 with
            // the new tip. Put the old row back for scoring only.
            if(scored) {
                std::copy_n(s.previous,width,first.begin());
                s.split->anticipate=false;
            }
            const auto forward=Clock::now();
            s.forward(&*begin,n);
            ms.forward+=since(forward);
            if(scored) {
                std::swap_ranges(first.begin(),first.end(),s.previous);
                const bool touched=out.score_rows(s,s.previous,&*begin,n,audit,ms);
                std::swap_ranges(first.begin(),first.end(),s.previous);
                if(touched) s.device_winner=s.split->project_host(s.previous);
            }
            if(!args_saved && begin[n-1]==s.args_id) { args_saved=true; s.save(); }
            out.rows+=n;
            at+=n;
        }
        out.gate=stage.credit_trace;
        const bool check=scored && mode==credit_batch::Mode::Check;
        if(report || check) {
            constexpr const char* names[]={"scalar","batch","check"};
            const double total=since(begun);
            std::ostringstream line;
            line<<"credit score="<<(scored ? names[int(mode)] : "none")<<" rows="<<out.rows<<" special="<<audit.special;
            if(check) line<<" exact="<<audit.exact();
            line<<" forward_ms="<<ms.forward<<" batch_ms="<<ms.batch<<" scalar_ms="<<ms.scalar
                <<" other_ms="<<total-ms.forward-ms.batch-ms.scalar<<" total_ms="<<total<<'\n';
            std::cerr<<line.str();
        }
        if(check && !audit.exact()) {
            std::ostringstream what;
            what.precision(17);
            what<<"credit batch differs from scalar: rows="<<out.rows<<" special="<<audit.special
                <<" kind_rows="<<audit.kinds<<" logp_rows="<<audit.values<<" tile_rows="<<audit.tile_rows
                <<" tiles="<<audit.tiles<<" max_abs_logp="<<audit.worst
                <<" sum_batch="<<audit.batch<<" sum_scalar="<<audit.scalar;
            throw std::runtime_error(what.str());
        }
        if(!std::isfinite(out.logp) || !std::isfinite(out.gate.sum) || !std::isfinite(out.gate.square))
            throw std::runtime_error("nonfinite credit score");
        return out;
    }
};
