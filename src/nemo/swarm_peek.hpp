#pragma once

// Included inside nemo after Session. One instance per concurrent lane, owned
// by the S2 worker. No GPU work, target score writes, sampler or RNG access.
// Seed from committed IDs on admission; rebuild after rewind or a skipped row.
class SwarmPeek {
    static constexpr int blocks=width/32, fixed=320, recent=64, window=8192;
    struct alignas(64) Row {
        signed char q[width];
        float scale[blocks];
    };
    const unsigned char* weights;
    const float* gain;
    float read[3];
    std::unique_ptr<Row[]> rows{new Row[fixed+recent+1]};
    std::array<int,fixed+recent+1> ids;
    std::vector<int> slot;
    std::array<int,window> history;
    int tail=0, size=0, cursor=0;
    std::array<float,width> last{}, correction{};
    int pairs=0;

    void fill(int at,int id) {
        static_assert(sizeof(QBlock)==34 && wide==3*width && width%32==0);
        if(ids[at]>=0) slot[ids[at]]=-1;
        slot[id]=at; ids[at]=id;
        auto& dst=rows[at];
        auto* src=weights+size_t(id)*blocks*sizeof(QBlock);
        for(int b=0;b<blocks;++b) {
            QBlock block;
            std::memcpy(&block,src+b*sizeof(block),sizeof(block));
            dst.scale[b]=__half2float(block.d);
            std::memcpy(dst.q+32*b,block.q,32);
        }
    }
    void append(int id) {
        history[tail]=id;
        tail=(tail+1)%window;
        size=std::min(window,size+1);
        if(slot[id]<0) {
            fill(fixed+cursor,id);
            cursor=(cursor+1)%recent;
        }
    }
    // Most recent longest suffix, including overlapping copies. The extra
    // row lets a rare name compete even when it has fallen out of the ring.
    int continuation(int& length) const {
        auto back=[&](int i){return history[(tail+window-1-i)%window];};
        int id=-1;
        for(int d=1;d+length<size && length<12;++d) {
            if(back(d)!=back(0)) continue;
            int n=1;
            while(n<12 && d+n<size && back(d+n)==back(n)) ++n;
            if(n>length) {length=n;id=back(d-1);}
        }
        return id;
    }
    // Keep eight independent accumulators even under -fno-fast-math. Only
    // this advisory CPU lens changes reduction order, not the folded head.
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__)
    __attribute__((target("avx2,fma")))
#endif
    static float dot(const Row& row,const float* x) {
        using Vec=float __attribute__((vector_size(32)));
        Vec sum{};
        for(int b=0;b<blocks;++b) {
            Vec part{};
#pragma GCC unroll 4
            for(int j=0;j<32;j+=8) {
                Vec v;
                std::memcpy(&v,x+32*b+j,sizeof(v));
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
                // GCC scalarizes byte-to-float vectors. Only low eight bytes
                // consumed; last load can overlap scale within the same Row.
                using Bytes=char __attribute__((vector_size(16)));
                Bytes q;
                std::memcpy(&q,reinterpret_cast<const char*>(&row)+32*b+j,sizeof(q));
                part+=__builtin_convertvector(__builtin_ia32_pmovsxbd256(q),Vec)*v;
#else
                using Bytes=signed char __attribute__((vector_size(8)));
                Bytes q;
                std::memcpy(&q,row.q+32*b+j,sizeof(q));
                part+=__builtin_convertvector(q,Vec)*v;
#endif
            }
            sum+=part*row.scale[b];
        }
        float result=0;
        for(int i=0;i<8;++i) result+=sum[i];
        return result;
    }
public:
    struct Offer {
        int id=-1;
        float gap=0; // restricted, copy-adjusted logit gap, NOT a probability
        int match=0; // matched suffix length if its continuation won
    };
    SwarmPeek(const Model& model,const std::vector<int>& prefix):
        weights(static_cast<const unsigned char*>(model.data("output.weight"))),
        gain(static_cast<const float*>(model.data("output_norm.weight"))),slot(vocab,-1) {
        const auto* w=static_cast<const float*>(model.data("output_wide_read.weight"));
        for(int i=0;i<3;++i) read[i]=1.f/(1.f+std::exp(-w[i]));
        ids.fill(-1);
        std::vector<int> freq(vocab), unique;
        const size_t start=prefix.size()>window ? prefix.size()-window : 0;
        for(size_t i=start;i<prefix.size();++i) {
            int id=prefix[i];
            if(id<0 || id>=vocab) throw std::invalid_argument("invalid peek prefix");
            if(!freq[id]++) unique.push_back(id);
        }
        std::stable_sort(unique.begin(),unique.end(),[&](int a,int b){return freq[a]>freq[b];});
        int n=0;
        for(int id:unique) {
            if(n==fixed-64) break;
            fill(n++,id);
        }
        // Tekken merge order as a cheap general prior, no literal token list.
        const auto& ascii=model.ascii_tokens();
        // Skip the ASCII-tagged control prefix.
        int begin=int(std::find(ascii.begin(),ascii.end(),0)-ascii.begin());
        for(int id=begin;id<vocab && n<fixed;++id)
            if(ascii.at(id) && slot[id]<0) fill(n++,id);
        // Seed history without faulting in every unique prompt weight.
        size=int(prefix.size()-start); tail=size%window;
        std::copy_n(prefix.begin()+start,size,history.begin());
        int at=fixed+recent;
        for(size_t i=prefix.size();i>start && at>fixed;) {
            int id=prefix[--i];
            if(slot[id]<0) fill(--at,id);
        }
    }

    // Once per actual S2 row, AFTER its D2H fence. `id` is that row's
    // input, not yet in history. Optional previous = S3 normalized hidden
    // for the preceding row, still stable until S3 overwrites it. Pass null
    // if unavailable. All pointers borrowed only during this call.
    Offer operator()(int id,const float* edge,const float* previous=nullptr) {
        if(id<0 || id>=vocab || !edge) throw std::invalid_argument("invalid peek row");
        if(ids.back()>=0) {slot[ids.back()]=-1;ids.back()=-1;}
        append(id);
        int length=0;
        int copy=continuation(length);
        if(copy>=0 && slot[copy]<0) fill(fixed+recent,copy);
        // Estimate the common late-layer shift from earlier paired rows.
        // Shrink the estimate toward zero at startup; never use future rows.
        if(previous && pairs) {
            float rate=1.f/std::min(32,pairs+7);
            for(int i=0;i<width;++i) correction[i]+=rate*(previous[i]-last[i]-correction[i]);
        }
        pairs=std::min(pairs+1,32);
        float ss=0;
        for(int i=0;i<width;++i) {
            float a=edge[i]*read[0]+edge[i+width]*read[1]+edge[i+2*width]*read[2];
            last[i]=a; ss+=a*a;
        }
        float inv=1.f/std::sqrt(ss/width+1e-5f);
        alignas(64) float x[width];
        for(int i=0;i<width;++i) {
            last[i]*=inv*gain[i];
            x[i]=last[i]+correction[i];
        }
        float best=-std::numeric_limits<float>::infinity(), second=best;
        int winner=-1;
        for(int i=0;i<int(ids.size());++i) {
            if(ids[i]<0) continue;
            float score=dot(rows[i],x);
            if(ids[i]==copy) score+=float(std::min(5,length-1));
            if(score>best) {second=best;best=score;winner=ids[i];}
            else if(score>second) second=score;
        }
        if(!std::isfinite(best-second)) return {};
        return {winner,best-second,winner==copy ? length : 0};
    }
};
