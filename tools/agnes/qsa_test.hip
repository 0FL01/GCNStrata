// Standalone kernel test; do not link the engine or a second qsa.hip.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 tools/agnes/qsa_test.hip -o qsa_test
#include "../../src/agnes/qsa.hip"
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace agnes {
Mat Weights::mat(const std::string&) const { throw std::logic_error("unused"); }
const float* Weights::vec(const std::string&) const { throw std::logic_error("unused"); }
void fan(Run,const float*,std::initializer_list<Projection>) { throw std::logic_error("unused"); }
void linear(Run,Mat,const float*,float*) { throw std::logic_error("unused"); }

namespace {
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    ~Buffer() { (void)hipFree(p); }
    void upload(const std::vector<T>& v) {
        check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    void read(std::vector<T>& v) {
        check(hipMemcpy(v.data(),p,v.size()*sizeof(T),hipMemcpyDeviceToHost));
    }
};

// Rows up to 32K blocks stay in VGPRs; HBM is read once. Histogram copies are
// bank-aligned, so equal digits never add LDS conflicts.
constexpr int Resident=32*1024;
struct Cut { unsigned lo; int width,need,whole; };

template<int W>
__global__ void __launch_bounds__(1024) select_resident(const unsigned* all,int stride,
                                                       int pos,int* ids) {
    __shared__ int hist[256*32],sums[16];
    __shared__ unsigned bits[2][W*32];
    __shared__ Cut cut;
    int t=threadIdx.x,r=blockIdx.x,n=(pos+r+1)/4,lane=t&31;
    if(n<=Top) return;
    const unsigned* row=all+size_t(r)*stride;
    unsigned key[W];
#pragma unroll
    for(int i=0;i<W;i++) {
        int b=i*1024+t;
        unsigned v=row[min(b,n-1)];
        key[i]=b<n?v:0u;
    }

    unsigned lo=0;
    int width=31,need=Top,whole=0;
#pragma unroll 1
    for(int pass=0;;pass++) {
#pragma unroll
        for(int i=0;i<8;i++) hist[i*1024+t]=0;
        __syncthreads();
        int shift=max(width-8,0);
        if(pass==0) {
#pragma unroll
            for(int i=0;i<W;i++) {
                // Do not hoist all 32 histogram offsets into live ranges
                // spanning the refinement loop: the 1024-lane limit is 64 VGPR.
                unsigned x=key[i];
                asm volatile("" : "+v"(x));
                atomicAdd(&hist[digit(x)*32+lane],1);
            }
        } else {
#pragma unroll
            for(int i=0;i<W;i++) {
                unsigned x=key[i]-lo;           // wraps high below lo
                if(!(x>>width)) atomicAdd(&hist[int(x>>shift)*32+lane],1);
            }
        }
        __syncthreads();
        int d=255-(t&255),count=0;
        if(t<256) {
            // Rotate copies so 64 different bins do not read one bank.
#pragma unroll 4
            for(int c=0;c<32;c++) count+=hist[d*32+((c+t)&31)];
        }
        int inc=scan(count,sums);
        if(inc>=need && inc-count<need) {       // exactly one lane
            bool full=inc==need;
            bool edge=pass==0 && !full && (d==0 || d==255);
            if(edge) {
                cut.lo=0; cut.width=31; cut.need=Top;
            } else {
                cut.lo=pass?lo+(unsigned(d)<<shift):unsigned((121<<4)+d)<<19;
                cut.width=pass?shift:19;
                cut.need=need-(inc-count);
            }
            cut.whole=full;
        }
        __syncthreads();
        lo=cut.lo; width=cut.width; need=cut.need; whole=cut.whole;
        if(whole || width==0) break;            // group-uniform
    }

    // whole: take every key >= lo. Otherwise take keys > lo, plus the
    // first `need` keys equal to lo in block order.
    unsigned floor=whole?lo:lo+1;
#pragma unroll
    for(int i=0;i<W;i++) {
        unsigned long long g=__ballot(key[i]>=floor);
        unsigned long long e=__ballot(!whole && key[i]==lo);
        if((t&63)<2) {
            int j=i*32+(t>>6)*2+(t&1);
            bits[0][j]=(t&1)?unsigned(g>>32):unsigned(g);
            bits[1][j]=(t&1)?unsigned(e>>32):unsigned(e);
        }
    }
    __syncthreads();
    unsigned m=0,e=0;
    if(t<W*32) { m=bits[0][t]; e=bits[1][t]; }
    if(!whole) {
        int c=__popc(e);
        int before=scan(c,sums)-c;
        int keep=min(c,max(0,need-before));
        if(!keep) e=0;
        else for(int k=c;k>keep;k--) e&=~(0x80000000u>>__clz(e));
        m|=e;
    }
    int c=__popc(m);
    int off=scan(c,sums)-c;
    for(;m;m&=m-1) ids[r*Top+off++]=32*t+__ffs(m)-1;
}

void resident(const unsigned* scores,int stride,int pos,int n,int* out) {
    if(stride>Resident) throw std::runtime_error("too many blocks");
    if(stride<=4096) select_resident<4><<<n,1024>>>(scores,stride,pos,out);
    else if(stride<=8192) select_resident<8><<<n,1024>>>(scores,stride,pos,out);
    else if(stride<=16384) select_resident<16><<<n,1024>>>(scores,stride,pos,out);
    else select_resident<32><<<n,1024>>>(scores,stride,pos,out);
}

void selection(int blocks) {
    // Deliberately put the largest scores in future cells on some rows.
    constexpr int n=13;
    const int pos=4*blocks-n;
    std::mt19937 gen(123);
    std::vector<float> scores(n*blocks);
    std::vector<int> ids(n*Top);
    for(int r=0;r<n;r++) for(int b=0;b<blocks;b++) {
        float v=float(gen()%100000)*.0001f;
        if(r==0) v=0;
        if(r==1) v=float(gen()%17);
        if(r==2) v=float(b);
        if(r==3) v=1.f;
        if(r==4) v=b<511?1.f:0;
        if(r==5) v=1.e7f+(gen()%12);
        if(r==6) v*=1.e-6f;
        if(r==7) v=2.f+(b%64)*0x1p-22f;
        if(r==8) v=b>=512?0:1.e6f;
        if(r==9) v=0x1p-149f*(b%4);
        scores[r*blocks+b]=v;
    }
    Buffer<float> data(scores.size()); data.upload(scores);
    Buffer<int> out(ids.size());
    Buffer<Screen> ws(n);
    auto* bits=reinterpret_cast<unsigned*>(data.p);
    if(blocks>Tile) {
        dim3 grid((blocks+Tile-1)/Tile,n);
        histogram<<<grid,256>>>(bits,blocks,pos,ws.p);
        screen<<<grid,256>>>(bits,blocks,pos,ws.p);
    }
    select_blocks<<<n,1024>>>(bits,blocks,pos,blocks>Tile?ws.p:nullptr,out.p);
    check(hipGetLastError()); out.read(ids);
    std::vector<int> candidate(n*Top);
    check(hipMemset(out.p,0xa5,candidate.size()*4));
    resident(bits,blocks,pos,n,out.p);
    check(hipGetLastError()); out.read(candidate);
    for(int r=0;r<n;r++) {
        int visible=(pos+r+1)/4;
        if(visible<=Top) continue;
        std::vector<int> expected(visible);
        std::iota(expected.begin(),expected.end(),0);
        std::stable_sort(expected.begin(),expected.end(),[&](int a,int b){
            return scores[r*blocks+a]>scores[r*blocks+b];
        });
        std::sort(expected.begin(),expected.begin()+Top);
        if(!std::equal(expected.begin(),expected.begin()+Top,ids.begin()+r*Top) ||
           !std::equal(expected.begin(),expected.begin()+Top,candidate.begin()+r*Top))
            throw std::runtime_error("QSA selector mismatch: blocks="+std::to_string(blocks)+" r="+std::to_string(r));
    }
}

// The indexer compares each query head with a single compressed key,
// sums the four rectified inner products, and only then scales. Compare
// one- and four-query tiles, including future cells left untouched.
void scoring() {
    constexpr int n=7,blocks=2049,pos=blocks*4-n;
    std::mt19937 gen(771);
    std::vector<float> q(n*IX),k(blocks*I);
    for(auto* values:{&q,&k}) for(float& x:*values) x=(int(gen()%513)-256)/128.f;
    Buffer<float> query(q.size()),keys(k.size()); query.upload(q); keys.upload(k);
    std::vector<unsigned> a(n*blocks),b(a.size());
    Buffer<unsigned> out(a.size());
    for(int batch:{1,4}) {
        check(hipMemset(out.p,255,a.size()*4));
        dim3 grid((blocks+15)/16,(n+batch-1)/batch);
        if(batch==1) score<1><<<grid,256>>>(keys.p,query.p,pos,n,blocks,out.p);
        else score<4><<<grid,256>>>(keys.p,query.p,pos,n,blocks,out.p);
        check(hipGetLastError()); out.read(batch==1?a:b);
    }
    if(a!=b) throw std::runtime_error("QSA score batch drift");
    for(int r=0;r<n;r++) for(int j=0;j<blocks;j++) {
        unsigned word=a[r*blocks+j];
        if(j>=(pos+r+1)/4) {
            if(word!=~0u) throw std::runtime_error("future index key scored");
            continue;
        }
        float value; std::memcpy(&value,&word,4);
        double sum=0;
        for(int h=0;h<IQ;h++) {
            double dot=0;
            for(int d=0;d<I;d++) dot+=double(q[r*IX+h*I+d])*k[j*I+d];
            sum+=std::max(dot,0.);
        }
        if(!(std::abs(value-sum/std::sqrt(128.))<2.e-5)) throw std::runtime_error("QSA index score");
    }
}

// Previous schedule as a device control for the paired-cell kernel.
template<int Heads=G>
__global__ void __launch_bounds__(256) attend(const Row* rows,const float* qg,const int* ids,
                                              int pos,int chunks,Partial* parts) {
    int t=threadIdx.x,l=t&31,w=t/64,r=blockIdx.z,h0=blockIdx.y*Heads,g=h0/G,c0=blockIdx.x*Chunk;
    int visible=pos+r+1,blocks=visible/4;
    int width=min(Top,blocks)*4+(visible&3);
    int count=min(Chunk,width-c0);
    if(count<=0) return;
    Partial* out=parts+(r*chunks+blockIdx.x)*Q+h0;
    __shared__ int row[Chunk];
    __shared__ float query[Heads][D],prob[Heads][Chunk];
    if(t<count) {
        int cell=c0+t,b=cell/4;
        if(blocks>Top) b=b<Top?ids[r*Top+b]:blocks;
        row[t]=4*b+(cell&3);
    }
    // Flip the two float4 halves for alternate 32-channel groups to
    // separate concurrent LDS vector loads over the gfx906 banks.
#pragma unroll
    for(int h=0;h<Heads;h++) query[h][t^((t>>3)&4)]=qg[(r*Q+h0+h)*2*D+t];
    __syncthreads();
    for(int c=t/32;c<count;c+=8) {
        const Head& key=rows[row[c]].k[g];
        uint2 packed=*reinterpret_cast<const uint2*>(key.code+l*8);
        float sc=key.scale[l/8];
        float k[8];
#pragma unroll
        for(int j=0;j<8;j++) k[j]=float(int8_t((j<4?packed.x:packed.y)>>(8*(j&3))))*sc;
        float p[16]={};
#pragma unroll
        for(int h=0;h<Heads;h++) {
            const float* q=query[h]+l*8;
#pragma unroll
            for(int j=0;j<8;j++) p[h]=fmaf(k[j],q[j^(l&4)],p[h]);
        }
        float dot=reduce_heads(p,l);
        if(l<Heads) prob[l][c]=dot*(1.f/16);
    }
    __syncthreads();
    int lane=t&63;
#pragma unroll
    for(int h=w;h<Heads;h+=4) {
        float a=lane<count?prob[h][lane]:-3.402823466e38f;
        float peak=max64(a);
        float e=lane<count?__expf(a-peak):0.f;
        float sum=sum64(e);
        prob[h][lane]=e;
        if(!lane) { out[h].peak=peak; out[h].sum=sum; }
    }
    __syncthreads();
    // Every value byte is consumed by all twelve heads, each wave shares
    // its scale. Accumulation order is always increasing physical token ID.
    float acc[Heads]={};
#pragma unroll 2
    for(int c=0;c<count;c++) {
        const Head& val=rows[row[c]].v[g];
        float v=float(val.code[t])*val.scale[w];
#pragma unroll
        for(int h=0;h<Heads;h++) acc[h]=fmaf(prob[h][c],v,acc[h]);
    }
#pragma unroll
    for(int h=0;h<Heads;h++) out[h].value[t]=acc[h];
}

void attention(int pos) {
    constexpr int n=8;
    int chunks=(std::min(pos+n,Top*4+3)+Chunk-1)/Chunk;
    std::mt19937 gen(191);
    std::vector<Row> rows(pos+n);
    std::vector<float> qg(n*Q*2*D),result(n*Q*D);
    std::vector<int> ids(n*Top);
    for(auto& row:rows) for(int g=0;g<KV;g++) for(auto* a:{&row.k[g],&row.v[g]}) {
        for(auto& c:a->code) c=int(gen()%255)-127;
        for(auto& s:a->scale) s=(1+gen()%4)/256.f;
    }
    for(auto& q:qg) q=(int(gen()%129)-64)/32.f;
    for(int r=0;r<n;r++) {
        int blocks=(pos+r+1)/4;
        for(int i=0;i<Top;i++) ids[r*Top+i]=std::max(0,blocks-Top)+i;
    }
    Buffer<Row> kv(rows.size()); kv.upload(rows);
    Buffer<float> query(qg.size()),out(result.size()); query.upload(qg);
    Buffer<int> selected(ids.size()); selected.upload(ids);
    Buffer<Partial> parts(n*chunks*Q);
    attend<G><<<dim3(chunks,KV,n),256>>>(kv.p,query.p,selected.p,pos,chunks,parts.p);
    merge<<<dim3(Q,n),256>>>(parts.p,query.p,pos,chunks,out.p);
    check(hipGetLastError()); out.read(result);
    attend<6><<<dim3(chunks,KV*2,n),256>>>(kv.p,query.p,selected.p,pos,chunks,parts.p);
    merge<<<dim3(Q,n),256>>>(parts.p,query.p,pos,chunks,out.p);
    std::vector<float> alternate(result.size());
    check(hipGetLastError()); out.read(alternate);
    if(result!=alternate) throw std::runtime_error("QSA grouped-head parity");
    attend_fast<<<dim3(chunks,KV,n),256>>>(kv.p,query.p,selected.p,pos,chunks,parts.p);
    merge<<<dim3(Q,n),256>>>(parts.p,query.p,pos,chunks,out.p);
    check(hipGetLastError()); out.read(alternate);
    if(std::memcmp(result.data(),alternate.data(),result.size()*sizeof(float)))
        throw std::runtime_error("QSA fast parity: pos="+std::to_string(pos));
    for(int r=0;r<n;r++) for(int h=0;h<Q;h++) {
        const float* q=&qg[(r*Q+h)*2*D];
        const int end=pos+r+1,first=4*std::max(0,end/4-Top);
        double den=0,acc[D]={};
        for(int t=first;t<end;t++) {
            const Head &k=rows[t].k[h/G],&v=rows[t].v[h/G];
            double dot=0;
            for(int d=0;d<D;d++) dot+=q[d]*k.code[d]*k.scale[d/64];
            double weight=std::exp(dot/16);
            den+=weight;
            for(int d=0;d<D;d++) acc[d]+=weight*v.code[d]*v.scale[d/64];
        }
        for(int d=0;d<D;d++) {
            double ref=acc[d]/den/(1+std::exp(-double(q[D+d])));
            if(!(std::abs(result[(r*Q+h)*D+d]-ref)<2.e-5))
                throw std::runtime_error("QSA attention mismatch: pos="+std::to_string(pos)+" h="+std::to_string(h));
        }
    }
}

// Use visible scores from fresh index keys, not uniform random integers.
// Time phases separately and verify all top-512 rows, including partial tails.
void index_bench() {
    hipEvent_t start,stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    std::mt19937 gen(1906);
    for(int end:{8192,16513,65536,127999}) for(int n:{1,8,256}) {
        const int pos=end-n, stride=end/4;
        std::normal_distribution<float> dist(0.f,1.f);
        std::vector<float> q(n*IX),k(stride*I);
        for(auto* values:{&q,&k}) for(float& x:*values) x=dist(gen);
        Buffer<float> query(q.size()),keys(k.size()); query.upload(q); keys.upload(k);
        std::vector<unsigned> a(n*stride),b(a.size());
        std::vector<int> sorted(n*Top),expected(n*Top);
        Buffer<unsigned> scores(a.size());
        Buffer<int> ids(sorted.size());
        Buffer<Screen> ws(n);
        auto launch=[&](int phase) {
            if(phase==3) return resident(scores.p,stride,pos,n,ids.p);
            if(phase<2) {
                dim3 grid((stride+15)/16,n<4?n:(n+3)/4);
                if(n<4) {
                    if(!phase) score<1><<<grid,256>>>(keys.p,query.p,pos,n,stride,scores.p);
                    else score<1,true><<<grid,256>>>(keys.p,query.p,pos,n,stride,scores.p);
                } else {
                    if(!phase) score<4><<<grid,256>>>(keys.p,query.p,pos,n,stride,scores.p);
                    else score<4,true><<<grid,256>>>(keys.p,query.p,pos,n,stride,scores.p);
                }
            } else {
                if(stride>Tile) {
                    dim3 grid((stride+Tile-1)/Tile,n);
                    histogram<<<grid,256>>>(scores.p,stride,pos,ws.p);
                    screen<<<grid,256>>>(scores.p,stride,pos,ws.p);
                }
                select_blocks<<<n,1024>>>(scores.p,stride,pos,stride>Tile?ws.p:nullptr,ids.p);
            }
        };
        for(int mode=0;mode<2;mode++) {
            check(hipMemset(scores.p,0xa5,a.size()*4));
            launch(mode); check(hipGetLastError()); scores.read(mode?b:a);
        }
        if(a!=b) throw std::runtime_error("QSA index score parity");
        launch(2); check(hipGetLastError()); ids.read(expected);
        for(int r=0;r<n;r++) {
            std::vector<int> order((pos+r+1)/4);
            std::iota(order.begin(),order.end(),0);
            std::partial_sort(order.begin(),order.begin()+Top,order.end(),[&](int i,int j){
                auto x=a[r*stride+i],y=a[r*stride+j]; return x==y?i<j:x>y;
            });
            std::sort(order.begin(),order.begin()+Top);
            if(!std::equal(order.begin(),order.begin()+Top,expected.begin()+r*Top))
                throw std::runtime_error("index benchmark CPU top512");
        }
        launch(3); check(hipGetLastError()); ids.read(sorted);
        if(sorted!=expected) throw std::runtime_error("QSA resident parity");
        const int phases=4, runs=n==1?50:n==8?20:3;
        std::vector<float> us[phases];
        for(int i=0;i<9;i++) for(int j=0;j<phases;j++) {
            int mode=(i+j)%phases;
            launch(mode); check(hipEventRecord(start));
            for(int r=0;r<runs;r++) launch(mode);
            check(hipEventRecord(stop)); check(hipGetLastError()); check(hipEventSynchronize(stop));
            float ms; check(hipEventElapsedTime(&ms,start,stop)); us[mode].push_back(ms*1000/runs);
        }
        std::printf("PASS index end=%d n=%d medians_us",end,n);
        for(auto& x:us) { std::sort(x.begin(),x.end()); std::printf(" %.3f",x[4]); }
        std::puts("");
    }
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
}

// Time attend alone, but verify both the chunk outputs and the gated merge.
void benchmark() {
    constexpr int end=127999,chunks=33;
    std::mt19937 gen(907);
    std::vector<Row> rows(end);
    for(auto& row:rows) for(int g=0;g<KV;g++) for(auto* a:{&row.k[g],&row.v[g]}) {
        for(auto& c:a->code) c=int(gen()%255)-127;
        for(auto& s:a->scale) s=(1+gen()%1000)*.000013f;
    }
    Buffer<Row> kv(rows.size()); kv.upload(rows);
    hipEvent_t start,stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    for(int n:{1,8,128}) {
        const int pos=end-n;
        std::vector<float> qg(n*Q*2*D);
        for(auto& q:qg) q=(int(gen()%2001)-1000)*.0017f;
        std::vector<int> ids(n*Top);
        for(int r=0;r<n;r++) {
            std::vector<int> pool((pos+r+1)/4);
            std::iota(pool.begin(),pool.end(),0);
            std::shuffle(pool.begin(),pool.end(),gen);
            std::sort(pool.begin(),pool.begin()+Top);
            std::copy_n(pool.begin(),Top,ids.begin()+r*Top);
        }
        Buffer<float> query(qg.size()),out(n*Q*D); query.upload(qg);
        Buffer<int> selected(ids.size()); selected.upload(ids);
        Buffer<Partial> parts(n*chunks*Q);
        auto launch=[&](bool fast) {
            if(fast) attend_fast<<<dim3(chunks,KV,n),D>>>(kv.p,query.p,selected.p,pos,chunks,parts.p);
            else attend<G><<<dim3(chunks,KV,n),D>>>(kv.p,query.p,selected.p,pos,chunks,parts.p);
        };
        std::vector<Partial> ref(n*chunks*Q),alt(ref.size());
        std::vector<float> result(n*Q*D),other(result.size());
        for(bool fast:{false,true}) {
            // Some rows have no trailing chunk. Compare untouched slots too.
            check(hipMemset(parts.p,0xa5,ref.size()*sizeof(Partial)));
            launch(fast);
            check(hipGetLastError()); parts.read(fast?alt:ref);
            merge<<<dim3(Q,n),D>>>(parts.p,query.p,pos,chunks,out.p);
            check(hipGetLastError()); out.read(fast?other:result);
        }
        if(std::memcmp(ref.data(),alt.data(),ref.size()*sizeof(Partial)) ||
           std::memcmp(result.data(),other.data(),result.size()*sizeof(float)))
            throw std::runtime_error("QSA benchmark bitwise mismatch n="+std::to_string(n));
        const int reps=n==1?100:n==8?30:5;
        std::vector<float> us[2];
        for(int round=0;round<6;round++) for(int arm=0;arm<2;arm++) {
            bool fast=(round+arm)&1;
            launch(fast);
            check(hipEventRecord(start));
            for(int j=0;j<reps;j++) launch(fast);
            check(hipEventRecord(stop)); check(hipGetLastError());
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms,start,stop));
            us[fast].push_back(ms*1000/reps);
        }
        for(auto& times:us) std::sort(times.begin(),times.end());
        float base=(us[0][2]+us[0][3])*.5f,fast=(us[1][2]+us[1][3])*.5f;
        std::printf("attend n=%d end=%d bitwise=PASS ref_us=%.3f fast_us=%.3f speedup=%.3fx\n",
                    n,end,base,fast,base/fast);
    }
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
}
} // namespace
} // namespace agnes

int main(int argc,char** argv) {
    if(argc==2 && !std::strcmp(argv[1],"--index")) { agnes::index_bench(); return 0; }
    if(argc==2 && !std::strcmp(argv[1],"--bench")) { agnes::benchmark(); return 0; }
    if(argc!=1) { std::fprintf(stderr,"usage: qsa_test [--bench]\n"); return 2; }
    agnes::scoring();
    for(int b:{513,1023,1024,1025,4095,4096,4097,8192,8193,16384,16385,31999,32000}) agnes::selection(b);
    for(int pos:{0,60,2046,2128}) agnes::attention(pos);
    std::puts("PASS QSA selection and attention");
}
