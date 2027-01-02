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

// Probe packed K/V and pooled YaRN index keys at the end of real windows.
// Compare a partial first block, a ring wrap and single vs batched appends.
void preparation(int pos,int n) {
    const int end=pos+n, first=pos/4, count=end/4-first;
    if(count<=0 || end>128000) throw std::invalid_argument("test window");
    std::mt19937 rnd(906);
    std::vector<float> q(n*Q*2*D),ik(n*IX),k(n*KV*D),v(k.size()),w(2*D+2*I),raw(Ring*I);
    for(auto* a:{&q,&ik,&k,&v,&w,&raw}) for(float& x:*a) x=(int(rnd()%4097)-2048)/1024.f;
    for(float& x:w) x*=.2f;
    std::fill_n(v.data(),64,0.f); // zero-scale plane
    Buffer<float> dq(q.size()),di(ik.size()),dk(k.size()),dv(v.size()),dw(w.size()),dr(raw.size()),dp(end/4*I);
    Buffer<Row> kv(end);
    State st{dr.p,kv.p,dp.p};
    Norms norms{dw.p,dw.p+D,dw.p+2*D,dw.p+2*D+I};
    dk.upload(k); dv.upload(v); dw.upload(w);
    auto run=[&](int tile) {
        dq.upload(q); di.upload(ik); dr.upload(raw);
        for(int i=0;i<n;i+=tile) {
            int m=std::min(n-i,tile);
            prepare<<<dim3(Q+KV+IQ+1,m),64>>>(st,pos+i,dq.p+i*Q*2*D,dk.p+i*KV*D,dv.p+i*KV*D,di.p+i*IX,norms);
            publish<<<std::min(Ring,m),I>>>(dr.p,di.p+i*IX,pos+i,m);
            check(hipGetLastError());
        }
        std::vector<Row> rows(n);
        std::vector<float> pooled(count*I);
        check(hipMemcpy(rows.data(),kv.p+pos,n*sizeof(Row),hipMemcpyDeviceToHost));
        check(hipMemcpy(pooled.data(),dp.p+first*I,count*I*4,hipMemcpyDeviceToHost));
        return std::pair{rows,pooled};
    };
    auto [rows,pooled]=run(1);
    auto [batch,other]=run(n);
    if(pooled!=other || std::memcmp(rows.data(),batch.data(),n*sizeof(Row)))
        throw std::runtime_error("QSA publish split");
    // Independent FP64 definition; device frequency and phase are FP32.
    auto norm=[&](double* a,const float* gamma,int width,int at) {
        double ss=0;
        for(int i=0;i<width;i++) ss+=a[i]*a[i];
        for(int i=0;i<width;i++) a[i]=a[i]*(1.+gamma[i])/std::sqrt(ss/width+1.e-6);
        for(int j=0;j<32;j++) {
            double ramp=std::clamp((j-14)/8.,0.,1.);
            double phi=at*std::pow(1.e7,-j/32.)*(1.-.75*ramp);
            double a0=a[j],a1=a[j+32],scale=1.+.1*std::log(4.);
            a[j]=(a0*std::cos(phi)-a1*std::sin(phi))*scale;
            a[j+32]=(a1*std::cos(phi)+a0*std::sin(phi))*scale;
        }
    };
    double err[3]={},den[3]={};
    auto add=[&](int j,double x,double ref){ err[j]+=(x-ref)*(x-ref); den[j]+=ref*ref; };
    for(int i=0;i<n*KV;i++) {
        double a[D];
        std::copy_n(k.data()+i*D,D,a);
        norm(a,w.data()+D,D,pos+i/KV);
        Head *key=&rows[i/KV].k[i%KV], *val=&rows[i/KV].v[i%KV];
        for(int j=0;j<D;j++) {
            add(0,key->code[j]*key->scale[j/64],a[j]);
            add(1,val->code[j]*val->scale[j/64],v[i*D+j]);
        }
    }
    for(int i=0;i<count;i++) {
        double a[I]={}; int start=4*(first+i);
        for(int t=start;t<start+4;t++) for(int j=0;j<I;j++)
            a[j]+=.25*(t<pos?raw[(t%Ring)*I+j]:ik[(t-pos)*IX+IQ*I+j]);
        norm(a,w.data()+2*D+I,I,start);
        for(int j=0;j<I;j++) add(2,pooled[i*I+j],a[j]);
    }
    for(int i=0;i<3;i++) err[i]=std::sqrt(err[i]/den[i]);
    std::printf("QSA prepare end=%d n=%d relative L2 k=%.7g v=%.7g pool=%.7g\n",end,n,err[0],err[1],err[2]);
    if(!(err[0]<.012 && err[1]<.006 && err[2]<.004)) throw std::runtime_error("QSA preparation");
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
    resident(bits,blocks,pos,n,out.p,nullptr);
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
    if(argc==2 && !std::strcmp(argv[1],"--bench")) { agnes::benchmark(); return 0; }
    if(argc!=1) { std::fprintf(stderr,"usage: qsa_test [--bench]\n"); return 2; }
    agnes::preparation(2045,8);
    agnes::preparation(127743,256);
    agnes::scoring();
    for(int b:{513,1023,1024,1025,4095,4096,4097,8192,8193,16384,16385,31999,32000}) agnes::selection(b);
    for(int pos:{0,60,2046,2128}) agnes::attention(pos);
    std::puts("PASS QSA selection and attention");
}
