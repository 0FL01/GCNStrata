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

void selection(int blocks) {
    // Deliberately put the largest scores in future cells on some rows.
    constexpr int n=13;
    const int pos=4*blocks-n;
    std::mt19937 gen(123);
    std::vector<float> scores(n*blocks);
    std::vector<int> ids(n*Top);
    for(int r=0;r<n;r++) for(int b=0;b<blocks;b++) {
        scores[r*blocks+b]=r%4==0?0.f:r%4==1?float(gen()%17):r%4==2?float(b):float(gen()%100000)*.0001f;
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
    for(int r=0;r<n;r++) {
        int visible=(pos+r+1)/4;
        if(visible<=Top) continue;
        std::vector<int> expected(visible);
        std::iota(expected.begin(),expected.end(),0);
        std::stable_sort(expected.begin(),expected.end(),[&](int a,int b){
            return scores[r*blocks+a]>scores[r*blocks+b];
        });
        std::sort(expected.begin(),expected.begin()+Top);
        if(!std::equal(expected.begin(),expected.begin()+Top,ids.begin()+r*Top))
            throw std::runtime_error("QSA selector mismatch: blocks="+std::to_string(blocks)+" r="+std::to_string(r));
    }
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
    for(int b:{513,4096,4097,31999}) agnes::selection(b);
    for(int pos:{0,60,2046,2128}) agnes::attention(pos);
    std::puts("PASS QSA selection and attention");
}
