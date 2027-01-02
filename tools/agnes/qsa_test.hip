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
    attend<<<dim3(chunks,KV,n),256>>>(kv.p,query.p,selected.p,pos,chunks,parts.p);
    merge<<<dim3(Q,n),256>>>(parts.p,query.p,pos,chunks,out.p);
    check(hipGetLastError()); out.read(result);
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
} // namespace
} // namespace agnes

int main() {
    for(int b:{513,4096,4097,31999}) agnes::selection(b);
    for(int pos:{0,60,2046,2128}) agnes::attention(pos);
    std::puts("PASS QSA selection and attention");
}
