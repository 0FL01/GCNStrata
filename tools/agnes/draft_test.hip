// Hardware controls for the Dyluhn conditional walk and the noncausal suffix.
#include "../../src/agnes/draft.hip"
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace agnes {
Mat Weights::mat(const std::string&) const { throw std::logic_error("unused"); }
const float* Weights::vec(const std::string&) const { throw std::logic_error("unused"); }
void linear(Run,Mat,const float*,float*) { throw std::logic_error("unused"); }
namespace {
template<class T> T* device(size_t count) {
    T* p=nullptr;
    check(hipMalloc(reinterpret_cast<void**>(&p),count*sizeof(T)));
    check(hipMemset(p,0,count*sizeof(T)));
    return p;
}
template<class T> void upload(T* p,const T* a,size_t n) {
    check(hipMemcpy(p,a,n*sizeof(T),hipMemcpyHostToDevice));
}
void selection(State* s) {
    constexpr int n=7,anchor=42;
    auto pred=device<uint16_t>(size_t(V)*256),succ=device<uint16_t>(size_t(V)*256);
    std::vector<float> logits(n*V,-100.0f);
    int candidates[n][16],expected[n];
    const uint16_t one=0x3f80,two=0x4000;
    for(int t=0;t<n;t++) {
        std::fill(logits.begin()+t*V+TokensUsed,logits.begin()+(t+1)*V,1000.f);
        for(int j=0;j<16;++j) {
            // Competing heads across tiles, a full-wave tie among four IDs.
            int id=j==15?TokensUsed-1-t:t+50+16001*j;
            candidates[t][j]=id;
            logits[t*V+id]=2.f-float(j/4)*.25f;
        }
        expected[t]=candidates[t][15-t];
        int prior=t?expected[t-1]:anchor;
        upload(pred+prior*256+t,&one,1);
        upload(succ+expected[t]*256+t,&two,1);
        float value=1.f;
        upload(s->projected+256*t+t,&value,1);
    }
    upload(s->logits,logits.data(),logits.size());
    top16({nullptr,{s->scratch,sizeof(s->scratch)},0,n,false},s->logits,s->candidates);
    transitions<<<n,256>>>(s,pred,succ,anchor);
    Candidates got[n];
    check(hipMemcpy(got,s->candidates,sizeof(got),hipMemcpyDeviceToHost));
    for(int t=0;t<n;t++) for(int j=0;j<16;j++) {
        int id=candidates[t][j];
        if(got[t].id[j]!=id || got[t].score[j]!=logits[t*V+id]) throw std::runtime_error("conditional top-16");
    }
    for(int width=1;width<=n;++width) {
        walk<<<1,1>>>(s,width);
        int out[n];
        check(hipMemcpy(out,s->ids,sizeof(out),hipMemcpyDeviceToHost));
        if(!std::equal(expected,expected+width,out)) throw std::runtime_error("conditional path");
    }
    check(hipFree(pred)); check(hipFree(succ));
}

void attention(State* s,int pos,int n) {
    int visible=std::min(pos,W-n),total=visible+n,parts=(total+Chunk-1)/Chunk;
    std::mt19937 rnd(906);
    std::vector<float> query(n*Q),keys(total*KV),values(total*KV),result(n*Q);
    for(auto* tensor:{&query,&keys,&values}) for(auto& x:*tensor) x=(int(rnd()%4097)-2048)/1024.f;
    upload(s->q,query.data(),query.size());
    upload(s->k,keys.data()+visible*KV,n*KV);
    upload(s->v,values.data()+visible*KV,n*KV);
    for(int i=0;i<visible;) {
        int off=(pos-visible+i)%W,count=std::min(W-off,visible-i);
        upload(s->ring[0].k+off*KV,keys.data()+i*KV,count*KV);
        upload(s->ring[0].v+off*KV,values.data()+i*KV,count*KV);
        i+=count;
    }
    attend<<<dim3(8,parts),256>>>(s->q,s->k,s->v,&s->ring[0],pos-visible,visible,n,s->partial);
    merge<<<dim3(8,n*4),D>>>(s->partial,parts,s->att);
    check(hipMemcpy(result.data(),s->att,result.size()*sizeof(float),hipMemcpyDeviceToHost));
    for(int i=0;i<n;++i) for(int h=0;h<32;++h) {
        double sum=0,acc[D]={}; int base=i*Q+h*D;
        for(int j=0;j<total;++j) {
            int at=j*KV+(h/4)*D;
            double dot=0;
            for(int d=0;d<D;d++) dot+=double(query[base+d])*keys[at+d];
            double weight=std::exp(dot/std::sqrt(double(D)));
            sum+=weight;
            for(int d=0;d<D;d++) acc[d]+=weight*values[at+d];
        }
        for(int d=0;d<D;d++) if(!(std::abs(result[base+d]-acc[d]/sum)<.00002))
            throw std::runtime_error("draft window attention");
    }
}
}
}
int main() {
    using namespace agnes;
    auto s=device<State>(1);
    selection(s);
    attention(s,1,2);
    attention(s,29,8);
    attention(s,2020,4);
    attention(s,4099,8);
    check(hipFree(s));
    std::puts("PASS DFlash2 top16, learned conditional path widths 1..7 and noncausal 2048-window wrap");
}
