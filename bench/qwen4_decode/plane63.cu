// Linked instead of iq_kernels.cu.o so all variants use actual engine kernels.
// Input: calibrated GGUF, private T2 L16 route+Xq fixture. Graph timings on GPU0.
#include "../../src/kernels/cuda/iq_kernels.cu"
#include "ep_common.cuh"
#include "plane63_check.hpp"
#include <hip/hip_runtime.h>
namespace {
using namespace qwen4_ep_bench;
using namespace strata::kernels;
constexpr int C=256,E=16,N=2048,X=4608;
struct Record { int ids[E]; uint8_t xq[X]; };
static_assert(sizeof(Record)==4672);
struct Bank {
    Buffer data,ptr;
    void init(const Weights& w,int mode,bool ref,cudaStream_t s) {
        data.init(0,w.blobs.size()); data.put(w.blobs);
        std::vector<const uint8_t*> p;
        for(int i=0;i<256;i++)p.push_back(data.data+i*w.layout.bytes);
        ptr.init(0,256*sizeof(void*));ptr.put(p);
        if(mode && !qwen4_plane63_pack(ptr.as<const uint8_t*>(),256,mode,ref,s)) fail("pack");
        if(mode && !ref && !std::getenv("PLANE63_COUNTERS")) {
            auto img=data.get();
            plane63_check::check(w.blobs,img,mode);
            if(mode==2)plane63_check::check(w.blobs,img,3);
        }
    }
};
}
int main(int argc,char** argv)try{
    if(argc!=3)fail("expected GGUF and L16 records");
    std::ifstream f(argv[2],std::ios::binary);
    std::vector<Record> rec(C);std::vector<int> routes(C*E),res(256);std::vector<unsigned long long> off(256);
    std::vector<uint8_t> in(C*X);
    read(f,rec.data(),C);if(f.peek()!=EOF)fail("extent");
    for(int i=0;i<C;++i){
        bool seen[2][256]={};
        for(int j=0;j<E;++j){int e=rec[i].ids[j];if(unsigned(e)>=256||seen[j/8][e])fail("route");seen[j/8][e]=true;routes[i*E+j]=e;}
        std::memcpy(in.data()+X*i,rec[i].xq,X);
    }
    On device(0);cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    Weights wt(argv[1],16);if(wt.layout.gu_type!=8||wt.layout.d_type!=8||wt.layout.bytes!=3342336)fail("format");
    // Direct, two compressed banks, and Direct reference banks for all three arithmetics.
    Bank bank[6];for(int i=0;i<6;i++)bank[i].init(wt,i<3?i:i-2,i>=3,s);
    for(int i=0;i<256;++i){res[i]=255-i;off[255-i]=i*wt.layout.bytes;}
    Buffer ids,xq,slots,offset,y,work,err;
    ids.init(0,C*E*4);ids.put(routes);xq.init(0,in.size());xq.put(in);
    slots.init(0,256*4);slots.put(res);offset.init(0,256*8);offset.put(off);
    y.init(0,C*E*N*4);size_t stride=K::native_expert_scratch_bytes(E,512);work.init(0,C*stride);err.init(0,4);
    ck(cudaMemset(err.data,0,4),"clear");ck(cudaDeviceSynchronize(),"ready");
    hipEvent_t begin,end;ck(hipEventCreate(&begin),"begin");ck(hipEventCreate(&end),"end");
    constexpr int Modes=11;
    // 0 original; 1..3 reference; 4..6 packed; 7..8 D1; 9..10 G512.
    const int kind[Modes]={0,1,2,3,1,2,3,1,2,1,2};
    Graph graphs[Modes];
    const bool counters=std::getenv("PLANE63_COUNTERS")!=nullptr;
    auto submit=[&](int m){
        for(int i=0;i<(counters?16:C);i++){
            auto& w=bank[m==0?0:m<=3?m+2:std::min(kind[m],2)];auto* scratch=work.data+i*stride;
            auto* resolved=reinterpret_cast<const uint8_t**>(scratch);
            auto* hq=reinterpret_cast<block_q8_1*>(scratch+E*512*3*4);
            auto* act=reinterpret_cast<const block_q8_1*>(xq.data+X*i);
            auto* out=y.as<float>()+i*E*N;
            const dim3 grid(16,E);
#define GU_ARGS ids.as<int>()+i*E,slots.as<int>(),256,w.data.data,offset.as<unsigned long long>(),wt.layout.bytes,act,resolved,hq,err.as<unsigned>(),w.ptr.as<const uint8_t*>()
            if(m<=3) {
                direct512_gu<8,true><<<grid,256,0,s>>>(GU_ARGS);
                direct512_q8_down4<<<dim3(64,E),256,0,s>>>(resolved,hq,out);
            } else {
                auto packed=[&]<int Mode,int Threads,int Rows>() {
                    plane63_gu<Mode,Threads><<<grid,Threads,0,s>>>(GU_ARGS);
                    plane63_down<Mode,Rows><<<dim3(128/Rows,E),256,0,s>>>(resolved,hq,out);
                };
                switch(m){
                    case 4: packed.template operator()<1,256,2>();break;
                    case 5: packed.template operator()<2,256,2>();break;
                    case 6: packed.template operator()<3,256,2>();break;
                    case 7: packed.template operator()<1,256,1>();break;
                    case 8: packed.template operator()<2,256,1>();break;
                    case 9: packed.template operator()<1,512,2>();break;
                    case 10: packed.template operator()<2,512,2>();break;
                }
            }
#undef GU_ARGS
        }
    };
    if(counters){ // Avoid graph replay masking individual dispatches. Timing run checks parity separately.
        for(int m=0;m<Modes;m++)submit(m);
        ck(cudaStreamSynchronize(s),"counters");
        if(err.get()!=std::vector<uint8_t>(4))fail("direct fault");
        puts("COUNTERS DONE");return 0;
    }
    for(int m=0;m<Modes;m++)graphs[m].make(0,s,[&]{submit(m);});
    std::vector<uint8_t> ref[4],hidden[4];
    for(int r=-1;r<6;r++)for(int j=0;j<Modes;j++){
        int m=r>=0&&r%2?Modes-1-j:j,k=kind[m];
        for(auto* buf:{&y,&work})ck(cudaMemsetAsync(buf->data,0xff,buf->bytes,s),"poison");
        ck(hipEventRecord(begin,s),"start");ck(cudaGraphLaunch(graphs[m].exec,s),"launch");ck(hipEventRecord(end,s),"stop");ck(cudaStreamSynchronize(s),"sync");
        float ms;ck(hipEventElapsedTime(&ms,begin,end),"time");
        auto got=y.get(),tmp=work.get();if(err.get()!=std::vector<uint8_t>(4))fail("direct fault");
        std::vector<uint8_t> h;
        for(int i=0;i<C;i++){auto* p=tmp.data()+i*stride+E*512*3*4;h.insert(h.end(),p,p+E*576);}
        if(ref[k].empty()){ref[k]=got;hidden[k]=h;}
        if(h!=hidden[k]||got!=ref[k])fail("HQ/Down parity mode="+std::to_string(m));
        double a=0,b=0;for(size_t z=0;z<got.size();z+=4){float u,v;std::memcpy(&u,ref[0].data()+z,4);std::memcpy(&v,got.data()+z,4);a+=(u-v)*(u-v);b+=u*u;}
        if(!(b>0)||!std::isfinite(a+b))fail("nonfinite");
        printf("mode=%d rep=%d us=%.4f rel=%.7f\n",m,r,1000*ms/C,sqrt(a/b));fflush(stdout);
    }
    for(auto* b:{&ids,&xq,&slots,&offset,&y,&work,&err})b->check();
    for(auto& b:bank){b.data.check();b.ptr.check();}
    puts("PASS");return 0;
}catch(const std::exception& e){fprintf(stderr,"plane63: %s\n",e.what());return 1;}
