// Linked instead of iq_kernels.cu.o so all variants use actual engine kernels.
// Input: calibrated GGUF, private T2 L16 route+Xq fixture. Graph timings on GPU0.
#include "../../src/kernels/cuda/iq_kernels.cu"
#include "ep_common.cuh"
#include <hip/hip_runtime.h>
namespace {
using namespace qwen4_ep_bench;
using namespace strata::kernels;
constexpr int C=256,E=16,N=2048,X=4608;
struct Record { int ids[E]; uint8_t xq[X]; };
static_assert(sizeof(Record)==4672);
struct Bank {
    Buffer data,ptr;
    void init(const Weights& w,int mode,cudaStream_t s) {
        data.init(0,w.blobs.size()); data.put(w.blobs);
        std::vector<const uint8_t*> p;
        for(int i=0;i<256;i++)p.push_back(data.data+i*w.layout.bytes);
        ptr.init(0,256*sizeof(void*));ptr.put(p);
        if(mode && !qwen4_byte62_pack(ptr.as<const uint8_t*>(),256,mode==2,s)) fail("pack");
        if(!mode)return;
        // Independent mapping and scale check, every block in the bank.
        const auto img=data.get(); size_t n=0; double err=0,base=0;
        for(size_t off=0;off<img.size();off+=4352) {
            bool fold=mode==2 && off%w.layout.bytes<w.layout.down_off;
            for(int i=0;i<128;i++) {
                int p=(i/16)*8+i%8, side=i/8%2;
                auto in=w.blobs.data()+off+34*i;
                auto scale=[](const uint8_t* src){_Float16 h;std::memcpy(&h,src,2);return float(h);};
                float a=scale(in),b=scale(w.blobs.data()+off+34*(i^8));
                float d=scale(img.data()+off+4096+4*p+2*side);
                if(d!=(fold?std::max(fabsf(a),fabsf(b)):a))fail("scale");
                for(int j=0;j<32;j++) {
                    int u=int8_t(in[2+j]),v=int8_t(img[off+64*p+16*(j/8)+8*side+j%8]);
                    if(!fold && u!=v)fail("code");
                    if(fold) {
                        if(abs(v)>127||fabsf(v*d-u*a)>.5001f*d)fail("round");
                        double diff=v*d-u*a;err+=diff*diff;base+=double(u*a)*(u*a);n++;
                    }
                }
            }
        }
        printf("PACK mode=%d bytes=%zu fold=%zu rel=%.8f\n",mode,img.size(),n,n?sqrt(err/base):0.);
    }
};
}
int main(int argc,char** argv)try{
    if(argc!=3)fail("expected GGUF and L16 records");
    std::ifstream f(argv[2],std::ios::binary);
    std::vector<Record> rec(C);std::vector<int> routes(C*E),res(256);std::vector<unsigned long long> off(256);
    std::vector<uint8_t> in(C*X);std::vector<float> fp(C*2*N);
    read(f,rec.data(),C);if(f.peek()!=EOF)fail("extent");
    for(int i=0;i<C;++i){
        bool seen[2][256]={};
        for(int j=0;j<E;++j){int e=rec[i].ids[j];if(unsigned(e)>=256||seen[j/8][e])fail("route");seen[j/8][e]=true;routes[i*E+j]=e;}
        std::memcpy(in.data()+X*i,rec[i].xq,X);
        for(int j=0;j<2*N;j++) {
            const auto* p=rec[i].xq+36*(j/32);_Float16 d;std::memcpy(&d,p,2);
            fp[2*N*i+j]=float(d)*int8_t(p[4+j%32]);
        }
    }
    On device(0);cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    Weights wt(argv[1],16);if(wt.layout.gu_type!=8||wt.layout.d_type!=8||wt.layout.bytes!=3342336)fail("format");
    Bank bank[3];for(int i=0;i<3;i++)bank[i].init(wt,i,s);
    for(int i=0;i<256;++i){res[i]=255-i;off[255-i]=i*wt.layout.bytes;}
    Buffer ids,xq,xf,slots,offset,y,work,err;
    ids.init(0,C*E*4);ids.put(routes);xq.init(0,in.size());xq.put(in);xf.init(0,fp.size()*4);xf.put(fp);
    slots.init(0,256*4);slots.put(res);offset.init(0,256*8);offset.put(off);
    y.init(0,C*E*N*4);size_t stride=K::native_expert_scratch_bytes(E,512);work.init(0,C*stride);err.init(0,4);
    ck(cudaMemset(err.data,0,4),"clear");ck(cudaDeviceSynchronize(),"ready");
    hipEvent_t begin,end;ck(hipEventCreate(&begin),"begin");ck(hipEventCreate(&end),"end");
    constexpr int Modes=7;
    Graph graphs[Modes];
    const bool counters=std::getenv("BYTE62_COUNTERS")!=nullptr;
    auto submit=[&](int m){
        for(int i=0;i<(counters?16:C);i++){
            auto& w=bank[m==0?0:m>=5?2:1];auto* scratch=work.data+i*stride;
            auto* resolved=reinterpret_cast<const uint8_t**>(scratch);
            auto* hq=reinterpret_cast<block_q8_1*>(scratch+E*512*3*4);
            auto* act=reinterpret_cast<const block_q8_1*>(xq.data+X*i);
            auto* out=y.as<float>()+i*E*N;
            const dim3 grid(16,E);
            if(m>=5){qwen4_byte62_x(xf.as<float>()+2*N*i,scratch,2,s);act=byte62_xbuf(scratch);}
#define GU_ARGS ids.as<int>()+i*E,slots.as<int>(),256,w.data.data,offset.as<unsigned long long>(),wt.layout.bytes,act,resolved,hq,err.as<unsigned>(),w.ptr.as<const uint8_t*>()
            if(m==0)direct512_gu<8,true><<<grid,256,0,s>>>(GU_ARGS);
            else if(m==1)byte62_gu<false,256><<<grid,256,0,s>>>(GU_ARGS);
            else if(m==3)byte62_gu<false,1024><<<grid,1024,0,s>>>(GU_ARGS);
            else if(m==5)byte62_gu<true,512><<<grid,512,0,s>>>(GU_ARGS);
            else if(m==6)byte62_gu<true,1024><<<grid,1024,0,s>>>(GU_ARGS);
            else byte62_gu<false,512><<<grid,512,0,s>>>(GU_ARGS);
#undef GU_ARGS
            if(!m)direct512_q8_down4<<<dim3(64,E),256,0,s>>>(resolved,hq,out);
            else if(m==4)byte62_down<2><<<dim3(128,E),256,0,s>>>(resolved,hq,out);
            else byte62_down<4><<<dim3(64,E),256,0,s>>>(resolved,hq,out);
        }
    };
    if(counters){ // Avoid graph replay masking individual dispatches. Timing run checks parity separately.
        for(int m=0;m<Modes;m++)submit(m);
        ck(cudaStreamSynchronize(s),"counters");
        if(err.get()!=std::vector<uint8_t>(4))fail("direct fault");
        puts("COUNTERS DONE");return 0;
    }
    for(int m=0;m<Modes;m++)graphs[m].make(0,s,[&]{submit(m);});
    std::vector<uint8_t> ref[2],hidden[2];
    for(int r=-1;r<6;r++)for(int j=0;j<Modes;j++){
        int m=r>=0&&r%2?Modes-1-j:j,k=m>=5;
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
    for(auto* b:{&ids,&xq,&xf,&slots,&offset,&y,&work,&err})b->check();
    for(auto& b:bank){b.data.check();b.ptr.check();}
    puts("PASS");return 0;
}catch(const std::exception& e){fprintf(stderr,"byte62: %s\n",e.what());return 1;}
