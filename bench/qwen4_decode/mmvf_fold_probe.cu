// Build as a standalone HIP probe. No model or throughput claim.
#include <cstring>
#include "../../src/kernels/cuda/native_bf16.cu"
#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
namespace K = strata::kernels;
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){
    cudaStream_t stream;ck(cudaStreamCreate(&stream));
    std::mt19937 rng(906);
    constexpr int reps=32;
    float *x,*y;uint16_t* w;
    ck(cudaMalloc(&x,4*2048*4));ck(cudaMalloc(&w,512*2048*2*reps));ck(cudaMalloc(&y,4*512*4*reps));
    std::vector<uint16_t> ww(reps*512*2048);std::vector<float> xx(4*2048);
    for(auto& h:ww)h=uint16_t((rng()&0x807f)|((115+rng()%18)<<7));
    for(float& f:xx)f=std::uniform_real_distribution<float>(-2,2)(rng);
    ck(cudaMemcpy(x,xx.data(),xx.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(w,ww.data(),ww.size()*2,cudaMemcpyHostToDevice));
    cudaEvent_t b,e;ck(cudaEventCreate(&b));ck(cudaEventCreate(&e));
    for(int rows:{128,256,512}) for(int nt:{1,2,3,4}){
        int size=rows*nt*reps;std::vector<float> ref(size),v(size);cudaGraphExec_t exec[4]{};std::vector<float> us[4];
        for(int i=0;i<4;i++){
            cudaGraph_t graph;ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for(int j=0;j<reps;++j){auto a=w+j*2048*rows;auto out=y+j*nt*rows;
                if(!i) K::bf16_gemv_fp32_mmvf_multi(x,2048,a,out,rows,2048,rows,nt,stream);
                else {
#define F(N) case N: if(i==1)K::mmvf_fold_2048<N,64><<<rows,64,0,stream>>>(x,a,out,rows);else if(i==2)K::mmvf_fold_2048<N,128><<<rows,128,0,stream>>>(x,a,out,rows);else K::mmvf_fold_2048<N,256><<<rows,256,0,stream>>>(x,a,out,rows);break
                    switch(nt){F(1);F(2);F(3);F(4);}
#undef F
                }
            }
            ck(cudaStreamEndCapture(stream,&graph));ck(cudaGraphInstantiate(&exec[i],graph,0));ck(cudaGraphDestroy(graph));
            ck(cudaMemsetAsync(y,0xff,size*4,stream));ck(cudaGraphLaunch(exec[i],stream));ck(cudaStreamSynchronize(stream));ck(cudaMemcpy(v.data(),y,size*4,cudaMemcpyDeviceToHost));
            if(!i)ref=v;else if(memcmp(v.data(),ref.data(),size*4)){fprintf(stderr,"mismatch %d %d %d\n",rows,nt,i);return 1;}
        }
        for(int c=0;c<8;++c)for(int i:{0,1,2,3,3,2,1,0}){
            ck(cudaEventRecord(b,stream));ck(cudaGraphLaunch(exec[i],stream));ck(cudaEventRecord(e,stream));ck(cudaEventSynchronize(e));float ms;ck(cudaEventElapsedTime(&ms,b,e));us[i].push_back(ms*1000/reps);
        }
        printf("%d %d",rows,nt);for(int i=0;i<4;++i){std::sort(us[i].begin(),us[i].end());printf(" %.3f",us[i][8]);ck(cudaGraphExecDestroy(exec[i]));}puts("");
    }
    ck(cudaEventDestroy(b));ck(cudaEventDestroy(e));ck(cudaFree(w));ck(cudaFree(x));ck(cudaFree(y));ck(cudaStreamDestroy(stream));
}
