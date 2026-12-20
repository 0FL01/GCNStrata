import subprocess
s=open('src/nemo/dsa.hpp').read().splitlines();i=subprocess.check_output(['git','show','f4ed285f:src/nemo/dsa.hpp'],text=True).splitlines()
def lines(a,x,y):return '\n'.join(a[x-1:y])+'\n'
k=lines(s,256,289)
f=k.replace('score_long','score8').replace('H4 packed[4];','unsigned packed[4];').replace('*index_stride;', '*32;').replace('load4(k + (lane+8*i)*2*pair_slots)','__float_as_uint(k[lane+8*i])').replace('const Q4 v = __builtin_convertvector(packed[i], Q4);','''Q4 v;
#pragma unroll
 for(int j=0;j<4;j++){unsigned u=packed[i]>>(8*j);unsigned short h=((u&127)<<7)|((u&128)<<8);_Float16 x;__builtin_memcpy(&x,&h,2);v[j]=float(x)*256.f;}''')
a='''#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
'''+lines(s,5,21)+lines(s,116,121)+k+f+'}\nnamespace dot {\n'+lines(i,6,6)+lines(i,18,18)+lines(i,39,57)+lines(i,108,170)+'''
}
#define OK(e) do{hipError_t err=(e);if(err!=hipSuccess){puts(hipGetErrorString(err));exit(1);}}while(0)
int main(){float *x,*q,*w,*p;unsigned *keys,*hist;
OK(hipMalloc(&x,350016*256));OK(hipMalloc(&q,2048));OK(hipMalloc(&p,2048));OK(hipMalloc(&w,16));OK(hipMalloc(&hist,4096));OK(hipMalloc(&keys,350016*4));
OK(hipMemset(x,58,350016*256));OK(hipMemset(q,60,2048));OK(hipMemset(w,62,16));
hipEvent_t a,b; OK(hipEventCreate(&a));OK(hipEventCreate(&b));
for(int n:{90287,117607,137886,350000})for(int r=0;r<6;r++)for(int j=0;j<4;j++){
OK(hipEventRecord(a));for(int t=0;t<200;t++){
if(j==0)dsa_detail::score_long<<<(n+15)/16,128>>>(x,q,w,keys,hist,n);
if(j==1)dsa_detail::score8<<<(n+15)/16,128>>>(x,q,w,keys,hist,n);
if(j>=2){if(j==2)dot::pack_queries<<<1,256>>>(q,p);dot::score<1><<<dim3(1,(n+31)/32),64>>>(x,p,w,keys,n,1);}}
OK(hipGetLastError());OK(hipEventRecord(b));OK(hipEventSynchronize(b));float ms;OK(hipEventElapsedTime(&ms,a,b));printf("%d %d %d %.3f\\n",n,r,j,ms*5);}}
'''
open('micro.hip','w').write(a)
