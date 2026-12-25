#pragma once
// Same G32 quantizer; compact nonzero digits with an index. Extra scratch per MoE.
struct alignas(16) Group {
    unsigned data[32];
    int n;
    float scale;
};
__global__ void squeeze(const float* x,Group* dst) {
    const int t=threadIdx.x,i=blockIdx.x*64+t;
    const float v=x[i];float m=fabsf(v);
#pragma unroll
    for(int d=16;d;d>>=1)m=fmaxf(m,__shfl_xor(m,d,64));
    float z=m>0.f?v*(127.f/m):0.f;
    float h=nearbyintf(z);
    int l=int(nearbyintf((z-h)*254.f));
    const unsigned pair=(unsigned(int(h))&255u)|((unsigned(l)&255u)<<8);
    unsigned mask=unsigned(__ballot(pair!=0)>>(t&32));
    Group& out=dst[i/32];
    if(pair)out.data[__popc(mask&((1u<<(t%32))-1))]=pair|((t%32)<<16);
    if(!(t&31)){out.n=__popc(mask);out.scale=m/(127.f*254.f);}
}
// All loads are real 64B columns, no sparse list rebuilt by each tile.
__global__ void projected(const Words* bank, const unsigned char* raw, const int* ids,
                          const Group* in, float2* partial, unsigned bias) {
    using D=mx_planes::DownTiled;
    int lane=threadIdx.x%64;
    int l=blockIdx.x+16*__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    int rt=blockIdx.y,k=blockIdx.z;
    int expert=uniform_load(ids+k);
    auto planes=wave_planes<false>(bank,D::scale_wave(expert,rt,l));
    float scale[2][2]; wave_scales<false>(planes,raw,lane,bias,scale);
    float a=0,b=0;
#pragma unroll
    for(int j=0;j<2;j++) {
        const Group* src=in+k*128+l+j*64;
        auto base=reinterpret_cast<const unsigned char*>(bank)+D::byte_offset(expert,rt,l+j*64,0,lane);
        int n=uniform_load(&src->n);
        float m=uniform_load(&src->scale);
        int hi0=0,lo0=0,hi1=0,lo1=0;
#pragma unroll 1
        for(int p=0;p<n;p+=4) {
            Words v=uniform_load(reinterpret_cast<const Words*>(src->data+p));
            unsigned d[4]={v[0],v[1],v[2],v[3]};
            unsigned w=0,u=0,z=0;
#pragma unroll
            for(int i=0;i<4;i++) {
                unsigned q=p+i<n?d[i]:0;
                w|=unsigned(base[(q>>16)*64])<<(i*8);
                u|=(q&255)<<(i*8);z|=((q>>8)&255)<<(i*8);
            }
            unsigned c=mx_single::unpack(w),e=mx_single::unpack(w>>4);
            hi0=__builtin_amdgcn_sdot4(c,u,hi0,false);lo0=__builtin_amdgcn_sdot4(c,z,lo0,false);
            hi1=__builtin_amdgcn_sdot4(e,u,hi1,false);lo1=__builtin_amdgcn_sdot4(e,z,lo1,false);
        }
        a+=scale[j][0]*(0.5f*(float(hi0*254+lo0)*m));
        b+=scale[j][1]*(0.5f*(float(hi1*254+lo1)*m));
    }
    __shared__ float2 sum[4][64];sum[threadIdx.x/64][lane]={a,b};__syncthreads();
    if(threadIdx.x<64) {
        auto s=sum[0][lane],t=sum[1][lane],u=sum[2][lane],v=sum[3][lane];
        partial[((k*6+rt)*16+blockIdx.x)*64+lane]={(s.x+u.x)+(t.x+v.x),(s.y+u.y)+(t.y+v.y)};
    }
}
__global__ void reduce_part(const float2* partial,float2* dst){
    const int lane=threadIdx.x%64,rt=blockIdx.x;
    float2 s[16];
#pragma unroll
    for(int i=0;i<16;i++) s[i]=partial[(rt*16+i)*64+lane];
#pragma unroll
    for(int j=8;j;j>>=1)
#pragma unroll
        for(int i=0;i<j;i++){s[i].x+=s[i+j].x;s[i].y+=s[i+j].y;}
    dst[rt*64+lane]=s[0];
}
