#pragma once
// Included inside nemo. No draft weights, shared workspace or mutable phase.
namespace d12 {
static_assert(inputs[0]==moe_detail::hidden && inputs[1]==moe_detail::latent && outputs==width);
__global__ void reduce_a(const float* a,const float* x,float* ax,int in) {
    int r=blockIdx.x, t=blockIdx.y;
    float v=0;
    for (int i=threadIdx.x;i<in;i+=64) v=fmaf(a[r*in+i],x[t*in+i],v);
    v=moe_detail::sum_wave(v);
    if (!threadIdx.x) ax[t*gridDim.x+r]=v;
}
__global__ void add_b(const float* b,const float* ax,float* y,int rank,float scale) {
    int i=blockIdx.x*256+threadIdx.x, t=blockIdx.y;
    float v=0;
    for (int j=0;j<rank;++j) v=fmaf(b[i*rank+j],ax[t*rank+j],v);
    y[t*outputs+i]=fmaf(scale,v,y[t*outputs+i]);
}
struct Writer {
    int block,branch,rank=0;
    float *ab=nullptr,*ax=nullptr,scale=0;
    Writer(Layer& l,int i,int b): block(i),branch(b) {
        if (i<0) return; // MTP
        const auto& f=recipe().factors[i][b];
        scale=recipe().scale;
        if (!scale || !f.rank) return;
        rank=f.rank;
        ab=l.alloc(f.ab.size());
        HIP_OK(hipMemcpy(ab,f.ab.data(),f.ab.size()*4,hipMemcpyHostToDevice));
        ax=l.alloc(tile_rows*rank);
    }
    void apply(const float* x,float* y,int n,hipStream_t s,Rows rows) const {
        int in=inputs[branch];
        if (rows.capture) {
            auto& out=rows.capture->samples[block][branch];
            out.x.resize(in);
            float base[outputs];
            HIP_OK(hipMemcpyAsync(out.x.data(),x+rows.offset*in,in*4,hipMemcpyDeviceToHost,s));
            HIP_OK(hipMemcpyAsync(base,y+rows.offset*outputs,sizeof base,hipMemcpyDeviceToHost,s));
            HIP_OK(hipStreamSynchronize(s));
            out.measure(base);
        }
        if (!rank || !rows.active) return;
        // Split only the correction, not the underlying Q8I tile.
        for (int t=0;t<n;) {
            if (rows.mask && !rows.mask[t]) { ++t; continue; }
            int start=t++;
            while (t<n && (!rows.mask || rows.mask[t])) ++t;
            reduce_a<<<dim3(rank,t-start),64,0,s>>>(ab,x+start*in,ax,in);
            HIP_OK(hipGetLastError());
            add_b<<<dim3(outputs/256,t-start),256,0,s>>>(ab+rank*in,ax,y+start*outputs,rank,scale);
            HIP_OK(hipGetLastError());
        }
    }
};
} // namespace d12
