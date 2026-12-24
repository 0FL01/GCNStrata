#pragma once
// Included by stage.hpp. The two passes of evidence.hpp over one GDP matrix.
namespace nemo {
namespace evidence_detail {
constexpr int heads=gdp_detail::heads, cells=gdp_detail::dv*gdp_detail::dk;
static_assert(heads==evidence::heads && cells%256==0);
// One CTA per head. Fixed summation order, no dependence on batch or path.
__global__ void survey(const float* state,const float* anchor,double* out) {
    __shared__ double part[256][4];
    const int t=threadIdx.x, h=blockIdx.x, next=(h+1)%heads;
    double ss=0, sd=0, dd=0, sx=0;
    for(int i=t;i<cells;i+=256) {
        const double s=state[h*cells+i];
        const double d=s-double(anchor[h*cells+i]);
        const double x=double(state[next*cells+i])-double(anchor[next*cells+i]);
        ss+=s*s; sd+=s*d; dd+=d*d; sx+=s*x;
    }
    part[t][0]=ss; part[t][1]=sd; part[t][2]=dd; part[t][3]=sx;
    __syncthreads();
    if(t<4) {
        double sum=0;
        for(int i=0;i<256;++i) sum+=part[i][t];
        out[h*4+t]=sum;
    }
}
// Out of place: the sham reads the unedited next head.
__global__ void apply(const float* state,const float* anchor,const evidence::Blend* blend,int shift,float* out) {
    const int h=blockIdx.x, from=(h+shift)%heads;
    const evidence::Blend b=blend[h];
    for(int i=threadIdx.x;i<cells;i+=256) {
        const double x=double(state[from*cells+i])-double(anchor[from*cells+i]);
        out[h*cells+i]=evidence::mix(state[h*cells+i],x,b);
    }
}
} // namespace evidence_detail

// One per stage. The anchor is a third recurrent state of each GDP layer, so
// checkpoints, RAM points and the state digest carry it without special cases.
struct EvidenceState {
    std::vector<Block*> blocks;
    evidence::Sums* sums=nullptr;
    evidence::Blend* blend=nullptr;
    float* work=nullptr;
    std::vector<evidence::Sums> host;
    std::vector<evidence::Blend> chosen;
    static constexpr size_t words=size_t(evidence_detail::heads)*evidence_detail::cells;
    EvidenceState(Layer& pool,std::vector<std::unique_ptr<Block>>& all) {
        for(auto& b:all) if(b->gdp) {
            if(b->l.states.size()!=2 || b->l.states[1].count!=words) throw std::runtime_error("unexpected GDP state");
            b->l.state(words);
            blocks.push_back(b.get());
        }
        host.resize(blocks.size()*evidence::heads);
        chosen.resize(host.size());
        sums=static_cast<evidence::Sums*>(pool.reserve(host.size()*sizeof(evidence::Sums)));
        blend=static_cast<evidence::Blend*>(pool.reserve(chosen.size()*sizeof(evidence::Blend)));
        work=pool.alloc(words);
    }
    static const float* anchor(const Block& b) { return b.l.states[2].ptr; }
    void remember(hipStream_t s) {
        for(auto* b:blocks)
            HIP_OK(hipMemcpyAsync(b->l.states[2].ptr,b->gdp->matrix,words*sizeof(float),hipMemcpyDeviceToDevice,s));
        HIP_OK(hipStreamSynchronize(s));
    }
    void contrast(int stage,const evidence::Policy& policy,const evidence::Action* action,
                  evidence::Decision& made,hipStream_t s) {
        using namespace evidence_detail;
        for(size_t i=0;i<blocks.size();++i)
            survey<<<heads,256,0,s>>>(blocks[i]->gdp->matrix,anchor(*blocks[i]),reinterpret_cast<double*>(sums+i*heads));
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(host.data(),sums,host.size()*sizeof(evidence::Sums),hipMemcpyDeviceToHost,s));
        HIP_OK(hipStreamSynchronize(s));
        evidence::decide(stage,host.data(),int(host.size()),policy,action,chosen.data(),made);
        HIP_OK(hipMemcpyAsync(blend,chosen.data(),chosen.size()*sizeof(evidence::Blend),hipMemcpyHostToDevice,s));
        // The null takes the same launches and copies and changes no bit.
        const int shift=action && action->sham;
        for(size_t i=0;i<blocks.size();++i) {
            auto* matrix=blocks[i]->gdp->matrix;
            apply<<<heads,256,0,s>>>(matrix,anchor(*blocks[i]),blend+i*heads,shift,work);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(matrix,work,words*sizeof(float),hipMemcpyDeviceToDevice,s));
        }
        HIP_OK(hipStreamSynchronize(s));
    }
};
} // namespace nemo
