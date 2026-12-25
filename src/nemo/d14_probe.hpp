template<bool Skip>
__global__ void bare_down(const Words* __restrict__ bank, const unsigned char* __restrict__ raw,
                               const int* __restrict__ ids, const Packed* __restrict__ packed,
                               float* __restrict__ y, unsigned bias) {
    constexpr bool Up=false;
    constexpr int threads = mx_single::threads<Up>, tile = mx_single::tile<Up>;
    constexpr int rows = Up ? hidden : latent, blocks = (Up ? latent : hidden)/32;
    constexpr int lanes = Up ? 8 : 64, steps = blocks/lanes;
    using Panel = ActivationRow<blocks>;
    const int t = threadIdx.x, k = blockIdx.z*picks + blockIdx.y;
    const int lane = t % lanes, row = blockIdx.x*tile + 2*(t / lanes);
    const int wave = blockIdx.x*(threads/64) + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const auto& src = reinterpret_cast<const Panel*>(packed)[Up ? int(blockIdx.z) : k];

    // The planes share the HBM latency of the payload; issue them first.
    const int expert = uniform_load(ids + k);
    const auto planes = wave_planes<Up>(bank, expert*mx_planes::Shape<Up>::waves + wave);
    const int base = (expert*rows + row)*blocks + lane;
    const auto& panel=src;
    Words w[steps][2]{};
#pragma unroll
    for (int j=0; j<steps; ++j) {
        if (!Skip || panel.scale[lane+j*lanes]!=0.f) {
#pragma unroll
            for (int r=0;r<2;++r) w[j][r]=bank[base+r*blocks+j*lanes];
        }
    }
    float scale[steps][2];
    wave_scales<Up>(planes, raw, t % 64, bias, scale);

    float v[2] = {};
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        const int b = lane + j*lanes;
        Words digit[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) digit[p] = panel.digit[p][b];
        const float factor = panel.scale[b];
        int hi[2] = {}, lo[2] = {};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned a = mx_single::unpack(w[j][r][q&3] >> (q >= 4 ? 4 : 0));
                hi[r] = __builtin_amdgcn_sdot4(a, digit[q/4][q&3], hi[r], false);
                lo[r] = __builtin_amdgcn_sdot4(a, digit[2+q/4][q&3], lo[r], false);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float dot = float(hi[r]*254 + lo[r]) * factor;
            v[r] += scale[j][r] * (0.5f * dot);
        }
        if (j+1 < steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) v[r] = mx_single::reduce<lanes>(v[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) y[k*rows + row+r] = Up ? activate(v[r]) : v[r];
    }
}

#pragma once
// Research only. Sample actual packed inputs and expert picks after the
// projection, then replay without PCIe on the original resident bank.
struct DownProbe {
    static constexpr int N=64, stride=picks*hidden/32;
    int calls=0, used=0;
    Packed *x=nullptr;
    int *sel=nullptr;
    void init(Layer& l) {
        if (!std::getenv("D14_PROBE")) return;
        x=static_cast<Packed*>(l.reserve(sizeof(Packed)*stride*N));
        sel=static_cast<int*>(l.reserve(sizeof(int)*picks*N));
    }
    void save(const Packed* p, const int* ids, hipStream_t s) {
        if (!x || ++calls%13) return;
        const int i=used++%N;
        HIP_OK(hipMemcpyAsync(x+stride*i,p,stride*sizeof(Packed),hipMemcpyDeviceToDevice,s));
        HIP_OK(hipMemcpyAsync(sel+picks*i,ids,picks*sizeof(int),hipMemcpyDeviceToDevice,s));
    }
    void report(int index, const MxBank& bank,float* y) {
        if (!x) return;
        if (used<N) throw std::runtime_error("too few down inputs");
        using Row=ActivationRow<hidden/32>;
        std::vector<Row> q(N*picks);
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(q.data(),x,sizeof(Row)*q.size(),hipMemcpyDeviceToHost));
        int active[7]={}, hist[33]={},groups=0,half_zero=0;
        for (auto& row:q) for(int b=0;b<128;b+=2) {
            uint64_t mask=0;
            for (int j=0;j<2;++j) {
                unsigned pat=0;
                for(int w=0;w<8;w++) {
                    unsigned v=row.digit[w/4][b+j][w%4]|row.digit[2+w/4][b+j][w%4];
                    for(int t=0;t<4;t++) if((v>>(t*8))&255) pat |= 1u<<(w*4+t);
                }
                half_zero+=__builtin_popcount(~((pat|(pat>>16))|0xffff0000u));
                hist[__builtin_popcount(pat)]++;groups++;mask|=uint64_t(pat)<<(j*32);
            }
            for(int k=0;k<7;k++) for(int i=0;i<64;i+=1<<k)
                active[k]+=bool((mask>>i)&(~0ull>>(64-(1<<k))));
        }
        std::cerr<<"D14 "<<index<<" "<<calls<<" "<<groups<<" "<<half_zero;
        for(int i:active) std::cerr<<" "<<i;
        for(int i:hist) std::cerr<<" "<<i;
        std::cerr<<"\n";
        if(index!=14 && index!=24 && index!=34 && index!=-1) return;
        hipEvent_t a,b;HIP_OK(hipEventCreate(&a));HIP_OK(hipEventCreate(&b));
        for(int round=0;round<6;round++) for(int j=0;j<3;j++) {
            int mode=(j+round)%3;
            HIP_OK(hipEventRecord(a,0));
            for(int i=0;i<N;i++) {
                auto* p=x+i*stride;auto *ids=sel+i*picks;
                if (!mode) launch_planes<false>(bank,ids,p,y,1,0);
                else if(mode==1) bare_down<false><<<dim3(latent/8,picks),256>>>(static_cast<const Words*>(bank.data),bank.raw,ids,p,y,bank.bias);
                else bare_down<true><<<dim3(latent/8,picks),256>>>(static_cast<const Words*>(bank.data),bank.raw,ids,p,y,bank.bias);
            }
            HIP_OK(hipEventRecord(b,0));HIP_OK(hipEventSynchronize(b));float ms;
            HIP_OK(hipEventElapsedTime(&ms,a,b));std::cerr<<"D14us "<<index<<" "<<mode<<" "<<1000*ms/N<<"\n";
        }
        HIP_OK(hipEventDestroy(a));HIP_OK(hipEventDestroy(b));
    }
};
