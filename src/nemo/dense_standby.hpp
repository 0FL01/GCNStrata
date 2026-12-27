#pragma once
// Included inside nemo after move_rows. Only A's masked restart, before the
// first Baton handoff. Borrow S1 itself: no extra hardware queue, no wait
// behind the S0 -> S1 gate, no overlap with a speculative writer on S1.
struct DenseStandby {
    static constexpr int E=moe_detail::embed, H=moe_detail::dense;
    struct Pair {
        const void *up=nullptr, *down=nullptr;
        hipEvent_t input{}, lo{}, hi{}, result{};
    } pair[2];
    hipStream_t peer{};
    float *box=nullptr, *x=nullptr, *h=nullptr, *y=nullptr;
    long calls=0;

    DenseStandby()=default;
    DenseStandby(const DenseStandby&)=delete;
    ~DenseStandby() {
        for (auto& p:pair) for (auto e:{p.input,p.lo,p.hi,p.result}) if (e) (void)hipEventDestroy(e);
        if (box) (void)hipHostFree(box);
    }
    void open(Layer& storage,hipStream_t stream) {
        peer=stream;
        HIP_OK(hipSetDevice(0));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&box),(E+H+E/2)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        for (auto& p:pair) {
            HIP_OK(hipEventCreateWithFlags(&p.input,hipEventDisableTiming));
            HIP_OK(hipEventCreateWithFlags(&p.lo,hipEventDisableTiming));
        }
        HIP_OK(hipSetDevice(1));
        x=storage.alloc(E); h=storage.alloc(H); y=storage.alloc(E/2);
        for (int i=0;i<2;++i) {
            auto& p=pair[i];
            HIP_OK(hipEventCreateWithFlags(&p.hi,hipEventDisableTiming));
            HIP_OK(hipEventCreateWithFlags(&p.result,hipEventDisableTiming));
            // GGUF rows are contiguous before Q8I conversion. Keep just the
            // second half, with its own compact plane pitch, for the peer.
            auto mirror=[&](const char* name,int in,int out) {
                const auto key="blk."+std::to_string(1+2*i)+name;
                const size_t bytes=storage.model.bytes(key)/2;
                auto raw=static_cast<const unsigned char*>(storage.model.data(key));
                auto data=q8i::convert(raw+bytes,bytes,in,out/2);
                auto dst=storage.reserve(bytes);
                HIP_OK(hipMemcpy(dst,data.data(),bytes,hipMemcpyHostToDevice));
                return dst;
            };
            p.up=mirror(".ffn_up.weight",E,H);
            p.down=mirror(".ffn_down.weight",H,E);
        }
        std::cerr<<"d19 dense S0+S1 blocks=1,3 mirror_bytes="<<2ull*E*H*34/32<<'\n';
    }
    void run(Block& b,hipStream_t s) {
        auto& p=pair[(b.idx-1)/2];
        auto& local=*b.dense;
        ++calls;
        // Truncate only the local grids, NOT the Q8I plane pitches. Both
        // halves use the original K loop, activation and butterfly.
        move_rows(box,b.x,E,hipMemcpyDeviceToHost,s);
        HIP_OK(hipEventRecord(p.input,s));
        q8i::prefetch<96,8,3,moe_detail::Activated><<<H/2/16,512,0,s>>>(
            static_cast<const q8i::I*>(local.up),reinterpret_cast<const q8i::F*>(b.x),local.h,H);
        HIP_OK(hipGetLastError());
        move_rows(box+E,local.h,H/2,hipMemcpyDeviceToHost,s);
        HIP_OK(hipEventRecord(p.lo,s));

        HIP_OK(hipSetDevice(1));
        HIP_OK(hipStreamWaitEvent(peer,p.input,0));
        move_rows(x,box,E,hipMemcpyHostToDevice,peer);
        q8i::launch_prefetch<96,8,3,moe_detail::Activated>(p.up,x,h+H/2,H/2,peer);
        HIP_OK(hipGetLastError());
        move_rows(box+E+H/2,h+H/2,H/2,hipMemcpyDeviceToHost,peer);
        HIP_OK(hipEventRecord(p.hi,peer));
        // Both publications precede either wait. Neither Down computes a
        // partial sum: both see the full ordered vector in private HBM.
        HIP_OK(hipStreamWaitEvent(peer,p.lo,0));
        move_rows(h,box+E,H/2,hipMemcpyHostToDevice,peer);
        q8i::launch_panel<1,384,16>(p.down,h,y,E/2,1,peer);
        HIP_OK(hipGetLastError());
        move_rows(box+E+H,y,E/2,hipMemcpyDeviceToHost,peer);
        HIP_OK(hipEventRecord(p.result,peer));

        HIP_OK(hipSetDevice(0));
        HIP_OK(hipStreamWaitEvent(s,p.hi,0));
        move_rows(local.h+H/2,box+E+H/2,H/2,hipMemcpyHostToDevice,s);
        q8i::panel<1,384,16><<<E/2/32,1024,0,s>>>(static_cast<const q8i::I*>(local.down),
            reinterpret_cast<const q8i::F*>(local.h),b.y,E,1);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamWaitEvent(s,p.result,0));
        move_rows(b.y+E/2,box+E+H,E/2,hipMemcpyHostToDevice,s);
        // S0 now owns all outputs and the next block may reuse the mailbox.
    }
};
