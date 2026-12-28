#pragma once

// Included inside nemo after Session. Exclusive C3 scope: join all submitters
// before destruction, and never run draft, cold or Helix while borrowed.
struct SwarmLoan {
private:
    static constexpr size_t rows=SplitHead::rows;
    static constexpr size_t scale_row=width/64*sizeof(uint32_t);
    static constexpr size_t scales=rows*scale_row;
    static constexpr size_t cache_bytes=500000ull*dsa_detail::index_stride*sizeof(float);
    static constexpr size_t saved_bytes=scales+2*cache_bytes;
    static_assert(width%64==0 && width+scale_row==width/32*sizeof(QBlock));
    static_assert(cache_bytes==500000ull*256 && scales%256==0);

    struct Bank {
        lex_detail::View* full=nullptr;
        const uint32_t* original=nullptr;
        unsigned char* tail=nullptr;
        void* backup=nullptr;
        bool dirty=false;

        void locate(SplitHead& head,int d) {
            auto& p=head.part[d];
            // Read the actual paired row cuts installed by SplitHead::load.
            // Sail is the final suffix; the start of the scale plane gives
            // an independent check on the total number of physical rows.
            const auto base=reinterpret_cast<uintptr_t>(p.w);
            auto offset=[&](const lex_detail::View& v) {
                const auto bytes=reinterpret_cast<uintptr_t>(v.q)-base;
                if (bytes%(2*width) || bytes/width>vocab)
                    throw std::runtime_error("invalid swarm Q8 row cut");
                return bytes/width;
            };
            const size_t spill=offset(p.full), end=offset(head.transit[d]);
            const size_t length=end+lexical::sail::rows(d);
            if (!base || base%256 || p.hot.q!=p.w || !p.full.order || spill>rows/2 ||
                offset(head.late[d])+lexical::Duet::rows(d)!=end ||
                p.hot.scales!=plane_detail::scale_tail(p.hot.q,length,width/8) ||
                p.full.scales!=p.hot.scales+spill*(width/64) ||
                (spill+rows)*width+saved_bytes>length*(width+scale_row) ||
                (spill+rows)*width+scales>length*width)
                throw std::runtime_error("incompatible swarm head bank");
            full=&p.full;
            original=full->scales;
            tail=static_cast<unsigned char*>(p.w)+(spill+rows)*width;
        }
    } bank[2];

    // Delegation makes the destructor run even on partial acquisition.
    SwarmLoan()=default;
public:
    SwarmLoan(const SwarmLoan&)=delete;
    SwarmLoan& operator=(const SwarmLoan&)=delete;
    explicit SwarmLoan(Session& s): SwarmLoan() {
        if (!s.split || !s.split->duet || (s.helix && s.helix->live))
            throw std::runtime_error("swarm loan requires idle Zenith");
        for (int d:{1,2}) bank[d-1].locate(*s.split,d);
        int before;
        HIP_OK(hipGetDevice(&before));
        try {
            for (int d:{1,2}) {
                auto& b=bank[d-1];
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipHostMalloc(&b.backup,saved_bytes,hipHostMallocPortable));
                HIP_OK(hipMemcpy(b.backup,b.tail,saved_bytes,hipMemcpyDeviceToHost));
                b.dirty=true;
                HIP_OK(hipMemcpy(b.tail,b.original,scales,hipMemcpyDeviceToDevice));
                HIP_OK(hipDeviceSynchronize());
                b.full->scales=reinterpret_cast<const uint32_t*>(b.tail);
            }
        } catch (...) {
            HIP_OK(hipSetDevice(before));
            throw;
        }
        HIP_OK(hipSetDevice(before));
    }
    float* index(int device,int i) const {
        if (device<1 || device>2 || i<0 || i>1) throw std::out_of_range("swarm index");
        return reinterpret_cast<float*>(bank[device-1].tail+scales+i*cache_bytes);
    }
    ~SwarmLoan() noexcept {
        if (!bank[0].backup && !bank[1].backup) return;
        // A failed fence or restore must never return a damaged session to C1.
        int before;
        HIP_OK(hipGetDevice(&before));
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipDeviceSynchronize());
        }
        for (int d:{1,2}) {
            auto& b=bank[d-1];
            HIP_OK(hipSetDevice(d));
            if (b.dirty) {
                HIP_OK(hipMemcpy(b.tail,b.backup,saved_bytes,hipMemcpyHostToDevice));
                HIP_OK(hipDeviceSynchronize());
                b.full->scales=b.original;
            }
            if (b.backup) HIP_OK(hipHostFree(b.backup));
        }
        HIP_OK(hipSetDevice(before));
    }
};
