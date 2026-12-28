#pragma once

// Included inside nemo after Session. Project through idle restart replicas
// during C3 to avoid contending with S1/S2. No weight transfer unless we
// actually need those two physical banks for the second 250K of the peer.
struct SwarmFold {
private:
    static constexpr size_t bytes=500000ull*(dsa_detail::row_slots<true>+dsa_detail::index_stride)*sizeof(float);
    static_assert(bytes==392000000 && bytes%256==0);
    SplitHead& head;
    SplitHead::Fold fold{};
    std::vector<char,PinnedAlloc<char>> backup[2];

    void locate(DraftHead& draft,int d) {
        constexpr size_t rows=SplitHead::rows;
        const auto& p=head.part[d];
        const auto base=reinterpret_cast<uintptr_t>(p.w);
        const auto tail=reinterpret_cast<uintptr_t>(head.transit[d].q)-base;
        const size_t length=tail/width+lexical::sail::rows(d);
        if (!base || base%256 || p.hot.q!=p.w || tail%(2*width) || length>vocab ||
            p.hot.scales!=plane_detail::scale_tail(p.hot.q,length,width/8) ||
            length*(width/32)*sizeof(QBlock)<bytes)
            throw std::runtime_error("invalid swarm fold extent");

        // The idle restart owns a full scores vector. Its picks are too
        // small for nucleus refinement; use the idle local draft scores.
        const int edge=DraftHead::host_of[d];
        const auto& view=d==1 ? head.restart1 : head.restart2;
        auto* scores=draft.extra[d].scores;
        auto* scratch=draft.part[edge].scores;
        if (!view.q || !view.scales || !view.order || !scores || !scratch ||
            DraftHead::count[d]!=rows || DraftHead::count[edge]*sizeof(float)<topk_detail::scratch_bytes(rows) ||
            reinterpret_cast<uintptr_t>(scratch)%alignof(top_detail::Best))
            throw std::runtime_error("invalid swarm fold restart");
        fold.scores[d-1]=scores;
        fold.shards[d]={edge,head.part[edge].stream,scores,reinterpret_cast<top_detail::Best*>(scratch)};
    }
    void transfer(bool restore) {
        int before;
        HIP_OK(hipGetDevice(&before));
        try {
            for (int d:{1,2}) {
                HIP_OK(hipSetDevice(d));
                auto& p=head.part[d];
                auto* host=backup[d-1].data();
                if (restore) HIP_OK(hipMemcpyAsync(p.w,host,bytes,hipMemcpyHostToDevice,p.stream));
                else HIP_OK(hipMemcpyAsync(host,p.w,bytes,hipMemcpyDeviceToHost,p.stream));
            }
            for (int d:{1,2}) {
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipStreamSynchronize(head.part[d].stream));
            }
        } catch (...) {
            // Never recycle a pinned destination with an outstanding DMA.
            for (int d:{1,2})
                if (hipSetDevice(d)!=hipSuccess || hipStreamSynchronize(head.part[d].stream)!=hipSuccess)
                    std::terminate();
            HIP_OK(hipSetDevice(before));
            throw;
        }
        HIP_OK(hipSetDevice(before));
    }
public:
    SwarmFold(const SwarmFold&)=delete;
    SwarmFold& operator=(const SwarmFold&)=delete;
    explicit SwarmFold(Session& s):head(s.split ? *s.split : throw std::runtime_error("missing split head")) {
        if (!head.duet || head.folded || !s.draft_head || (s.helix && s.helix->live) || s.device_winner>=0)
            throw std::runtime_error("swarm fold requires idle Zenith");
        fold.shards=head.shards();
        for (int d:{1,2}) locate(*s.draft_head,d);
        head.folded=&fold;
    }
    bool borrowed=false;
    void lend() {
        if (borrowed) throw std::logic_error("swarm fold already lent");
        for (auto& b:backup) b.resize(bytes);
        transfer(false);
        borrowed=true;
    }
    float* table(int d) const {
        if (!borrowed || (d!=1 && d!=2)) throw std::out_of_range("swarm fold device");
        return static_cast<float*>(head.part[d].w);
    }
    ~SwarmFold() noexcept {
        if (!borrowed) {head.folded=nullptr;return;}
        int before;
        HIP_OK(hipGetDevice(&before));
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipDeviceSynchronize());
        }
        transfer(true);
        head.folded=nullptr;
        HIP_OK(hipSetDevice(before));
    }
};
