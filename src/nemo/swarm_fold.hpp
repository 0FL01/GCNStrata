#pragma once
#include "swarm_head.hpp"

// Included inside nemo after Session. Project through idle restart replicas
// during C3 to avoid contending with S1/S2. No weight transfer unless we
// actually need those two physical banks for the second 250K of the peer.
struct SwarmFold {
private:
    static constexpr size_t bytes=500000ull*(dsa_detail::row_slots<true>+dsa_detail::index_stride)*sizeof(float);
    static_assert(bytes==392000000 && bytes%256==0);
    SplitHead& head;
    top_detail::Best* receipt=nullptr;
    SplitHead::Fold fold{};
    std::vector<char,PinnedAlloc<char>> backup[2];

    // Before the KV loan only: move a prefix of each interior full view
    // onto its edge replica. A single physical index space covers both
    // score buffers for a quarter: [edge prefix | interior suffix].
    static constexpr int quarter=SplitHead::rows;
    int cut=0;
    lex_detail::View prefix[2]{};
    std::vector<int> ids;
    std::vector<float,PinnedAlloc<float>> dense;

    void partition() {
        std::vector<uint16_t> local(quarter),replica(quarter);
        ids.resize(vocab);
        dense.resize(vocab);
        for (int d=0;d<4;++d) {
            auto read=[&](int owner,lex_detail::View v,std::vector<uint16_t>& dst) {
                HIP_OK(hipSetDevice(owner));
                HIP_OK(hipMemcpy(dst.data(),v.order,quarter*sizeof(uint16_t),hipMemcpyDeviceToHost));
            };
            read(d,head.part[d].full,local);
            for (int i=0;i<quarter;++i) ids[d*quarter+i]=d*quarter+local[i];
            // Q1 starts at zero on both banks. Q2 hot rows are a suffix
            // on GPU3, not at the same offset as on GPU2. Prove the whole
            // moved interval agrees before issuing any shortened grid.
            if (cut && (d==1 || d==2)) {
                auto v=d==1 ? head.restart1 : head.restart2;
                read(DraftHead::host_of[d],v,replica);
                auto first=std::find(replica.begin(),replica.end(),local.front());
                if (replica.end()-first<cut || (first-replica.begin())%2 ||
                    !std::equal(local.begin(),local.begin()+cut,first))
                    throw std::runtime_error("invalid swarm split replica");
                prefix[d-1]=swarm_head::slice(v,int(first-replica.begin()));
            }
        }
        HIP_OK(hipSetDevice(3));
    }
    void project_split(Session& s,const float* hidden) {
        head.ranked=head.current=head.partial=false;
        head.margin=-1;
        for (int d:{0,3,1,2}) {
            HIP_OK(hipSetDevice(d));
            auto& p=head.part[d];
            const bool edge=d==0 || d==3;
            const int start=edge ? 0 : cut;
            const int n=edge ? quarter+cut : quarter-cut;
            if (d!=3) move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            const auto* x=d==3 ? s.stages[3]->hidden : p.input;
            swarm_head::project<true><<<n/16,256,0,p.stream>>>(swarm_head::slice(p.full,start),
                prefix[d/3],reinterpret_cast<const plane_detail::Inputs*>(x),p.scores,fold.scores[d/3]);
            HIP_OK(hipGetLastError());
        }
        auto rank=[&](int d,const float* scores,int base,int n) {
            HIP_OK(hipSetDevice(d));
            topk_detail::shortlist<topk_detail::keep,false,topk_detail::tile,true>
                <<<n/(4*topk_detail::tile),256,0,head.part[d].stream>>>(scores,
                    receipt+base/topk_detail::tile*topk_detail::keep,base);
            HIP_OK(hipGetLastError());
        };
        for (int d:{0,3}) {
            rank(d,head.part[d].scores,d*quarter,quarter);
            if (cut) rank(d,fold.scores[d/3],(d==0?1:2)*quarter,cut);
        }
        for (int d:{1,2}) rank(d,head.part[d].scores,d*quarter+cut,quarter-cut);
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(head.part[d].stream));
        }
    }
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
        const char* flag=std::getenv("NEMO_D21_HEAD");
        const char* mode=std::getenv("NEMO_D21_SPLIT");
        if (mode && std::strcmp(mode,"0")) {
            static_assert(quarter/8%(4*topk_detail::tile)==0);
            if (!std::strcmp(mode,"1")) cut=quarter/4;
            else if (!std::strcmp(mode,"eighth")) cut=quarter/8;
            else if (!std::strcmp(mode,"three-eighths")) cut=3*quarter/8;
            else if (std::strcmp(mode,"four")) throw std::runtime_error("invalid NEMO_D21_SPLIT");
            if (!s.cold || s.cold->early.empty() || !s.cold->receipt || head.margin_host)
                throw std::runtime_error("swarm split requires Sail");
            partition();
        }
        if ((split_active() || (flag && !std::strcmp(flag,"1"))) && s.cold && !s.cold->early.empty() && !head.margin_host)
            receipt=s.cold->receipt; // coherent for Sail; idle until C1 resumes
        head.folded=&fold;
    }
    // After S3 lands: the stage's device hidden is still live, and the
    // host copy is pinned. Fence both edges before S3 can reuse it. Keep
    // all four canonical score planes for dense retry, STOP and final rows.
    void project(Session& s,const float* hidden,top_detail::Best* host) {
        if (split_active()) { project_split(s,hidden); return; }
        if (!receipt) { head.project_host(hidden,host); return; }
        constexpr int rows=SplitHead::rows;
        static_assert(ColdHead::entries+ColdHead::middle>=topk_detail::candidates);
        head.ranked=head.current=head.partial=false;
        head.margin=-1;
        for (int d:{0,3}) {
            HIP_OK(hipSetDevice(d));
            auto& p=head.part[d];
            if (!d) move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            auto* x=d ? s.stages[3]->hidden : p.input;
            swarm_head::project<false><<<2*rows/16,256,0,p.stream>>>(p.full,d ? head.restart2 : head.restart1,
                reinterpret_cast<const plane_detail::Inputs*>(x),p.scores,fold.scores[d/3]);
            HIP_OK(hipGetLastError());
        }
        for (int d:{0,1,3,2}) {
            const auto& shard=fold.shards[d];
            HIP_OK(hipSetDevice(shard.device));
            topk_detail::shortlist<topk_detail::keep,false,topk_detail::tile,true>
                <<<rows/(4*topk_detail::tile),256,0,shard.stream>>>(shard.scores,receipt+d*SplitHead::count,d*rows);
            HIP_OK(hipGetLastError());
        }
        for (int d:{0,3}) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(head.part[d].stream));
        }
        // sample() needs refinement space after the receipt. Leave the
        // ColdHead allocation alone beyond the short list. No top-1 user
        // in Swarm; only exceptional tiles need the ordinary finite check.
        for (int i=0;i<topk_detail::candidates;i+=topk_detail::keep)
            if (receipt[i].id<0) { head.project_host(hidden,host); return; }
        std::copy_n(receipt,topk_detail::candidates,host);
        head.ranked=true;
    }
    bool borrowed=false;
    bool split_active() const { return !borrowed && !ids.empty(); }
    // Physical tiles still bound every omitted score. A passing fourth
    // (including ties) requires a dense retry, never ordinary shard
    // refinement: those shards do not own complete canonical quarters.
    int draw_split(std::vector<float>& logits,bool last,uint64_t seed) {
        if (!last) {
            top_detail::Best items[topk_detail::capacity];
            int n=cold_draw::unpack<topk_detail::keep>(receipt,topk_detail::candidates,
                ids.data(),std::log(.005),items,topk_detail::capacity);
            if (n>0) return cold_draw::draw(items,n,seed);
        }
        // Drain all copies before reusing scores. The Swarm worker error
        // path also fences all devices before releasing this pinned buffer.
        for (int d:{0,3,1,2}) {
            HIP_OK(hipSetDevice(d));
            const auto& p=head.part[d];
            const bool edge=d==0 || d==3;
            const int start=edge ? 0 : cut;
            HIP_OK(hipMemcpyAsync(dense.data()+d*quarter+start,p.scores,(quarter-start)*sizeof(float),
                                  hipMemcpyDeviceToHost,p.stream));
            if (edge && cut)
                HIP_OK(hipMemcpyAsync(dense.data()+(d==0?1:2)*quarter,fold.scores[d/3],cut*sizeof(float),
                                      hipMemcpyDeviceToHost,p.stream));
        }
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipStreamSynchronize(head.part[d].stream));
        }
        for (int i=0;i<vocab;++i) {
            if (!std::isfinite(dense[i])) throw std::runtime_error("invalid swarm split scores");
            logits[ids[i]]=dense[i];
        }
        return last ? -1 : sample_cpu(logits,1,1,0,seed,.005);
    }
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
