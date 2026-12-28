#pragma once
// Included inside namespace nemo, after SplitHead.
//
// The target head reads 200 MB per GPU at the end of every cycle, hit or miss,
// while three of the four GPUs still have speculative work in flight. Half of
// those rows (the ones outside the draft's lexical half) almost never reach
// the .005 floor. Split the head in time instead of only in space:
//
//   all GPUs   hot half (131072 rows) -> provisional draw -> next cycle starts
//   GPU 3      cold half, behind its hot shard -> certificate, ~0.6 ms later
//
// GPU 3 has nothing to do then: stage 3 starts about 1 ms into a steady cycle
// and about 6 ms into a restart. The provisional ID is neither reported nor
// committed before the certificate (Session::decode_open), so the target,
// proposals, IDs and RNG are those of the full projection.
struct ColdHead {
    using Best=top_detail::Best;
    static constexpr int owner=3, keep=topk_detail::keep;
    static constexpr int hot=SplitHead::rows/2, rows=vocab/2;
    // Half the rows per shard in tiles of half the size: same receipt, same
    // odds of a crowded tile as the full projection.
    static constexpr int hot_tile=topk_detail::tile/2, count=hot/hot_tile*keep;
    static constexpr int entries=rows/topk_detail::tile*keep;
    static_assert(count==topk_detail::candidates/4 && hot%(4*hot_tile)==0);
    static constexpr double min_p=.005;

    SplitHead& split;
    float* scores=nullptr;
    Best *picks=nullptr, *receipt=nullptr;
    hipEvent_t received=nullptr; // GPU 3 delivered its hot shortlist
    // 16 Ki hot on each card. Interior cards own the middle and cold stripes.
    static constexpr int fast=lexical::simplex64::fast,middle=lexical::simplex64::through_middle;
    static_assert(keep==4 && rows==131072 && SplitHead::rows==65536);
    hipEvent_t release[3]={}; // 1 and 2 have delivered hot
    // With Helix the two interior cards verify disjoint stripes. The
    // first pair of receipts can be consumed before either stripe finishes.
    hipEvent_t halfway=nullptr, halfway2=nullptr;
    void relocate(Stage& stage) {
        if (early.empty() || !split.duet || stage.device!=1 || halfway)
            throw std::logic_error("unexpected cold partition");
        stage.select();
        HIP_OK(hipEventCreateWithFlags(&halfway,hipEventDisableTiming));
        HIP_OK(hipSetDevice(2));
        HIP_OK(hipEventCreateWithFlags(&halfway2,hipEventDisableTiming));
        stage.select();
    }
    std::vector<unsigned char> early;
    bool pending=false;
    bool previewed=false; // all four hot receipts still owed
    long panels=0, usable=0, corrected=0;
    double lead_ms=0;
    std::chrono::steady_clock::time_point released;
    long guarded=0, changed=0;
    Best items[topk_detail::capacity];
    int n=0;
    long drawn=0, clear=0, merged=0, dense=0, rejected=0, repaired=0, waits=0;
    double wait_ms=0;

    ColdHead(Stage& stage, SplitHead& target): split(target) {
        if (int(split.draft_order.size())!=4*hot || int(split.cold_order.size())!=rows || stage.device!=owner)
            throw std::runtime_error("deferred head needs the lexical half and GPU 3");
        stage.select();
        scores=stage.global.alloc(rows);
        picks=static_cast<Best*>(stage.global.reserve(entries*sizeof(Best)));
        const bool transit=!split.transit_order.empty();
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&receipt),(entries+(transit ? middle : 0))*sizeof(Best),
                            hipHostMallocPortable|(transit ? hipHostMallocCoherent : 0)));
        HIP_OK(hipEventCreateWithFlags(&received,hipEventDisableTiming));
        if (transit) {
            early.resize(vocab);
            for (int i=0;i<SplitHead::rows;++i) early[split.transit_order[i]]=1;
            for (int d:{1,2}) {
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipEventCreateWithFlags(&release[d],hipEventDisableTiming));
            }
            stage.select();
            std::cerr<<"mi50 sail hot=4x16384 middle=53248+12288 direct=1\n";
        }
    }
    ColdHead(const ColdHead&)=delete;
    ~ColdHead() {
        if (!early.empty()) for (int d=0;d<3;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamSynchronize(split.part[d].stream);
            if (release[d]) (void)hipEventDestroy(release[d]);
            if (d==2 && halfway2) (void)hipEventDestroy(halfway2);
            if (d==1 && halfway) (void)hipEventDestroy(halfway);
        }
        (void)hipSetDevice(owner);
        (void)hipStreamSynchronize(split.part[owner].stream);
        if (received) (void)hipEventDestroy(received);
        if (receipt) (void)hipHostFree(receipt);
    }
    void report() const {
        if (panels) std::cerr<<"lumen panels="<<panels<<" usable="<<usable<<" corrected="<<corrected
                             <<" to_certify_ms="<<lead_ms/std::max(1l,usable)<<'\n';
        if (!early.empty()) std::cerr<<"head_transit guarded="<<guarded<<" middle_changed="<<changed<<'\n';
        std::cerr<<"head_defer drawn="<<drawn<<" clear="<<clear<<" merged="<<merged<<" dense="<<dense
                 <<" rejected="<<rejected<<" repaired="<<repaired<<" wait_ms="<<wait_ms/std::max(1l,waits)<<'\n';
    }
    // Keep cold at receipt[0:entries]. Middle results trail fast in
    // physical order, never alias the host sampler or a later full pass.
    void sail_middle(int d) {
        const auto part=lexical::sail::spans[d+3];
        auto& p=split.part[d];
        auto view=split.transit[d];
        view.q+=lexical::sail::hot*(width/16);
        view.scales+=lexical::sail::hot*(width/64);
        view.run(p.input,p.scores,part.rows,p.stream);
        HIP_OK(hipGetLastError());
        topk_detail::shortlist<keep,false,256,true><<<part.rows/(4*256),256,0,p.stream>>>(
            p.scores,receipt+entries+part.first,part.base);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(d==1 ? halfway : halfway2,p.stream));
    }
    int transit_project(const float* hidden,const Baton& baton,lumen::Preview* preview,int panel) {
        auto start=[&](int d) {
            HIP_OK(hipSetDevice(d));
            auto& p=split.part[d];
            baton.follow(3,p.stream);
            move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            if (d==owner && preview) preview->issue(panel,p);
            const int rows_here=lexical::sail::hot;
            split.transit[d].run(p.input,p.scores,rows_here,p.stream);
            HIP_OK(hipGetLastError());
        };
        bool all=true;
        for (int d:{1,2,3,0}) {
            if (baton.shard[d]) start(d);
            else all=false;
        }
        if (!all) {
            baton.settle(3);
            for (int d:{1,2,3,0}) if (!baton.shard[d]) start(d);
        }
        for (int d:{0,2,3,1}) {
            HIP_OK(hipSetDevice(d));
            const auto part=lexical::sail::spans[d];
            auto& p=split.part[d];
            topk_detail::shortlist<keep,false,128,true><<<part.rows/(4*128),256,0,p.stream>>>(
                p.scores,receipt+entries+part.first,part.base);
            HIP_OK(hipGetLastError());
            if (d) HIP_OK(hipEventRecord(d==owner ? received : release[d],split.part[d].stream));
        }
        HIP_OK(hipSetDevice(1));
        sail_middle(1);
        stripe(1,0);
        HIP_OK(hipSetDevice(2));
        sail_middle(2);
        stripe(2,lexical::Duet::first);
        if (preview) {
            ++panels;
            n=preview->collect(items,std::log(min_p));
            if (n>0) {
                // As with the normal partial head, winner is only a device
                // ownership marker until whole() or the exact certificate.
                previewed=true;
                released=std::chrono::steady_clock::now();
                return std::max_element(items,items+n,[](Best a,Best b){ return a.score<b.score; })->id;
            }
        }
        return finish_hot();
    }
    int finish_hot() {
        previewed=false;
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            if (!d) HIP_OK(hipStreamSynchronize(split.part[d].stream));
            else HIP_OK(hipEventSynchronize(d==owner ? received : release[d]));
        }
        const auto* top=receipt+entries;
        for (int i=0;i<fast;i+=keep) {
            const auto* b=receipt+entries+i;
            if (b->id<0) return -1;
            if (b->score>top->score) top=b;
        }
        return split.transit_order[top->id];
    }
    int unpack(int size) {
        return cold_draw::unpack<keep>(receipt+entries,size,split.transit_order.data(),
                                      std::log(min_p),items,topk_detail::capacity);
    }
    void finish_middle() {
        HIP_OK(hipSetDevice(1));
        HIP_OK(hipEventSynchronize(halfway));
        HIP_OK(hipSetDevice(2));
        HIP_OK(hipEventSynchronize(halfway2));
        pending=false;
        n=unpack(middle);
    }
    void stripe(int d,int base) {
        constexpr int tile=topk_detail::tile;
        static_assert(tile==512 && keep==4);
        const int nr=lexical::Duet::rows(d);
        auto& p=split.part[d];
        split.late[d].run(p.input,p.scores,nr,p.stream);
        topk_detail::shortlist<keep,false><<<nr/(4*tile),256,0,p.stream>>>(p.scores,p.picks,base);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(receipt+base/tile*keep,p.picks,nr/tile*keep*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
    }
    void queue_cold() {
        auto& p=split.part[owner];
        float* y=scores;
        Best* out=picks;
        split.cold.run(p.input,y,rows,p.stream);
        topk_detail::shortlist<keep,false><<<rows/(4*topk_detail::tile),256,0,p.stream>>>(y,out,0);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(receipt,out,entries*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
    }
    // Same contract as SplitHead::project_host with a baton: hidden is its
    // coherent row and S3 may still be running. Leaves split.partial set.
    // Negative: a special value, the caller must project the full vocabulary.
    int project(const float* hidden, Best* host, const Baton& baton,
                lumen::Preview* preview=nullptr,int panel=-1) {
        split.ranked=split.current=false;
        split.margin=-1;
        split.partial=true;
        if (!early.empty()) return transit_project(hidden,baton,preview,panel);
        auto start=[&](int d) {
            HIP_OK(hipSetDevice(d));
            auto& p=split.part[d];
            baton.follow(3,p.stream);
            move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            p.hot.run(p.input,p.scores,hot,p.stream);
            HIP_OK(hipGetLastError());
        };
        bool all=true;
        for (int d=0;d<4;++d) {
            if (baton.shard[d]) start(d);
            else all=false;
        }
        if (!all) {
            baton.settle(3);
            for (int d=0;d<4;++d) if (!baton.shard[d]) start(d);
        }
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            auto& p=split.part[d];
            Best* out=p.picks+SplitHead::rows/256+1;
            topk_detail::shortlist<keep,false,hot_tile><<<hot/(4*hot_tile),256,0,p.stream>>>(p.scores,out,d*hot);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(host+d*count,out,count*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
        }
        // Still on the owner. Its stream is not used again before certify,
        // except to compact a crowded hot shard.
        auto& p=split.part[owner];
        HIP_OK(hipEventRecord(received,p.stream));
        queue_cold();
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            if (d==owner) HIP_OK(hipEventSynchronize(received));
            else HIP_OK(hipStreamSynchronize(split.part[d].stream));
        }
        const Best* top=host;
        for (int i=0;i<4*count;i+=keep) {
            if (host[i].id<0) return -1;
            if (host[i].score>top->score) top=host+i;
        }
        return split.draft_order[top->id];
    }
    // Draw from the hot half only. Negative: use the full projection.
    int draw(Best* host,uint64_t seed,int proposal) {
        if (!early.empty()) {
            pending=true;
            if (previewed) {
                const int id=cold_draw::draw(items,n,seed);
                // Never send a panel-only control token to the Pipe3 path.
                if (id>=1000) { ++usable; ++drawn; return id; }
                if (finish_hot()<0) return -1;
            }
            n=unpack(fast);
            // A missing primary risks a false miss and a complete S0
            // replay. Buy the middle verdict first in that case, or when
            // a crowded fast tile cannot prove the provisional CDF.
            if (n<1 || (proposal>=0 && !early[proposal])) {
                ++guarded;
                finish_middle();
            }
            const int id=cold_draw::draw(items,n,seed);
            if (id>=0) ++drawn;
            return id;
        }
        float peak=host[0].score;
        for (int i=0;i<4*count;i+=keep) peak=std::max(peak,host[i].score);
        n=topk_detail::survivors(split.shards(),host,peak,std::log(min_p),items,hot);
        for (int i=0;i<n;++i) items[i].id=split.draft_order[items[i].id];
        const int id=cold_draw::draw(items,n,seed);
        if (id>=0) ++drawn;
        return id;
    }
    // Wait for the cold half. Negative: use the full projection.
    int certify(int id, uint64_t seed) {
        const auto t0=std::chrono::steady_clock::now();
        const bool panel=previewed;
        if (panel) {
            lead_ms+=std::chrono::duration<double,std::milli>(t0-released).count();
            // Do not settle against the preview survivors. Rebuild the
            // complete hot + middle set, including any moved peak/ties.
            if (finish_hot()<0) return -1;
        }
        int provisional=id;
        if (pending) {
            finish_middle();
            provisional=cold_draw::draw(items,n,seed);
            if (panel) corrected+=provisional>=0 && provisional!=id;
            else changed+=provisional>=0 && provisional!=id;
        }
        if (split.duet) {
            HIP_OK(hipSetDevice(2));
            HIP_OK(hipStreamSynchronize(split.part[2].stream));
        }
        const int from=split.duet ? 1 : owner;
        HIP_OK(hipSetDevice(from));
        HIP_OK(hipStreamSynchronize(split.part[from].stream));
        wait_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        ++waits;
        const auto v=cold_draw::settle<keep>(items,n,provisional,receipt,entries,split.cold_order.data(),std::log(min_p),seed);
        ++(v.clear ? clear : v.id>=0 ? merged : dense);
        return v.id;
    }
};
