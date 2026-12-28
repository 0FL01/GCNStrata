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
    // 22/22/20 Ki hot on 0,2,3. Single 64 Ki middle on 1. 128 Ki cold on 3 as before.
    static constexpr int fast=lexical::simplex64::fast,middle=lexical::simplex64::through_middle;
    static_assert(keep==4 && rows==131072 && SplitHead::rows==65536);
    hipEvent_t release[3]={}; // 1 consumed hidden, 2 delivered first stripe
    // Helix keeps every GPU supplied: right after a draw GPU 3 owes the next
    // result (hit) or the next drafts (miss). GPU 1 owes nothing for a stage
    // time after a miss, so a second copy of the cold half runs there, behind
    // the middle rows. Same rows, order, tiles and receipts.
    bool away=false;
    lex_detail::View remote;
    float* remote_scores=nullptr;
    Best* remote_picks=nullptr;
    hipEvent_t halfway=nullptr; // the middle receipt landed, cold may still run
    void relocate(Stage& stage,const void* output) {
        if (early.empty() || stage.device!=1 || away) return;
        stage.select();
        if (split.duet) {
            HIP_OK(hipEventCreateWithFlags(&halfway,hipEventDisableTiming));
            away=true;
            return;
        }
        auto& pool=stage.global;
        constexpr size_t row=width/32*sizeof(QBlock), bytes=size_t(rows)*row, batch=2048;
        const auto* raw=static_cast<const unsigned char*>(output);
        auto temp=std::make_unique<unsigned char[]>(batch*row);
        auto* w=static_cast<unsigned char*>(pool.reserve(bytes));
        for (size_t i=0;i<size_t(rows);i+=batch) {
            for (size_t j=0;j<batch;++j)
                std::memcpy(temp.get()+j*row,raw+size_t(split.cold_order[i+j])*row,row);
            HIP_OK(hipMemcpy(w+i*row,temp.get(),batch*row,hipMemcpyHostToDevice));
        }
        repack_plane(w,bytes,width,rows);
        const auto* q=reinterpret_cast<const plane_detail::Pair*>(w);
        remote=lex_detail::View{q,plane_detail::scale_tail(q,rows,width/8),nullptr};
        remote_scores=pool.alloc(rows);
        remote_picks=static_cast<Best*>(pool.reserve(entries*sizeof(Best)));
        HIP_OK(hipEventCreateWithFlags(&halfway,hipEventDisableTiming));
        away=true;
    }
    std::vector<unsigned char> early;
    bool pending=false;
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
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&receipt),(entries+(transit ? middle : 0))*sizeof(Best),hipHostMallocPortable));
        HIP_OK(hipEventCreateWithFlags(&received,hipEventDisableTiming));
        if (transit) {
            early.resize(vocab);
            for (int i=0;i<SplitHead::rows;++i) early[split.transit_order[i]]=1;
            for (int d:{1,2}) {
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipEventCreateWithFlags(&release[d],hipEventDisableTiming));
            }
            stage.select();
            std::cerr<<"mi50 simplex64 fast=65536 middle=65536 cold=131072\n";
        }
    }
    ColdHead(const ColdHead&)=delete;
    ~ColdHead() {
        if (!early.empty()) for (int d=0;d<3;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamSynchronize(split.part[d].stream);
            if (release[d]) (void)hipEventDestroy(release[d]);
            if (d==1 && halfway) (void)hipEventDestroy(halfway);
        }
        (void)hipSetDevice(owner);
        (void)hipStreamSynchronize(split.part[owner].stream);
        if (received) (void)hipEventDestroy(received);
        if (receipt) (void)hipHostFree(receipt);
    }
    void report() const {
        if (!early.empty()) std::cerr<<"head_transit guarded="<<guarded<<" middle_changed="<<changed<<'\n';
        std::cerr<<"head_defer drawn="<<drawn<<" clear="<<clear<<" merged="<<merged<<" dense="<<dense
                 <<" rejected="<<rejected<<" repaired="<<repaired<<" wait_ms="<<wait_ms/std::max(1l,waits)<<'\n';
    }
    // Keep cold at receipt[0:entries]. Middle results trail fast in
    // physical order, never alias the host sampler or a later full pass.
    template<int Tile>
    void collect(int d,int base,int rows_here,int offset) {
        auto& p=split.part[d];
        static_assert(Tile==128 || Tile==256);
        const int size=rows_here/Tile*keep;
        topk_detail::shortlist<keep,false,Tile><<<rows_here/(4*Tile),256,0,p.stream>>>(p.scores,p.picks,base);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(receipt+entries+offset,p.picks,size*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
    }
    int transit_project(const float* hidden,const Baton& baton) {
        auto start=[&](int d) {
            HIP_OK(hipSetDevice(d));
            auto& p=split.part[d];
            baton.follow(3,p.stream);
            move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            if (d==1) HIP_OK(hipEventRecord(release[1],p.stream));
            split.transit[d].run(p.input,p.scores,lexical::simplex64::part(d).rows,p.stream);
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
        for (int d:{0,2,3}) {
            HIP_OK(hipSetDevice(d));
            const auto part=lexical::simplex64::part(d);
            collect<128>(d,part.base,part.rows,part.first);
            if (d) HIP_OK(hipEventRecord(d==2 ? release[2] : received,split.part[d].stream));
        }
        if (!away) queue_cold(); // last selected device is the owner, GPU3
        HIP_OK(hipSetDevice(1));
        collect<256>(1,SplitHead::rows,SplitHead::rows,fast);
        if (away) {
            HIP_OK(hipEventRecord(halfway,split.part[1].stream));
            if (split.duet) {
                // Both copies are queued after the corresponding early releases,
                // before either score buffer can be reused by the next projection.
                stripe(1,0);
                HIP_OK(hipSetDevice(2));
                stripe(2,lexical::Duet::first);
            } else queue_cold();
        }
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
        if (away) HIP_OK(hipEventSynchronize(halfway));
        else HIP_OK(hipStreamSynchronize(split.part[1].stream));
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
        auto& p=split.part[away ? 1 : owner];
        float* y=away ? remote_scores : scores;
        Best* out=away ? remote_picks : picks;
        (away ? remote : split.cold).run(p.input,y,rows,p.stream);
        topk_detail::shortlist<keep,false><<<rows/(4*topk_detail::tile),256,0,p.stream>>>(y,out,0);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(receipt,out,entries*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
    }
    // Same contract as SplitHead::project_host with a baton: hidden is its
    // coherent row and S3 may still be running. Leaves split.partial set.
    // Negative: a special value, the caller must project the full vocabulary.
    int project(const float* hidden, Best* host, const Baton& baton) {
        split.ranked=split.current=false;
        split.margin=-1;
        split.partial=true;
        if (!early.empty()) return transit_project(hidden,baton);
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
        int provisional=id;
        if (pending) {
            finish_middle();
            provisional=cold_draw::draw(items,n,seed);
            changed+=provisional>=0 && provisional!=id;
        }
        if (split.duet) {
            HIP_OK(hipSetDevice(2));
            HIP_OK(hipStreamSynchronize(split.part[2].stream));
        }
        const int from=away ? 1 : owner;
        HIP_OK(hipSetDevice(from));
        HIP_OK(hipStreamSynchronize(split.part[from].stream));
        wait_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        ++waits;
        const auto v=cold_draw::settle<keep>(items,n,provisional,receipt,entries,split.cold_order.data(),std::log(min_p),seed);
        ++(v.clear ? clear : v.id>=0 ? merged : dense);
        return v.id;
    }
};
