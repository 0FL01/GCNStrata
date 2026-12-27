#pragma once
#include "shiftq.hpp"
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

    static_assert(hot==shiftq::rows && shiftq::count==2*count);
    // Device receipt dies after D2H; the host receipt must survive even
    // a refinement (the same prefix may be queried again).
    static constexpr size_t extra_bytes=4*(shiftq::count-count)*sizeof(Best);
    static_assert(shiftq::count<=count+topk_detail::capacity);
    const bool shifted=[] {
        const char* v=std::getenv("NEMO_D19_SHIFTQ");
        return v && v[0]=='1' && !v[1];
    }();
    SplitHead& split;
    float* scores=nullptr;
    Best *picks=nullptr, *receipt=nullptr;
    hipEvent_t received=nullptr; // GPU 3 delivered its hot shortlist
    Best items[topk_detail::capacity];
    float shifted_peak=0;
    int n=0;
    long drawn=0, clear=0, merged=0, dense=0, rejected=0, repaired=0, waits=0;
    double wait_ms=0;

    ColdHead(Stage& stage, SplitHead& target): split(target) {
        if (int(split.draft_order.size())!=4*hot || int(split.cold_order.size())!=rows || stage.device!=owner)
            throw std::runtime_error("deferred head needs the lexical half and GPU 3");
        stage.select();
        scores=stage.global.alloc(rows);
        picks=static_cast<Best*>(stage.global.reserve(entries*sizeof(Best)));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&receipt),entries*sizeof(Best),hipHostMallocPortable));
        HIP_OK(hipEventCreateWithFlags(&received,hipEventDisableTiming));
    }
    ColdHead(const ColdHead&)=delete;
    ~ColdHead() {
        (void)hipSetDevice(owner);
        (void)hipStreamSynchronize(split.part[owner].stream);
        if (received) (void)hipEventDestroy(received);
        if (receipt) (void)hipHostFree(receipt);
    }
    void report() const {
        std::cerr<<"head_defer drawn="<<drawn<<" clear="<<clear<<" merged="<<merged<<" dense="<<dense
                 <<" rejected="<<rejected<<" repaired="<<repaired<<" wait_ms="<<wait_ms/std::max(1l,waits)<<'\n';
    }
    // Same contract as SplitHead::project_host with a baton: hidden is its
    // coherent row and S3 may still be running. Leaves split.partial set.
    // Negative: a special value, the caller must project the full vocabulary.
    int project(const float* hidden, Best* host, const Baton& baton) {
        split.ranked=split.current=false;
        split.margin=-1;
        split.partial=true;
        const int span=shifted ? shiftq::count : count;
        auto start=[&](int d) {
            HIP_OK(hipSetDevice(d));
            auto& p=split.part[d];
            baton.follow(3,p.stream);
            move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            if (shifted) {
                Best* out=p.picks+SplitHead::rows/256+1;
                shiftq::project<<<hot/shiftq::tile,512,0,p.stream>>>(p.hot.q,p.hot.scales,p.input,p.scores,out,d*hot);
            } else p.hot.run(p.input,p.scores,hot,p.stream);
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
            if (!shifted) topk_detail::shortlist<keep,false,hot_tile><<<hot/(4*hot_tile),256,0,p.stream>>>(p.scores,out,d*hot);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(host+d*span,out,span*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
        }
        // Still on the owner. Its stream is not used again before certify,
        // except to compact a crowded hot shard.
        auto& p=split.part[owner];
        HIP_OK(hipEventRecord(received,p.stream));
        split.cold.run(p.input,scores,rows,p.stream);
        topk_detail::shortlist<keep,false><<<rows/(4*topk_detail::tile),256,0,p.stream>>>(scores,picks,0);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(receipt,picks,entries*sizeof(Best),hipMemcpyDeviceToHost,p.stream));
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            if (d==owner) HIP_OK(hipEventSynchronize(received));
            else HIP_OK(hipStreamSynchronize(split.part[d].stream));
        }
        const Best* top=host;
        if (shifted) {
            // Restore the original tile's lower-row tie break before
            // comparing with other tiles (first tile wins equal maxima).
            for (int i=0;i<4*span;i+=2*keep) {
                const Best *a=host+i, *b=a+keep;
                if (a->id<0 || b->id<0) return -1;
                if (b->score>a->score || (b->score==a->score && b->id<a->id)) a=b;
                if (!i || a->score>top->score) top=a;
            }
            shifted_peak=top->score;
        } else for (int i=0;i<4*count;i+=keep) {
            if (host[i].id<0) return -1;
            if (host[i].score>top->score) top=host+i;
        }
        return split.draft_order[top->id];
    }
    // Draw from the hot half only. Negative: use the full projection.
    int draw(Best* host, uint64_t seed) {
        if (shifted) {
            n=topk_detail::survivors<shiftq::count>(split.shards(),host,shifted_peak,std::log(min_p),items,hot);
        } else {
            float peak=host[0].score;
            for (int i=0;i<4*count;i+=keep) peak=std::max(peak,host[i].score);
            n=topk_detail::survivors(split.shards(),host,peak,std::log(min_p),items,hot);
        }
        for (int i=0;i<n;++i) items[i].id=split.draft_order[items[i].id];
        const int id=cold_draw::draw(items,n,seed);
        if (id>=0) ++drawn;
        return id;
    }
    // Wait for the cold half. Negative: use the full projection.
    int certify(int id, uint64_t seed) {
        const auto t0=std::chrono::steady_clock::now();
        HIP_OK(hipSetDevice(owner));
        HIP_OK(hipStreamSynchronize(split.part[owner].stream));
        wait_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        ++waits;
        const auto v=cold_draw::settle<keep>(items,n,id,receipt,entries,split.cold_order.data(),std::log(min_p),seed);
        ++(v.clear ? clear : v.id>=0 ? merged : dense);
        return v.id;
    }
};
