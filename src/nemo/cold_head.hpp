#pragma once
// Included inside namespace nemo, after SplitHead.
//
// Schedule the 16 producers of one striped shortlist tile together, so
// completed tiles can leave for the host while later weights are in flight.
// Only the arrival counters are atomic, in local HBM. Each stream adds 16
// per tile per invocation, preserving the low-bit phase even at wraparound.
__global__ void __launch_bounds__(256) post_hot(lex_detail::View view, const plane_detail::Inputs* x,
        float* scores, unsigned* arrivals, top_detail::Best* host, int base) {
    constexpr int tile=topk_detail::tile/2, tiles=(SplitHead::rows/2)/tile;
    static_assert(tile==256);
    const int t=blockIdx.x/16, part=blockIdx.x%16;
    const int row=((part/4)*tiles+t)*64+(part%4)*16;
    plane_detail::stream_four_rows<width/8>(view.q,view.scales,x,scores,row);
    // Publish all four waves before release; distribute the final acquire
    // before wave zero rereads scores. No CTA waits for another to run.
    __shared__ unsigned ticket;
    __syncthreads();
    if (!threadIdx.x)
        ticket=__hip_atomic_fetch_add(arrivals+t,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (threadIdx.x<64 && (ticket&15)==15)
        topk_detail::shortlist_wave<topk_detail::keep,false,tile,true>(scores,host,base,t,tiles);
}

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
        auto start=[&](int d) {
            HIP_OK(hipSetDevice(d));
            auto& p=split.part[d];
            baton.follow(3,p.stream);
            move_rows(p.input,hidden,width,hipMemcpyHostToDevice,p.stream);
            if (p.arrivals) {
                post_hot<<<hot/16,256,0,p.stream>>>(p.hot,reinterpret_cast<const plane_detail::Inputs*>(p.input),
                                                   p.scores,p.arrivals,host+d*count,d*hot);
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
        if (split.part[0].arrivals) HIP_OK(hipSetDevice(owner));
        else for (int d=0;d<4;++d) {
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
        for (int i=0;i<4*count;i+=keep) {
            if (host[i].id<0) return -1;
            if (host[i].score>top->score) top=host+i;
        }
        return split.draft_order[top->id];
    }
    // Draw from the hot half only. Negative: use the full projection.
    int draw(Best* host, uint64_t seed) {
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
        HIP_OK(hipSetDevice(owner));
        HIP_OK(hipStreamSynchronize(split.part[owner].stream));
        wait_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        ++waits;
        const auto v=cold_draw::settle<keep>(items,n,id,receipt,entries,split.cold_order.data(),std::log(min_p),seed);
        ++(v.clear ? clear : v.id>=0 ? merged : dense);
        return v.id;
    }
};
