#pragma once
// Included inside nemo after DraftHead. A restart draft has already scored
// the lexical half on GPU 3. Use those scores ONLY to name rows worth reading
// first. Project them on the target hidden with the original Q8 planes. This
// is not a certificate: Sail/Duet still cover every row in the original order.
namespace lumen {
using top_detail::Best;
constexpr int vocabulary=DraftHead::lexical, tile=512, ranks=4;
constexpr int rows=vocabulary/tile*ranks, tiles=rows/64, keep=4;
struct Row { int physical,id; };
static_assert(rows==1024 && vocabulary==131072 && ranks==4 && tiles==16);

// One wave per selected row. Fetch its aligned pair but accumulate only its
// own octets. Same 6 x 8 FMA, scale FMA and DPP tree as stream_four_rows.
__global__ void project(lex_detail::View local,lex_detail::View q3,lex_detail::View q2,
                        const Row* map,const Best* panel,const plane_detail::Inputs* x,float* y) {
    using namespace plane_detail;
    int i=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    // shortlist marks only the first entry on special tiles.
    if (panel[i&~(ranks-1)].id<0) {
        if (!lane) y[i]=__builtin_inff();
        return;
    }
    const int row=map[panel[i].id].physical;
    const auto v=row<65536 ? local : row<98304 ? q3 : q2;
    const int offset=row<65536 ? row : row%32768;
    float acc=0;
#pragma unroll
    for (int k=0;k<width/8;k+=64) {
        Octet weights[2]; __half scale[2];
        load_pairs(v.q,v.scales,width/8,offset&~1,k+lane,weights,scale);
        Inputs a=x[k+lane];
        Octet w=weights[offset&1];
        float dot=0;
#pragma unroll
        for (int j=0;j<8;++j) dot=fmaf(float(w[j]),a[j],dot);
        acc=fmaf(__half2float(scale[offset&1]),dot,acc);
    }
    acc=reduce_first(acc);
    if (!lane) y[i]=acc;
}
// Post just 512 bytes. Keep global IDs for ties; a crowded or exceptional
// panel is discarded before speculating, never interpreted as an empty tail.
__global__ void post(const float* scores,const Row* map,const Best* panel,Best* receipt) {
    // Nearby high-probability token groups should not crowd one receipt.
    int t=blockIdx.x*256+threadIdx.x, lane=t%64;
    // Do not send all rank-zero winners to only four receipt waves.
    int i=lane*tiles+((t/64)^(lane&(tiles-1)));
    unsigned bits=__float_as_uint(scores[i])&0x7fffffffu;
    if (__any(bits>=0x7f800000u || (bits && bits<0x00800000u))) {
        if (!lane) receipt[t/64*keep].id=-1;
        return;
    }
    Best item{scores[i],map[panel[i].id].id}, result{};
#pragma unroll
    for (int r=0;r<keep;++r) {
        Best best=top_detail::fold(item);
        if (lane==r) result=best;
        if (best.id==item.id) item.score=-__builtin_inff();
    }
    if (lane<keep) receipt[t/64*keep+lane]=result;
}

struct Preview {
    lex_detail::View local,q3,q2;
    Row* map=nullptr;
    Best *panels=nullptr,*receipt=nullptr;
    hipEvent_t ready=nullptr;
    // Only the far worker writes panels, in Fresh order. A new Fresh can
    // replace them only after the preceding preview has returned to the host
    // (or a redraw killed that entire generation before its projection).
    static constexpr int depth=3;
    Preview(Layer& layer,const DraftHead& head,lex_detail::View first):
        local(first),q3(head.joined3),q2(head.joined2) {
        std::vector<Row> index(vocabulary);
        // Strand::local is already sorted. joined3 and joined2 scatter the
        // second half to sorted slots; invert that permutation once.
        for (int i=0;i<vocabulary;++i) index[i]={i,head.joined_lex.at(i)};
        // In particular Q2's spill is at the END of this replica.
        std::vector<uint16_t> order(65536);
        HIP_OK(hipMemcpy(order.data(),q3.order,32768*sizeof(uint16_t),hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(order.data()+32768,q2.order,32768*sizeof(uint16_t),hipMemcpyDeviceToHost));
        for (int i=0;i<65536;++i) index[65536+order[i]].physical=65536+i;
        map=static_cast<Row*>(layer.reserve(vocabulary*sizeof(Row)));
        HIP_OK(hipMemcpy(map,index.data(),vocabulary*sizeof(Row),hipMemcpyHostToDevice));
        panels=static_cast<Best*>(layer.reserve(depth*rows*sizeof(Best)));
        HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming));
        try {
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&receipt),tiles*keep*sizeof(Best),
                                hipHostMallocPortable|hipHostMallocCoherent));
        } catch (...) { (void)hipEventDestroy(ready); throw; }
    }
    Preview(const Preview&)=delete;
    ~Preview() {
        (void)hipSetDevice(3);
        if (ready) (void)hipEventDestroy(ready);
        if (receipt) (void)hipHostFree(receipt);
    }
    void select(int depth_index,const float* scores,hipStream_t stream) {
        // Adjacent high-mass terms should not compete in a single draft tile.
        topk_detail::shortlist<ranks,false,tile,false,16><<<vocabulary/(4*tile),256,0,stream>>>(
            scores,panels+depth_index*rows,0);
        HIP_OK(hipGetLastError());
    }
    void issue(int depth_index,SplitHead::Part& p) {
        const auto* panel=panels+depth_index*rows;
        project<<<rows/4,256,0,p.stream>>>(local,q3,q2,map,panel,
            reinterpret_cast<const plane_detail::Inputs*>(p.input),p.scores);
        post<<<rows/256,256,0,p.stream>>>(p.scores,map,panel,receipt);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(ready,p.stream));
    }
    int collect(Best* items,double floor) {
        HIP_OK(hipSetDevice(3));
        HIP_OK(hipEventSynchronize(ready));
        float peak=-__builtin_inff();
        for (int i=0;i<tiles*keep;i+=keep) {
            if (receipt[i].id<0) return -1;
            peak=std::max(peak,receipt[i].score);
        }
        int n=0;
        for (int i=0;i<tiles*keep;i+=keep) {
            if (double(receipt[i+keep-1].score)-peak>=floor) return -1;
            for (int j=0;j<keep-1 && double(receipt[i+j].score)-peak>=floor;++j) items[n++]=receipt[i+j];
        }
        return n;
    }
};
} // namespace lumen
