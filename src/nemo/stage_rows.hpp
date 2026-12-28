// Included inside struct Stage. NEMO_D19_AXLE only.
//
// step() for one token, cut at its block boundaries. Two passes of one visit
// may alternate. Each owns a residual and names its GDP banks once; x, y and
// routed belong to the visit, so a pass that loses its turn first gets its
// deferred update. flush() rounds exactly as the fused form does, and is what
// step() itself uses wherever a visit ends.
struct Row {
    float* r=nullptr;
    Pending pending;
    std::vector<std::array<int,2>> banks; // read, written
};
std::array<Row,2> rows;
Row* hot=nullptr; // the row whose pending update names the visit scratch
long parked=0;    // deferred updates written out for another pass
void rows_init() {
    select();
    rows[0].r=r;
    rows[1].r=global.alloc(wide);
}
struct Lease {
    Stage& s;
    Row& row;
    Lease(Stage& stage,Row& mine): s(stage),row(mine) { swap(); }
    ~Lease() { swap(); }
    void swap() { std::swap(s.r,row.r); std::swap(s.pending,row.pending); }
};
const GDP& ring() const {
    for (auto& b:blocks) if (b->gdp) return *b->gdp;
    throw std::logic_error(bad_state);
}
// from: index in spec of the bank to continue, -1 for the committed one.
void open(Row& row,int from,bool trial) {
    forsake(row);
    row.banks.assign(blocks.size(),std::array<int,2>());
    for (size_t i=0;i<blocks.size();++i) if (blocks[i]->gdp) {
        auto& g=*blocks[i]->gdp;
        if (trial && g.trial>=0) throw std::logic_error(bad_banks);
        const int w=g.ring_free();
        row.banks[i][0]=from<0 ? g.committed : g.spec.at(from);
        row.banks[i][1]=w;
        if (trial) g.trial=w;
        else g.spec.push_back(w);
    }
}
void enter(Row& row,int token,int pos,const float* input) {
    Lease lease(*this,row);
    if (opens) {
        embed(&token,1);
        visual.overlay(r,pos,1,3,stream);
    } else move_rows(r,input,wide,hipMemcpyHostToDevice,stream);
}
void unit(Row& row,int k,int token,int pos,engram::Context& path) {
    if (hot && hot!=&row && hot->pending) {
        flush(hot->r,hot->pending,stream);
        ++parked;
    }
    hot=&row;
    Lease lease(*this,row);
    auto& b=*blocks.at(k);
    if (b.gdp) b.gdp->ring_open(row.banks[k][0],row.banks[k][1]);
    bool ran=false;
#ifdef NEMO_HYPERLOOP_LITE
    if (tail && b.idx>=Tail::first) {
        if (b.idx==Tail::first) {
            flush(r,pending,stream);
            tail->open(r,1,stream);
        }
        tail->one(blocks,k,r,pos,1,stream,fork.get());
        ran=true;
    }
#endif
    if (!ran && memo && !b.idx && !visual.rows.count(pos)) {
        first_row(token);
        ran=true;
    }
    if (!ran) {
        if (graft && b.idx==2) {
            flush(r,pending,stream);
            graft->decode(r,path,token,stream);
        }
        b.run(r,pos,1,stream,fork.get(),fused());
    }
    if (b.gdp) b.gdp->speculative=false;
    HIP_OK(hipGetLastError());
}
void leave(Row& row,float* output,hipEvent_t landed) {
    Lease lease(*this,row);
    flush(r,pending,stream);
    if (closes) {
        wide_input(r,read,gain,hidden,stream,1);
        move_rows(output,hidden,width,hipMemcpyDeviceToHost,stream);
    } else move_rows(output,r,wide,hipMemcpyDeviceToHost,stream);
    HIP_OK(hipGetLastError());
    HIP_OK(hipEventRecord(landed,stream));
}
void forsake(Row& row) {
    row.pending=Pending();
    if (hot==&row) hot=nullptr;
}
