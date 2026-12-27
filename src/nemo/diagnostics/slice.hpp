#pragma once
// Lab only, inside nemo. One rotating block per Pipe3 stage invocation.
// Compare stage-only (0), block (1), join (2), main (3), side (4).
// Never infer the winning branch from separately instrumented passes.
namespace slice {
inline bool trace_enabled() {
    const char* p=std::getenv("NEMO_D19_TRACE");
    return p && !std::strcmp(p,"1");
}
enum Lane { none, steady_a, steady_b, steady_c, restart_a, restart_b, restart_c, sibling };
enum Point { begin, end, blank, block, joined, fork, main_start, side_start, main_done, side_done,
             project, projected, prepared, recurrent, output, index, scored, selected, cached, attended,
             shared, up, route, compressed, mx_up, mx_down, count };
using Tick=unsigned long long;
struct Row { Tick t[count]; };
__global__ void stamp(Tick* p) { *p=wall_clock64(); }
struct Sample { int lane, idx, mode; };
inline thread_local Sample target{};
inline thread_local Row *row=nullptr, *active=nullptr;
inline void mark(Point p,hipStream_t s,int mode=3) {
    if (active && target.mode==mode) stamp<<<1,1,0,s>>>(active->t+p);
}
struct BlockScope {
    BlockScope(int idx,hipStream_t s) {
        if (row && idx==target.idx) {
            active=row;
            mark(block,s,1);
        }
    }
    ~BlockScope() { active=nullptr; }
};
struct Buffer {
    static constexpr int limit=32768;
    Row* gpu=nullptr;
    std::vector<Sample> samples;
    unsigned seq[8]{};
    int dropped=0;
    void open(Layer& l) {
        if (!trace_enabled()) return;
        samples.reserve(limit);
        gpu=static_cast<Row*>(l.reserve(limit*sizeof(Row)));
        HIP_OK(hipMemset(gpu,0,limit*sizeof(Row)));
    }
    // Same single writer as Stage, including its S2 range lock. Do not
    // correlate clocks across GPUs or charge a predecessor gate to this stage.
    void report(int device) const {
        if (samples.empty()) return;
        int khz=0;
        std::vector<Row> rows(samples.size());
        if (hipDeviceSynchronize()!=hipSuccess || hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,device)!=hipSuccess || khz<=0 ||
            hipMemcpy(rows.data(),gpu,rows.size()*sizeof(Row),hipMemcpyDeviceToHost)!=hipSuccess) {
            std::fprintf(stderr,"d19 error=1 gpu=%d\n",device); return;
        }
        struct Mean { Tick sum=0,n=0; };
        std::map<std::array<int,3>,std::map<std::string_view,Mean>> groups;
        for (size_t i=0;i<rows.size();++i) {
            auto [lane,idx,mode]=samples[i];
            auto* t=rows[i].t;
            if (!t[end]) continue;
            auto& g=groups[{lane,mode,idx}];
            auto add=[&](std::string_view name,Tick x) { auto& m=g[name]; m.sum+=x; ++m.n; };
            auto span=[&](const char* name,Point a,Point b) {
                if (t[a] && t[b]>=t[a]) add(name,t[b]-t[a]);
            };
            span("stage",begin,end); span("blank",begin,blank); span("block",block,joined);
            span("fork_main",fork,main_start); span("fork_side",fork,side_start);
            span("main",main_start,main_done); span("side",side_start,side_done);
            span("wait",main_done,joined);
            if (t[main_done] && t[side_done]) {
                Tick last=std::max(t[main_done],t[side_done]);
                add("side_late",last-t[main_done]); add("main_late",last-t[side_done]);
                if (t[joined]>=last) add("join_gap",t[joined]-last);
                Tick stop=std::min(t[main_done],t[side_done]);
                add("overlap",stop-std::min(stop,std::max(t[main_start],t[side_start])));
                add("side_last_pct",t[side_done]>t[main_done] ? 100 : 0);
            }
            span("gdp_q8",project,projected); span("prep",projected,prepared);
            span("recur",prepared,recurrent); span("gdp_out",recurrent,output);
            span("index",project,index); span("score",index,scored); span("select",scored,selected);
            span("kv_wait",selected,cached); span("attend",cached,attended); span("dsa_out",attended,output);
            span("shared_up",shared,up); span("shared_down",up,main_done);
            span("pre_route",side_start,route); span("router_compress",route,compressed);
            span("mx_up",compressed,mx_up); span("mx_down",mx_up,mx_down); span("mix_expand",mx_down,side_done);
        }
        std::fprintf(stderr,"d19 gpu=%d khz=%d dropped=%d\n",device,khz,dropped);
        for (auto& [key,means]:groups) {
            std::ostringstream line;
            line<<"d19 gpu="<<device<<" lane="<<key[0]<<" mode="<<key[1]<<" block_id="<<key[2];
            for (auto& [name,m]:means) line<<' '<<name<<'='<<(name=="side_last_pct" ? m.sum : m.sum*1000000/khz)/m.n<<':'<<m.n;
            std::fprintf(stderr,"%s\n",line.str().c_str()); // mean ns:count
        }
    }
};
struct Pass {
    Pass(Buffer& b,Lane lane,int first,int last,hipStream_t s) {
        if (!b.gpu || !lane || first>=last) return;
        if (b.samples.size()==Buffer::limit) { ++b.dropped; return; }
        unsigned k=b.seq[lane]++;
        int mode=k%5;
        target={lane,mode ? first+int(k/5%(last-first)) : -1,mode};
        row=b.gpu+b.samples.size();
        b.samples.push_back(target);
        stamp<<<1,1,0,s>>>(row->t+begin);
        if (!mode) stamp<<<1,1,0,s>>>(row->t+blank);
    }
    void finish(hipStream_t s) { if (row) stamp<<<1,1,0,s>>>(row->t+end); }
    ~Pass() { row=nullptr; }
};
} // namespace slice
