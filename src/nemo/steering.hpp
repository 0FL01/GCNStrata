#pragma once
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace nemo::d12 {
inline constexpr std::array<int,4> site{-1,12,26,36};
// Only these D11 graphs have a single block-12 input on stage 1 and
// unchanged Pipe3 placement of the other two observation sites.
inline bool recipe_allowed(std::string_view name) {
    return name=="off" || name=="12:12:1:0:0:steer:-1" || name=="12:12:2:1:0.5:steer:-1";
}
struct Controls { int open=-1,close=-1,tools=-1; };
struct Window {
    int start,end,mode,mask;
    float gain;
};
struct DepthWindow { int start,end,mode; };
struct Row {
    int opened=-1,closed=-1,boundary=-1,event=-1;
    bool blocked=false;
};
// Only the active branch. A row is derived from its direct parent and input
// ID, never a speculative cursor. Earlier rows survive checkpoint rewinds.
struct Plan {
    Controls ids;
    int inst,results,args;
    std::vector<Window> windows;
    std::vector<DepthWindow> depths;
    std::vector<Row> rows;
    int capture=-1;
    void select_depth(int committed,int start,int span,int mode) {
        const int ctx=int(rows.size());
        if(start<committed || start>=ctx || span<0 || span>ctx-start || mode<0 || mode>2 ||
           (!depths.empty() && start<=depths.back().start) || depths.size()>=1024)
            throw std::runtime_error("invalid D12 depth window");
        depths.push_back({start,span?start+span:ctx,mode});
    }
    int depth_at(int pos) const {
        auto it=std::upper_bound(depths.begin(),depths.end(),pos,
            [](int p,const DepthWindow& w){return p<w.start;});
        if(it==depths.begin()) return 2;
        const auto& w=*--it;
        return pos<w.end ? w.mode : 2;
    }
    // Expired and paid-zero events still belong to the committed history.
    bool plain() const { return windows.empty() && depths.empty(); }
    void restore_plain(const std::vector<int>& tokens) {
        if(!plain()) throw std::runtime_error("D12 donor over causal history");
        capture=-1;
        for(int i=0;i<int(tokens.size());++i) set(i,tokens[i]);
    }
    void begin_prompt(int common,int committed) {
        if(common==committed) return;
        if(capture>=committed || (!windows.empty() && windows.back().start>=committed) ||
           (!depths.empty() && depths.back().start>=committed))
            throw std::runtime_error("D12 armed on divergent prefix: rewind before arming");
        truncate(common);
    }
    void truncate(int common) {
        capture=-1;
        while(!depths.empty() && depths.back().start>=common) depths.pop_back();
        if(!depths.empty()) depths.back().end=std::min(depths.back().end,common);
        while(!windows.empty() && windows.back().start>=common) windows.pop_back();
        if(!windows.empty()) windows.back().end=std::min(windows.back().end,common);
    }
    void set(int pos,int id) {
        Row r=pos ? rows[pos-1] : Row{};
        r.event=-1;
        if(id==inst || id==results) { r=Row{}; r.boundary=pos; }
        if(id==ids.open) r.opened=pos;
        if(id==ids.close) r.closed=pos;
        if(id==ids.tools || id==args || id==2) r.blocked=true;
        auto it=std::upper_bound(windows.begin(),windows.end(),pos,
            [](int p,const Window& w){return p<w.start;});
        if(it!=windows.begin()) {
            const auto& w=*--it;
            // Mode 0 includes the prompt edge; 1 requires an open thought;
            // 2 continues into plain answers. Never cross a tool or EOS.
            if(pos<w.end && !r.blocked && r.boundary<=w.start && (w.mode==2 || r.closed<w.start) &&
               (w.mode!=1 || r.opened>r.closed)) r.event=int(it-windows.begin());
        }
        rows[pos]=r;
    }
};
// Group only adjacent rows with identical arithmetic. Advance THINK age on
// every row (including off), but never consume the next group's first ID.
struct Run { int count,start_age,mode; };
template<class Think>
Run depth_run(const Think& controls,const Plan* plan,int base,const int* ids,int pos,int n,int& age) {
    auto mode=[&](int i,int a) {
        if(a<=64) return 0;
        return plan && !plan->depths.empty() ? plan->depth_at(pos+i) : base;
    };
    age=controls.age(age,ids[0]);
    Run run{1,age,mode(0,age)};
    while(run.count<n) {
        int next=controls.age(age,ids[run.count]);
        if(mode(run.count,next)!=run.mode) break;
        age=next;
        ++run.count;
    }
    return run;
}
} // namespace nemo::d12
