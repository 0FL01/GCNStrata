#pragma once
#include <algorithm>
#include <array>
#include <vector>

namespace nemo::d12 {
inline constexpr std::array<int,4> site{-1,12,26,36};
struct Controls { int open=-1,close=-1,tools=-1; };
struct Window {
    int start,end,mode,mask;
    float gain;
};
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
    std::vector<Row> rows;
    int capture=-1;
    void truncate(int common) {
        capture=-1;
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
} // namespace nemo::d12
