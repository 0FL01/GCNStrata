#include <algorithm>
#include <cassert>
#include <cstddef>
#include <stdexcept>

namespace nemo::dsa_detail {
#include "../src/nemo/dsa_plan.hpp"
}
using namespace nemo::dsa_detail;

// Check the actual kernel extents independently of the planner. Positions
// are zero based, the last attended position passed to the kernels is not.
static void check(int pos,int n,size_t capacity) {
    auto p = BatchLayout::make(pos,n,capacity);
    assert(p.dense == std::clamp(top-pos,0,n) && p.sparse+p.dense==n);
    assert(p.bk+n*dim<=p.bv && p.bv+n*dim<=p.bik && p.bik+n*idim<=capacity);
    for (auto offset : {p.bk,p.bv,p.bik,p.ids,p.biq,p.biw,p.sel,p.bq,p.bo,p.parts})
        assert(offset % 4 == 0);
    assert(p.ids+p.sparse*top<=std::min(p.biq,p.bq));
    assert(p.biq+p.sparse*ih*idim<=p.biw && p.biw+p.sparse*ih<=p.sel);
    assert(p.sel+p.sparse*3072<=capacity);
    int groups=plan_select_groups(pos+p.dense+1,p.sparse,p.sel_avail);
    int last=pos+p.dense;
    for (int i=0;i<groups;++i) {
        int rows=p.sparse/groups+(i<p.sparse%groups);
        assert(rows>=2 || p.sparse==1);
        last+=rows;
        int pitch=(last+31)/32*32;
        int blocks=last<65536 ? (last+255)/256 : rows>1 ? 64 : 256;
        assert(p.sel+rows*(pitch+blocks*256+2)<=capacity);
        assert(hist_blocks(rows,last)==blocks && blocks*256>=512);
    }
    assert(last==pos+n);
    assert(p.bq+n*heads*dim<=p.bo && p.bo+n*heads*dim<=p.parts);
    for (bool sparse : {false,true}) {
        int rows=sparse ? p.sparse : p.dense;
        int first=pos+1+(sparse?p.dense:0);
        int count=plan_attend_groups(first,rows,sparse,p.attn_avail);
        for (int i=0;i<count;++i) {
            int m=rows/count+(i<rows%count);
            int tiles=((sparse?top:first+m-1)+tile-1)/tile;
            assert(p.parts+m*heads*tiles*stride<=capacity);
            first+=m;
        }
    }
}

int main() {
    for (size_t capacity : {16ull<<20,25ull<<20}) for (int n=2;n<=256;++n) {
        for (int pos=0;pos<=500000-n;pos+=256) check(pos,n,capacity);
        for (int edge : {2048,16384,65536,131072,250000,262144,500000})
            for (int pos=edge-n-1;pos<=std::min(edge+1,500000-n);++pos) check(pos,n,capacity);
    }
    // Crossing 65536 can make a *smaller* group cost more. Neither
    // the last group's layout nor a multi-row plan bounds a singleton.
    assert(plan_select_groups(65300,256,16000000)==3);
    assert(plan_select_groups(65300,256,17000000)==2);
    assert(plan_select_groups(65534,3,250000)==1);
    assert(plan_select_groups(65534,3,170000)==3);
    assert(hist_blocks(1,65536)==256 && hist_blocks(2,65536)==64);
    try { plan_select_groups(65534,3,131073); assert(false); }
    catch (const std::runtime_error&) {}
}
