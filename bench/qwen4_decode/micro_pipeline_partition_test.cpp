#include "strata/core/qwen4_micro_pipeline.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace strata::core;
    for (int setting=2; setting<=4; setting+=2) for (int t=1; t<=8; ++t) {
        const int g=qwen4_micro_pipeline_groups(t,setting);
        assert(g>=1 && g<=setting && g<=t);
        assert(qwen4_micro_pipeline_begin(t,g,0)==0);
        assert(qwen4_micro_pipeline_begin(t,g,g)==t);
        int seen[8]={}, smallest=9, largest=0;
        for (int i=0; i<g; ++i) {
            const int a=qwen4_micro_pipeline_begin(t,g,i), b=qwen4_micro_pipeline_begin(t,g,i+1);
            assert(a>=0 && b<=t && b>a && (g==1 || b-a>=2));
            if (b-a<smallest) smallest=b-a;
            if (b-a>largest) largest=b-a;
            for (int row=a; row<b; ++row) ++seen[row];
        }
        assert(largest-smallest<=1);
        for (int row=0; row<t; ++row) assert(seen[row]==1);
    }
    static_assert(qwen4_micro_pipeline_groups(2,4)==1 && qwen4_micro_pipeline_groups(3,4)==1);
    static_assert(qwen4_micro_pipeline_groups(4,4)==2 && qwen4_micro_pipeline_groups(5,4)==2);
    static_assert(qwen4_micro_pipeline_groups(6,4)==3 && qwen4_micro_pipeline_groups(7,4)==3);
    static_assert(qwen4_micro_pipeline_groups(8,4)==4 && qwen4_micro_pipeline_groups(8,2)==2);
    assert(qwen4_anchor_mask(nullptr,0)==0 && qwen4_anchor_mask("0",2)==0);
    assert(qwen4_anchor_mask("2",2)<0 && qwen4_anchor_mask("",4)<0);
    assert(qwen4_anchor_mask("22",4)<0 && qwen4_anchor_mask("42",4)<0);
    assert(qwen4_anchor_mask("1",4)<0 && qwen4_anchor_mask("29",4)<0);
    const char* sizes[]={"", "1", "11", "12", "13", "122", "132", "1222", "1322"};
    for (int t=1; t<=8; ++t) {
        auto p=qwen4_micro_partition(t,4,qwen4_anchor_mask("2345678",4));
        assert(p.anchor==(t>1) && p.groups==int(std::strlen(sizes[t])));
        assert(p.begin(0)==0 && p.begin(p.groups)==t);
        for (int i=0; i<p.groups; ++i) assert(p.begin(i+1)-p.begin(i)==sizes[t][i]-'0');
        auto selected=qwen4_micro_partition(t,4,qwen4_anchor_mask("2345",4));
        assert(selected.anchor==(t>=2 && t<=5));
        if (!selected.anchor) {
            assert(selected.groups==qwen4_micro_pipeline_groups(t,4));
            for (int i=0; i<=selected.groups; ++i)
                assert(selected.begin(i)==qwen4_micro_pipeline_begin(t,selected.groups,i));
        }
    }
    std::puts("PASS: all T1..8 partitions cover each row once, balanced MICRO and anchor-first");
}
