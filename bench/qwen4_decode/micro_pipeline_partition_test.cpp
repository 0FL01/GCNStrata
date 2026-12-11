#include "strata/core/qwen4_micro_pipeline.hpp"
#include <cassert>
#include <initializer_list>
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
    assert(qwen4_early_setting(nullptr)==0 && qwen4_early_setting("0")==0);
    assert(qwen4_early_setting("serial")==1 && qwen4_early_setting("overlap")==2);
    for (auto v : {"", "1", "on", "overlap ", "serial2"}) assert(qwen4_early_setting(v)==-1);
    for (int t=2; t<=8; ++t) {
        const int g=qwen4_micro_pipeline_groups(t,4);
        for (int l=0; l<10; ++l) {
            int next=l<3 ? 1 : 0; // prefix only computed row zero of layers 0..2
            for (int i=0; i<g; ++i) {
                const int a=qwen4_early_begin(i,l,qwen4_micro_pipeline_begin(t,g,i));
                const int b=qwen4_micro_pipeline_begin(t,g,i+1);
                assert(a==next && a<b);
                next=b;
            }
            assert(next==t);
        }
    }
    Qwen4EarlyPrefix prefix;
    bool resume=false;
    for (int t=1; t<=8; ++t) {
        prefix.submitted(71,349000);
        assert(!prefix.consume(71,349000,t,resume) && prefix.live() && !resume);
        prefix.drained(true);
        assert(prefix.consume(71,349000,t,resume) && resume==(t>1));
        assert(prefix.consume(71,349000,t,resume) && !resume);
    }
    for (int stale=0; stale<2; ++stale) {
        prefix.submitted(71,4);
        prefix.drained(true);
        assert(!prefix.consume(71+stale,5-stale,2,resume) && !resume && prefix.idle());
    }
    for (int ready=0; ready<2; ++ready) {
        prefix.submitted(71,4);
        if (ready) prefix.drained(true);
        prefix.drained(false); // route error or STOP after ask
        assert(prefix.consume(71,4,3,resume) && !resume && prefix.idle());
    }
    std::puts("PASS: early modes, cut, one-shot prefix, T1 fallback, stale and discarded rows");
    std::puts("PASS: all T1..8 partitions cover each row once, with balanced nonempty groups");
}
