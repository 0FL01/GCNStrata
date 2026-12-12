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
    assert(qwen4_micro_shape(nullptr).valid(0,0));
    assert(!qwen4_micro_shape("0").matches(4));
    const char* invalid[] = {"", "1", "11", "111", "22", "11112", "122221", "121 ", "121,1221", "13", "1120"};
    for (auto rows : invalid) assert(!qwen4_micro_shape(rows).valid(4,8));
    using strata::kernels::micro_handoff_epoch_valid;
    static_assert(!micro_handoff_epoch_valid(0) && micro_handoff_epoch_valid(5));
    static_assert(!micro_handoff_epoch_valid(6) && !micro_handoff_epoch_valid(UINT32_MAX));
    const auto bookends = qwen4_micro_shape("12221");
    constexpr int cuts[] = {0, 1, 3, 5, 7, 8};
    assert(bookends.matches(8) && bookends.count == 5);
    for (int i=0; i<=5; ++i) assert(bookends.begin(i)==cuts[i]);
    int accepted = 0;
    for (int n=1; n<=6; ++n) for (int mask=0; mask<(1<<n); ++mask) {
        char rows[7] = {};
        int width = 0;
        for (int i=0; i<n; ++i) {
            rows[i] = '1' + ((mask>>i)&1);
            width += rows[i]-'0';
        }
        const auto shape = qwen4_micro_shape(rows);
        if (!shape.valid(4,8)) continue;
        ++accepted;
        assert(!shape.valid(2,8) && !shape.valid(0,8) && !shape.valid(4,7));
        assert(n==shape.count && n<=5 && (width==4 || width==6 || width==8));
        for (int t=1; t<=8; ++t) assert(shape.matches(t)==(t==width));
        assert(shape.begin(0)==0 && shape.begin(n)==width);
        assert(n<=strata::kernels::kMicroMaxGroups && (n<5 || width==8));
        for (int i=0; i<n; ++i) {
            assert(micro_handoff_epoch_valid(i+1));
            assert(shape.begin(i+1)-shape.begin(i)==rows[i]-'0');
        }
    }
    assert(accepted==20); // T4: 3 + all-single, T6: 6, T8: 10
    std::puts("PASS: all T1..8 partitions cover each row once, balanced defaults and 20 single-width overrides");
}
