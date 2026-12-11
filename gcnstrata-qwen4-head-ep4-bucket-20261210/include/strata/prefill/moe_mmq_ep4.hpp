#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
namespace strata::prefill::mmq {
inline constexpr const char* kEP4CountBucketMath="qwen4-head-ep4-gdn4-qsa2-count-buckets-v1";
inline constexpr int kEP4CountWidths[7]={8,16,24,32,40,48,64};
inline constexpr int kEP4CountExperts=64,kEP4CountMaxTokens=512;
// First minimum ceil(count/J), in increasing J, among admitted native tiles.
// This explicit per-expert choice is independent of rectangular group mates.
inline int ep4_count_width(int count,unsigned mask){
    if(count<1||count>512||!mask||(mask&~127u))return -1;
    int best=-1,tiles=0x7fffffff;
    for(int i=0;i<7;++i)if(mask&(1u<<i)){
        const int n=(count+kEP4CountWidths[i]-1)/kEP4CountWidths[i];
        if(n<tiles){best=i;tiles=n;}
    }
    return best;
}
struct EP4CountSelector {
    uint8_t width[2][513]{};
    int32_t grid_columns[2][7]{};
    int32_t tile_rows[2][7]{}; // exact admitted native I, diagnostic only
    uint32_t mask[2]{};
};
struct EP4CountBucketSet {
    int32_t size[7]{},columns[7]{};
    int32_t expert[7][64]{},prefix[7][65]{};
};
struct EP4CountBuckets {
    EP4CountBucketSet product[2];
    int32_t tokens=0,owned_rows=0,expert_counts[64]{};
};
static_assert(sizeof(EP4CountBuckets)==7600);
static_assert(sizeof(EP4CountSelector)<2048);
// Static graph bound: at most64 experts and8*T owned entries. The bound on
// columns/count is an exact integer fraction over all admitted live counts.
inline int ep4_count_grid_cap(const uint8_t* width,int bucket,int tokens){
    if(!width||bucket<0||bucket>=7||tokens<1||tokens>512)return 0;
    int maximum=0,numerator=0,denominator=1;
    for(int n=1;n<=tokens;++n)if(width[n]==bucket){
        const int columns=(n+kEP4CountWidths[bucket]-1)/kEP4CountWidths[bucket];
        maximum=std::max(maximum,columns);
        if(columns*denominator>numerator*n){numerator=columns;denominator=n;}
    }
    return std::min(64*maximum,8*tokens*numerator/denominator);
}
// Independent host addressing oracle, only after a complete GPU join.
// No host route readback participates in captured execution.
inline bool ep4_count_reference(const EP4CountSelector& selector,const int32_t* counts,int tokens,EP4CountBuckets& out){
    out={};if(!counts||tokens<1||tokens>512)return false;out.tokens=tokens;
    for(int e=0;e<64;++e){if(counts[e]<0||counts[e]>tokens)return false;out.expert_counts[e]=counts[e];out.owned_rows+=counts[e];}
    if(out.owned_rows>8*tokens)return false;
    for(int p=0;p<2;++p){
        for(int n=1;n<=tokens;++n)if(selector.width[p][n]!=ep4_count_width(n,selector.mask[p]))return false;
        for(int wi=0;wi<7;++wi){
            if(selector.grid_columns[p][wi]!=ep4_count_grid_cap(selector.width[p],wi,tokens))return false;
            auto& set=out.product[p];int at=0;
            for(int e=0;e<64;++e)if(counts[e]&&selector.width[p][counts[e]]==wi){
                set.expert[wi][at]=e;
                set.prefix[wi][at+1]=set.prefix[wi][at]+(counts[e]+kEP4CountWidths[wi]-1)/kEP4CountWidths[wi];++at;
            }
            set.size[wi]=at;set.columns[wi]=set.prefix[wi][at];
            if(set.columns[wi]>selector.grid_columns[p][wi])return false;
        }
    }
    return true;
}
struct EP4CountRequest {
    int tokens=0,gu_type=-1,down_type=-1;
    const uint8_t* bank=nullptr;size_t bank_bytes=0,blob_bytes=0,up_offset=0,down_offset=0;
    const int32_t *bounds=nullptr,*token=nullptr,*destination=nullptr;
    int32_t *route_counts=nullptr,*identity=nullptr;
    const float* input=nullptr;void *xq=nullptr,*hq=nullptr;
    float *gu=nullptr,*hidden=nullptr,*parts=nullptr;EP4CountBuckets* buckets=nullptr;
};
// Exact local64 whole-bank N2048/FF512 original formats, T9..512. Scratch
// views are disjoint caller-owned capacity T*8, ordered on the supplied stream.
// No allocation, host readback, host route grouping or dynamic launch occurs.
// Device route errors keep counts[2] nonzero and prohibit global commit.
bool ep4_count_selector(int gu_type,int down_type,int tokens,EP4CountSelector&,std::string&);
bool ep4_count_chain(const EP4CountRequest&,void* stream,std::string&);
}
