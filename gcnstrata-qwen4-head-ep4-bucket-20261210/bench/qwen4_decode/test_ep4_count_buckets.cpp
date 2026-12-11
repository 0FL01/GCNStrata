#include "strata/prefill/moe_mmq_ep4.hpp"
#include <array>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace strata::prefill::mmq;
static size_t checks=0,plans=0,widths=0;
static void require(bool x){++checks;if(!x)throw std::runtime_error("count-bucket CPU contract");}
static EP4CountSelector selector(unsigned mask,int t){
    EP4CountSelector s{};for(int p=0;p<2;++p){s.mask[p]=mask;s.width[p][0]=255;
        for(int n=1;n<=512;++n)s.width[p][n]=ep4_count_width(n,mask);
        for(int j=0;j<7;++j)s.grid_columns[p][j]=ep4_count_grid_cap(s.width[p],j,t);
    }return s;
}
static void coverage(const EP4CountSelector& s,const std::array<int32_t,64>& counts,int t){
    EP4CountBuckets out;require(ep4_count_reference(s,counts.data(),t,out));++plans;
    int start[65]={};for(int e=0;e<64;++e)start[e+1]=start[e]+counts[e];
    require(out.owned_rows==start[64]);
    for(int p=0;p<2;++p){std::vector<int> hit(start[64]);std::array<int,64> experts{};
        for(int j=0;j<7;++j){const auto& b=out.product[p];require(b.columns[j]<=s.grid_columns[p][j]);
            for(int col=0;col<b.columns[j];++col){int found=-1;
                for(int z=0;z<b.size[j];++z)if(b.prefix[j][z]<=col&&col<b.prefix[j][z+1]){require(found<0);found=z;}
                require(found>=0);const int e=b.expert[j][found],offset=(col-b.prefix[j][found])*kEP4CountWidths[j];
                require(e>=0&&e<64&&offset>=0&&offset<counts[e]);
                for(int i=0;i<kEP4CountWidths[j]&&offset+i<counts[e];++i)++hit[start[e]+offset+i];
            }
            for(int z=0;z<b.size[j];++z){const int e=b.expert[j][z];require(counts[e]>0);require(!experts[e]++);if(z)require(b.expert[j][z-1]<e);}
        }
        for(int x:hit)require(x==1);for(int e=0;e<64;++e)require(experts[e]==int(counts[e]>0));
    }
}
int main(int argc,char** argv){try{
    for(unsigned mask=1;mask<128;++mask)for(int n=1;n<=512;++n){
        int best=-1,minimum=10000;for(int j=0;j<7;++j)if(mask&(1u<<j)){
            int tiles=0;for(int left=n;left>0;left-=kEP4CountWidths[j])++tiles;
            if(tiles<minimum){minimum=tiles;best=j;}
        }require(ep4_count_width(n,mask)==best);++widths;
    }
    require(ep4_count_width(0,127)<0);require(ep4_count_width(513,127)<0);require(ep4_count_width(1,0)<0);require(ep4_count_width(1,128)<0);
    std::mt19937 random(0x906b4);
    for(unsigned mask=1;mask<128;++mask)for(int t:{9,31,63,127,256,512}){
        const auto s=selector(mask,t);std::array<int32_t,64> counts{};coverage(s,counts,t);
        for(int i=0;i<8;++i)counts[(i*7)%64]=t;coverage(s,counts,t);
        for(int sample=0;sample<8;++sample){counts={};int budget=8*t;
            for(int i=0;i<64;++i){const int e=(i*13+sample)%64;const int n=std::min(budget,int(random()%(t+1)));counts[e]=n;budget-=n;}
            coverage(s,counts,t);
        }
    }
    // Exact bounded knapsack maxima independently exhaust all populations of
    // up to64 experts for the small-width cases, including mixed counts.
    for(unsigned mask:{1u,2u,4u,8u,16u,32u,64u,127u})for(int t:{9,16,32}){
        auto s=selector(mask,t);for(int bucket=0;bucket<7;++bucket){
            const int budget=8*t;std::vector<int> best(budget+1,-1);best[0]=0;
            for(int expert=0;expert<64;++expert){auto next=best;
                for(int used=0;used<=budget;++used)if(best[used]>=0)
                    for(int n=1;n<=t&&used+n<=budget;++n)if(s.width[0][n]==bucket)
                        next[used+n]=std::max(next[used+n],best[used]+(n+kEP4CountWidths[bucket]-1)/kEP4CountWidths[bucket]);
                best.swap(next);
            }require(*std::max_element(best.begin(),best.end())<=s.grid_columns[0][bucket]);
        }
    }
    auto s=selector(127,512);std::array<int32_t,64> counts{};EP4CountBuckets out;
    counts[0]=-1;require(!ep4_count_reference(s,counts.data(),512,out));counts[0]=513;require(!ep4_count_reference(s,counts.data(),512,out));
    counts.fill(512);require(!ep4_count_reference(s,counts.data(),512,out));counts.fill(1);
    auto bad=s;--bad.grid_columns[0][0];require(!ep4_count_reference(bad,counts.data(),512,out));bad=s;bad.width[0][1]=1;require(!ep4_count_reference(bad,counts.data(),512,out));
    size_t actual=0;if(argc==2){std::ifstream in(argv[1]);require(bool(in));std::string line;
        while(std::getline(in,line)){if(line.empty()||line[0]=='#')continue;std::istringstream row(line);std::string label;int t;require(bool(row>>label>>t));
            std::array<int32_t,256> all{};for(auto& n:all)require(bool(row>>n));std::string extra;require(!(row>>extra));
            for(int rank=0;rank<4;++rank){for(int e=0;e<64;++e)counts[e]=all[e*4+rank];coverage(selector(127,t),counts,t);++actual;}
        }require(actual==8);
    }else require(argc==1);
    std::printf("{\"status\":\"PASS_EP4_COUNT_BUCKET_CPU\",\"checks\":%zu,\"width_cases\":%zu,\"plan_cases\":%zu,\"actual_rank_plans\":%zu,\"bounded_knapsack_cases\":168,\"gpu_execution\":false}\n",checks,widths,plans,actual);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
