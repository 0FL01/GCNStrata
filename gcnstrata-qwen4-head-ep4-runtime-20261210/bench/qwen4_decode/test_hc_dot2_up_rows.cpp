#include <array>
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float add(float a,float b){volatile float c=a+b;return c;}
static uint32_t bits(float x){return std::bit_cast<uint32_t>(x);}
int main(){
    uint32_t random=0x9b514;size_t reductions=0,mapping=0,images=0;
    for(int trial=0;trial<65536;++trial){
        std::array<float,32> old;
        for(auto& x:old){random^=random<<13;random^=random>>17;random^=random<<5;
            // Finite signed values, zeros and cancellation; no undefined NaN order.
            uint32_t u=(random&0x807fffff)|((90+(random>>24)%70)<<23);
            if((random&255)==0)u=random&0x80000000;
            x=std::bit_cast<float>(u);}
        std::array<float,8> folded;
        for(int j=0;j<8;++j)folded[j]=add(add(old[j],old[j+16]),add(old[j+8],old[j+24]));
        for(int d=16;d;d>>=1){auto prev=old;for(int j=0;j<32;++j)old[j]=add(prev[j],prev[j^d]);}
        for(int d=4;d;d>>=1){auto prev=folded;for(int j=0;j<8;++j)folded[j]=add(prev[j],prev[j^d]);}
        for(int j=0;j<8;++j){assert(bits(folded[j])==bits(old[0]));++reductions;}
    }
    for(int T=1;T<=8;++T){
        std::vector<int> outputs(size_t(T)*8192),mixed(size_t(T)*2048),qimage(size_t(T)*2048);
        for(int by=0;by<(T+1)/2;++by)for(int bx=0;bx<256;++bx){
            const int count=std::min(2,T-2*by);
            for(int tid=0;tid<256;++tid){const int lane=tid&7,group=tid>>3,c=group/8,col=group%8;
                if(lane<count){const int k=2*by+lane,i=c*2048+bx*8+col;++outputs[size_t(k)*8192+i];++mapping;}
                if(tid<count*8){const int k=2*by+tid/8,d=bx*8+tid%8;++mixed[size_t(k)*2048+d];++mapping;}
                for(int q=0;q<4;++q){const int chunk=lane+8*q;assert(chunk>=0&&chunk<32);}
            }
        }
        for(int bx=0;bx<(T*64+7)/8;++bx)for(int tid=0;tid<256;++tid){
            const int logical=bx*8+(tid>>5),lane=tid&31;if(logical>=T*64)continue;
            const int k=logical/64,block=logical%64;++qimage[size_t(k)*2048+block*32+lane];++images;
        }
        for(int n:outputs)assert(n==1);
        for(int n:mixed)assert(n==1);
        for(int n:qimage)assert(n==1);
    }
    std::printf("PASS reductions=%zu output_mappings=%zu q81_words=%zu\n",reductions,mapping,images);
}
