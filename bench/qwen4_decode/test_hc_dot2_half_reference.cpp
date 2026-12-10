#include "hc_dot2_half_reference.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace R=hc_dot2_reference;
namespace K=strata::kernels;
int main(int argc,char** argv)try {
    size_t checks=0;
    auto check=[&](double value,uint16_t expected){
        if(R::half_from_double_rne(value)!=expected)throw std::runtime_error("independent half boundary");
        ++checks;
    };
    for(unsigned h=0;h<0x7bff;++h){
        const double a=K::f32_from_f16(uint16_t(h)),b=K::f32_from_f16(uint16_t(h+1));
        const double midpoint=(a+b)/2;
        for(unsigned sign:{0u,0x8000u}) {
            const double s=sign?-1.0:1.0;
            check(s*a,uint16_t(sign|h));
            check(s*std::nextafter(midpoint,a),uint16_t(sign|h));
            check(s*midpoint,uint16_t(sign|(h+(h&1))));
            check(s*std::nextafter(midpoint,b),uint16_t(sign|(h+1)));
        }
    }
    check(65520.0,0x7c00);check(std::nextafter(65520.0,0.0),0x7bff);
    check(-65520.0,0xfc00);check(-std::nextafter(65520.0,0.0),0xfbff);
    check(0.0,0);check(-0.0,0x8000);
    check(std::numeric_limits<double>::infinity(),0x7c00);
    check(-std::numeric_limits<double>::infinity(),0xfc00);
    if(R::normalized_half(-1.0f,0.0f,1.0f)!=0)throw std::runtime_error("fma positive zero");
    size_t actual=0,different=0;
    if(argc==2){
        FILE* file=std::fopen(argv[1],"rb");if(!file)throw std::runtime_error("actual operands file");
        for(;;){float input[3];uint16_t expected[2];
            const size_t n=std::fread(input,1,sizeof input,file);if(!n)break;
            if(n!=sizeof input||std::fread(expected,1,sizeof expected,file)!=sizeof expected)throw std::runtime_error("actual operand extent");
            if(R::normalized_half(input[0],input[1],input[2])!=expected[0])throw std::runtime_error("actual operand reference");
            ++actual;different+=expected[0]!=expected[1];
        }
        if(std::ferror(file)||std::fclose(file)||!actual||!different)throw std::runtime_error("actual operand closure");
    }else if(argc!=1)throw std::runtime_error("unexpected argument");
    std::printf("{\"status\":\"PASS\",\"boundary_checks\":%zu,\"actual_operands\":%zu,\"single_vs_double_round_differences\":%zu}\n",checks,actual,different);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
