#pragma once
// Existing Q4HCCAP1 files: half-zero MIXED is the actual GDN front input.
// This CPU reader never manufactures narrower rows from a wider trajectory.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::bench::gdn_qkv {
inline void require(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
struct Frame {
    std::array<int64_t,18> h{};
    std::vector<float> mixed;
    std::vector<int32_t> tokens;
    uint64_t file_fnv=1469598103934665603ull;
    int width()const{return int(h[6]);}
    int layer()const{return int(h[4]);}
    explicit Frame(const std::string& path) {
        std::ifstream input(path,std::ios::binary|std::ios::ate);
        require(bool(input),"GDN actual HC frame missing");
        const auto size=input.tellg();
        require(size>=152 && size<=1048576,"GDN actual HC frame bounded extent");
        std::vector<uint8_t> raw(static_cast<size_t>(size));input.seekg(0);
        require(bool(input.read(reinterpret_cast<char*>(raw.data()),raw.size())),"GDN actual HC frame read");
        for(uint8_t byte:raw){file_fnv^=byte;file_fnv*=1099511628211ull;}
        std::memcpy(h.data(),raw.data()+8,sizeof h);
        require(!std::memcmp(raw.data(),"Q4HCCAP1",8) && h[0]==1 && h[6]>=1 && h[6]<=3 &&
                h[7]==2048 && h[8]==4 && h[9]==256 && h[17]>=h[6] && h[17]<=8,
                "GDN actual HC width/geometry; actual T1/T2/T3 required");
        require(h[1]>=0 && h[1]<4 && h[2]>=0 && h[2]<=h[4] && h[4]<h[3] && h[3]<=40 &&
                h[4]%4!=3 && h[5]==0 && h[10]>0 && h[11]>=0 && h[12]>0 && h[13]>0 &&
                h[14]>=0 && h[14]<(1ll<<h[6]) && h[15]>=0 && h[15]<=1 && h[16]>=0 && uint64_t(h[16])<=UINT32_MAX,
                "GDN actual HC metadata/half");
        const uint32_t epsilon=uint32_t(h[16]);float eps;std::memcpy(&eps,&epsilon,4);
        require(std::isfinite(eps) && eps>0,"GDN actual HC epsilon");
        constexpr int widths[]={8192,2048,4,8192,256,4,4,2048,8192};
        size_t expected=152+size_t(width())*4;
        for(int p=0;p<9;++p)expected+=size_t(widths[p])*(p==8?1:width())*4;
        require(raw.size()==expected,"GDN actual HC exact extent");
        size_t at=152;
        for(int p=0;p<9;++p){
            const size_t count=size_t(widths[p])*(p==8?1:width());
            for(size_t i=0;i<count;++i){float x;std::memcpy(&x,raw.data()+at+i*4,4);
                require(std::isfinite(x),"GDN actual HC nonfinite array");
                if(p==7)mixed.push_back(x);
            }
            at+=count*4;
        }
        tokens.resize(width());std::memcpy(tokens.data(),raw.data()+at,tokens.size()*4);
    }
};
using Frames=std::array<std::vector<Frame>,3>;
inline Frames read(const std::string& list) {
    std::ifstream input(list);require(bool(input),"GDN actual frame list missing");
    Frames frames;std::string path;size_t count=0;int layer=-1;
    while(std::getline(input,path)){
        require(++count<=6 && !path.empty() && path.size()<=4096 && path.find('\r')==std::string::npos &&
                std::filesystem::path(path).is_absolute(),"GDN actual frame list requires six absolute paths");
        Frame f(path);if(layer<0)layer=f.layer();
        require(f.layer()==layer,"GDN actual frame list must use one explicit GDN layer");
        frames[f.width()-1].push_back(std::move(f));
    }
    for(const auto& pair:frames){
        require(pair.size()==2,"Two actual frames of each T1/T2/T3 required; prefixes are refused");
        const auto& a=pair[0];const auto& b=pair[1];
        for(int field:{1,2,3,4,5,6,7,8,9,12,13,14,15,16,17})
            require(a.h[field]==b.h[field],"GDN actual A/B frame provenance differs");
        require(a.h[10]!=b.h[10] && a.h[11]!=b.h[11] && a.file_fnv!=b.file_fnv && a.mixed!=b.mixed,
                "GDN actual A/B windows and complete mixed inputs must differ");
    }
    return frames;
}
} // namespace strata::bench::gdn_qkv
