#pragma once
#include "architecture.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

// Lab-only, host-side wire formats. One immutable recipe per engine process.
namespace nemo::d12 {
static_assert(sizeof(float)==4 && sizeof(int)==4);
constexpr int inputs[]={4096,768}, outputs=3072;
constexpr size_t blocks=architecture::graph.blocks.size();
struct Factor {
    int rank=0;
    std::vector<float> ab;
};
struct Recipe {
    Factor factors[blocks][2];
    float scale=1;
    bool think=false, loaded=false;
    std::string dir;

    Recipe() {
        if (auto* p=std::getenv("NEMO_D12_CAPTURE_DIR")) {
            dir=p;
            if (dir.empty() || dir.front()!='/') throw std::runtime_error("expected absolute D12 capture directory");
        }
        auto* path=std::getenv("NEMO_D12_LORA");
        auto* gain=std::getenv("NEMO_D12_SCALE");
        auto* gate=std::getenv("NEMO_D12_THINK");
        if (!path) {
            if (gate || gain) throw std::runtime_error("missing NEMO_D12_LORA");
            return;
        }
        if (gate) {
            if (std::string_view(gate)!="1") throw std::runtime_error("expected NEMO_D12_THINK=1 or unset");
            think=true;
        }
        if (gain) {
            char* end=nullptr;
            errno=0;
            scale=std::strtof(gain,&end);
            if (errno || end==gain || *end || !std::isfinite(scale)) throw std::runtime_error("invalid D12 scale");
        }
        std::ifstream f(path,std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        char magic[8]; uint32_t count;
        f.read(magic,8).read(reinterpret_cast<char*>(&count),4);
        if (std::string_view(magic,8)!="D12LORA1" || !count || count>2*blocks) throw std::runtime_error("invalid D12 header");
        while (count--) {
            uint32_t h[3];
            f.read(reinterpret_cast<char*>(h),sizeof h);
            auto [i,b,r]=h;
            if (i>=blocks || !architecture::graph.blocks[i].moe || b>1 || !r || r>8 || factors[i][b].rank)
                throw std::runtime_error("invalid or duplicate D12 factor");
            auto& a=factors[i][b];
            a.rank=r;
            a.ab.resize(r*(inputs[b]+outputs));
            f.read(reinterpret_cast<char*>(a.ab.data()),a.ab.size()*4);
            for (float v:a.ab) if (!std::isfinite(v)) throw std::runtime_error("nonfinite D12 factor");
        }
        if (f.peek()!=EOF) throw std::runtime_error("trailing D12 bytes");
        loaded=true;
    }
};
inline const Recipe& recipe() { static const Recipe instance; return instance; }

// Tekken: the most recent control token determines whether this row predicts
// inside THINK. Reconstruct from the actual prefix, never from a proposal cursor.
struct Phase {
    int open=-1;
    bool after(bool prev,int id) const { return open<0 || (id<1000 ? id==open : prev); }
    bool prefix(const std::vector<int>& ids) const {
        if (open<0) return true;
        for (auto it=ids.rbegin();it!=ids.rend();++it) if (*it<1000) return *it==open;
        return false;
    }
};

struct Sample {
    std::vector<float> x;
    float stats[3]{};
    void measure(const float* y) {
        double sum=0,ss=0,peak=0;
        for (float v:x) if (!std::isfinite(v)) throw std::runtime_error("nonfinite D12 input");
        for (int i=0;i<outputs;++i) {
            double v=y[i];
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite D12 output");
            sum+=v; ss+=v*v; peak=std::max(peak,std::abs(v));
        }
        stats[0]=sum/outputs; stats[1]=std::sqrt(ss/outputs); stats[2]=peak;
    }
};
struct Capture {
    int pos;
    std::string path;
    Sample samples[blocks][2]; // one writer per entry; read only after worker join
    Capture(int p,const std::string& tag): pos(p), path(recipe().dir+"/"+tag+".bin") {
        if (recipe().dir.empty() || tag.empty() || tag.size()>64 || tag.find_first_not_of("0123456789")!=std::string::npos)
            throw std::runtime_error("invalid D12 capture tag or directory");
    }
    void save() const {
        uint32_t count=0;
        for (const auto& spec:architecture::graph.blocks) if (spec.moe) count+=2;
        std::vector<char> bytes;
        auto put=[&](const void* src,size_t n) {
            auto* p=static_cast<const char*>(src);
            bytes.insert(bytes.end(),p,p+n);
        };
        put("D12ACT01",8); put(&pos,4); put(&count,4);
        for (uint32_t i=0;i<blocks;++i) if (architecture::graph.blocks[i].moe) for (uint32_t b=0;b<2;++b) {
            const auto& s=samples[i][b];
            if (s.x.size()!=size_t(inputs[b])) throw std::runtime_error("incomplete D12 capture");
            put(&i,4); put(&b,4); put(&inputs[b],4); put(s.stats,sizeof s.stats); put(s.x.data(),s.x.size()*4);
        }
        int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        if (fd<0) throw std::runtime_error("cannot create D12 capture");
        auto n=::write(fd,bytes.data(),bytes.size());
        if (::close(fd) || n!=ssize_t(bytes.size())) throw std::runtime_error("short D12 capture write");
    }
};
struct Rows {
    bool active=true;
    const uint8_t* mask=nullptr;
    Capture* capture=nullptr;
    int offset=-1;
};
} // namespace nemo::d12
