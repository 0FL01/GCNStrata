// Standalone lab-only ABI smoke test. Run in an empty private directory.
#include "../src/nemo/d12.hpp"
#include <cassert>
#include <filesystem>
#include <sys/stat.h>
using namespace nemo::d12;

template<class F> void reject(F fn) {
    try { fn(); } catch (const std::exception&) { return; }
    assert(false);
}
int main() {
    assert(std::filesystem::is_empty("."));
    setenv("NEMO_D12_CAPTURE_DIR",std::filesystem::current_path().c_str(),1);
    setenv("NEMO_D12_LORA","f.bin",1);
    setenv("NEMO_D12_SCALE","-0.5",1);
    setenv("NEMO_D12_THINK","1",1);
    auto make=[](int block,int rank,float v) {
        std::ofstream f("f.bin",std::ios::binary);
        f.write("D12LORA1",8);
        int header[]={2,5,0,1};
        f.write(reinterpret_cast<char*>(header),sizeof header);
        std::vector<float> a(4096+3072,v);
        f.write(reinterpret_cast<char*>(a.data()),4*a.size());
        int h[]={block,1,rank};
        f.write(reinterpret_cast<char*>(h),sizeof h);
        a.assign(8*(768+3072),3.f);
        f.write(reinterpret_cast<char*>(a.data()),4*a.size());
    };
    make(0,8,1); reject([]{Recipe r;});
    make(39,9,1); reject([]{Recipe r;});
    make(39,8,NAN); reject([]{Recipe r;});
    make(39,8,1);
    auto& r=recipe();
    assert(r.think && r.scale==-0.5f && r.factors[5][0].ab.back()==1 && r.factors[39][1].ab.back()==3);
    std::ofstream("f.bin",std::ios::app).put('x'); reject([]{Recipe r;});
    std::filesystem::resize_file("f.bin",100); reject([]{Recipe r;});
    Phase phase{17};
    assert(!phase.prefix({1,1000}) && phase.prefix({1,17,1000}));
    assert(phase.after(false,17) && !phase.after(true,18) && phase.after(true,1000));
    assert(!phase.prefix({1,17,1000,18,1001}));
    reject([]{Capture c(0,"../1");});
    Capture c(15,"23");
    reject([&]{c.save();});
    float y[outputs];
    std::fill_n(y,outputs,-2.f);
    for (size_t i=0;i<blocks;++i) if (nemo::architecture::graph.blocks[i].moe) for (int b=0;b<2;++b) {
        auto& s=c.samples[i][b];
        s.x.assign(inputs[b],float(i+b));
        s.measure(y);
    }
    c.save(); reject([&]{c.save();});
    struct stat st{};
    assert(!stat(c.path.c_str(),&st) && !(st.st_mode&077) && st.st_size==546128);
    std::ifstream f(c.path,std::ios::binary);
    char magic[8]; int h[5]; float a[4];
    f.read(magic,8).read(reinterpret_cast<char*>(h),sizeof h).read(reinterpret_cast<char*>(a),sizeof a);
    assert(std::string_view(magic,8)=="D12ACT01" && h[0]==15 && h[1]==56 && h[2]==5 && h[3]==0 && h[4]==4096);
    assert(a[0]==-2 && a[1]==2 && a[2]==2 && a[3]==5);
}
