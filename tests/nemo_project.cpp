#include "../src/nemo/project.hpp"
#include <cassert>
#include <fstream>
#include <limits>

using namespace nemo::project;
template<class F> void rejects(F run) {
    try { run(); } catch (const std::exception&) { return; }
    assert(false);
}
int main() {
    assert(Config(nullptr,nullptr,false).mode==Mode::Off);
    assert(Config("null",nullptr,true).mode==Mode::Null);
    rejects([]{Config("collect","local",true);});
    rejects([]{Config("t1",nullptr,true);});
    rejects([]{Config("null",nullptr,false);});
    rejects([]{Config("typo","/bad",true);});
    rejects([]{Config(nullptr,"/bad",true);});
    Collector c;
    std::array<float,channels> previous{};
    c.rows[0]=2; c.rows[channels]=3; c.rows[2*channels]=4;
    previous[0]=-3; // residual teacher = -3 - 2 = -5
    previous[1]=100; // hidden A, never the label for A's issue
    // B hit, C miss: restart sample included; descendant of C excluded.
    c.issued={10,21,22,true};
    assert(c.verify(11,21,22,true,true,previous.data()));
    c.rows[1]=2; // retained A
    previous[1]=5; // hidden B
    c.issued={11,22,23,false};
    assert(!c.verify(12,22,23,false,true,previous.data()));
    assert(!c.verify(13,25,-1,true,false,previous.data()));
    assert(c.stats.header.restart==1 && !c.stats.header.restart_hits);
    // Consecutive hits with overlapping observations, then a context-tail drop.
    c.issued={14,31,32,false};
    assert(c.verify(15,31,32,true,true,previous.data()));
    c.rows[1]=3;
    previous[1]=10;
    c.issued={15,32,33,false};
    assert(c.verify(16,32,33,true,true,previous.data()));
    c.rows[1]=4; // only now can the incoming row replace the earlier one
    previous[1]=-1;
    c.issued={16,33,34,false};
    assert(!c.verify(17,33,34,true,false,previous.data()));
    assert(c.stats.header.steady==2 && c.stats.header.steady_hits==2);
    for (auto& arm:c.stats.sums) {
        assert(arm[1][6]==2*3+3*7-4*5); // xz
        assert(arm[1][8]==3+7-5 && arm[1][9]==9+49+25);
    }
    c.issued={18,40,41,false};
    assert(c.verify(19,40,41,true,true,previous.data()));
    c.issued={19,41,42,false};
    c.discard();
    assert(!c.verify(20,41,42,true,true,previous.data()));
    c.issued={20,42,43,true};
    rejects([&]{c.verify(21,42,44,true,true,previous.data());});
    c.discard();
    char root[]="./nemo-project-test-XXXXXX";
    assert(::mkdtemp(root));
    char absolute[4096]; assert(::realpath(root,absolute));
    const std::string path=std::string(absolute)+"/data";
    Config output("collect",path.c_str(),true), model("t2",path.c_str(),true);
    rejects([&]{c.stats.save(model);});
    assert(!::chmod(root,0755));
    rejects([&]{c.stats.save(output);});
    assert(!::chmod(root,0700));
    c.stats.save(output);
    rejects([&]{c.stats.save(output);});
    struct stat st{};
    assert(!::stat(path.c_str(),&st) && !(st.st_mode&077) && st.st_size==491584);
    std::ifstream in(path,std::ios::binary);
    char magic[8]; uint64_t header[7];
    assert(in.read(magic,8) && !std::memcmp(magic,"NEMOPR01",8));
    assert(in.read(reinterpret_cast<char*>(header),56));
    uint64_t expected[]={3072,2,2,1,0,0,0};
    assert(!std::memcmp(header,expected,sizeof(header)));
    for (int j=0;j<2;++j) {
        double v[10], y=3+j;
        in.seekg(64+j*3072*80);
        assert(in.read(reinterpret_cast<char*>(v),sizeof(v)));
        double row[]={4,2*y,2,y*y,y,1,-10,-5*y,-5,25};
        for (int k=0;k<10;++k) assert(v[k]==3*row[k]);
    }
    Weights w{},loaded{};
    rejects([&]{model.load(loaded);});
    w[2*channels+42]=0.5f;
    auto store=[&](size_t n){std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(w.data()),n);};
    store(sizeof(w)-1); rejects([&]{model.load(loaded);});
    store(sizeof(w)); model.load(loaded); assert(w==loaded);
    w[0]=std::numeric_limits<float>::infinity();
    store(sizeof(w)); rejects([&]{model.load(loaded);});
    assert(!::unlink(path.c_str())); assert(!::rmdir(root));
}
