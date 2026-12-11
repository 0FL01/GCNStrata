#include "strata/core/qwen4_tree_fixture.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <unistd.h>

using namespace strata::core;
static void need(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
template<class F>static void reject(F f,const char* why) {bool no=false;try{f();}catch(const std::exception&){no=true;}need(no,why);}
struct Temporary {
    char name[64]="/tmp/strata-tree-fixture-XXXXXX";
    Temporary(){const int fd=mkstemp(name);need(fd>=0,"temporary");close(fd);unlink(name);}
    ~Temporary(){unlink(name);}
};
int main() try {
    Temporary f;
    const int32_t parents[8]={-1,0,0,2,2,3,1,6},tokens[8]={100,101,102,103,104,105,106,107};
    const auto tree=qwen4_token_tree(parents,tokens,8);
    {Qwen4TreeFixture record(f.name,nullptr);record.proposal(7,100,8,&tree);record.proposal(11,100,8,&tree);}
    {Qwen4TreeFixture replay(nullptr,f.name);const auto a=replay.proposal(7,100,8);const auto b=replay.proposal(11,100,8);
     for(int i=0;i<8;++i)need(a.parent[i]==tree.parent[i]&&b.token[i]==tree.token[i],"branch fixture roundtrip");
     reject([&]{(void)replay.proposal(12,100,8);},"truncated record accepted");}
    reject([&]{Qwen4TreeFixture existing(f.name,nullptr);},"existing record overwritten");
    {Qwen4TreeFixture replay(nullptr,f.name);reject([&]{(void)replay.proposal(8,100,8);},"wrong position accepted");}
    // Corrupt parent of node 2 to itself; admission must fail before target use.
    {auto* out=std::fopen(f.name,"r+b");need(out!=nullptr,"mutate fixture");need(std::fseek(out,8+24+2*4,SEEK_SET)==0,"seek");
     const int32_t self=2;need(std::fwrite(&self,4,1,out)==1,"write");std::fclose(out);}
    {Qwen4TreeFixture replay(nullptr,f.name);reject([&]{(void)replay.proposal(7,100,8);},"invalid topology accepted");}
    std::puts("PASS tree proposal fixture: branch roundtrip, trajectory binding, truncation, invalid parent, exclusive recording");
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
