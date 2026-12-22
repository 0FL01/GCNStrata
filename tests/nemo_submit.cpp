#include <array>
#include <atomic>
#include <condition_variable>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <exception>
#define HIP_OK(x) do { if ((x)!=0) throw std::runtime_error("init"); } while (false)
thread_local int mydev=-1;
int baddev=-1;
int hipSetDevice(int d) { mydev=d;return d==baddev; }
#include "../src/nemo/head_submit.hpp"

struct Input { int call,v[4]; };
void post(void* ctx,int dev) {
    auto& x=*static_cast<Input*>(ctx);
    assert(mydev==dev);
    x.v[dev]=x.call+dev;
    if (x.call%53==dev) throw std::runtime_error("injected");
}
int main(){
    uint32_t f[4]={1,2,3,4}, *flags[4]={f,f+1,f+2,f+3};
    uint32_t epoch=0xffffffffu;
    assert(advance(epoch,flags)==1);
    for (auto v:f) assert(v==0);
    for(baddev=0;baddev<3;++baddev) {
        try { ParallelSubmit q(0,1,2); assert(false); } catch(const std::runtime_error&) {}
    }
    baddev=-1;
    for(int home:{0,3}){
        ParallelSubmit q(1,2,3-home);
        for (int i=0;i<8000;++i) {
            Input x{i,{}};
            try {
                q.run(post,&x,[&]{x.v[home]=i+home; if(i%53==home) throw std::runtime_error("local");});
                assert(i%53>=4);
            } catch(const std::runtime_error&) {assert(i%53<4);}
            for(int j=0;j<4;++j) assert(x.v[j]==i+j);
        }
    }
}
