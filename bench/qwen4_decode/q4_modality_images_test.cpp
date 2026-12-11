// CPU lifetime/admission tests; no GPU transport or performance claim.
#include "strata/program/qwen4_modality_images.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <vector>
#include <sys/resource.h>
#include <sys/wait.h>

namespace C=strata::program::qwen4_affine_cache;
namespace {
uint64_t checks=0;
void need(bool v,const char* why) {++checks;if(!v) throw std::runtime_error(why);}
uint64_t reference(uint64_t h,uint8_t b) {return (h^b)*1099511628211ull;}
uint64_t identity(uint64_t h,int64_t l,int64_t e,int64_t slot,uint64_t bytes) {
    for(uint64_t word:{uint64_t(l),uint64_t(e),uint64_t(slot),bytes})
        for(unsigned k=0;k<8;++k) h=reference(h,uint8_t(word>>(8*k)));
    return h;
}
std::vector<uint8_t> payload(size_t l,size_t e,size_t n,unsigned salt) {
    std::vector<uint8_t> v(n);
    for(size_t i=0;i<n;++i) v[i]=uint8_t(l*31+e*19+i*43+salt);
    return v;
}
void image_tests() {
    C::ModalityImages::Extents original{},phase{},original_hash{},phase_hash{};
    uint64_t expected_original=0,expected_extra=0;
    for(size_t l=0;l<40;++l) {
        original[l]=13+3*(l%5);phase[l]=original[l]+(l>=8&&l<32?11:0);
        expected_original+=256*original[l];if(phase[l]!=original[l]) expected_extra+=256*phase[l];
        original_hash[l]=phase_hash[l]=1469598103934665603ull;
    }
    std::string err;C::ModalityImages::Extents bad=original;
    {
        C::ModalityImages x;bad[0]=0;
        need(!x.open(bad,phase,1ull<<24,0,err),"zero original extent admitted");
    }
    {
        C::ModalityImages x;bad=phase;bad[0]=original[0]-1;
        need(!x.open(original,bad,1ull<<24,0,err),"smaller phase extent admitted");
    }
    {
        C::ModalityImages x;bad=original;bad[0]=UINT64_MAX;
        need(!x.open(bad,bad,UINT64_MAX,0,err),"overflow extent admitted");
    }
    {
        C::ModalityImages x;
        need(!x.open(original,phase,expected_original+expected_extra-1,0,err),"short RAM budget admitted");
        need(!x.open(original,phase,1024,2048,err),"RAM floor underflow admitted");
    }
    C::ModalityImages images;
    need(images.open(original,phase,1ull<<24,4096,err),"bounded image mapping refused");
    need(images.bytes()==expected_original+expected_extra&&images.original_bytes()==expected_original&&
         images.extra_phase_bytes()==expected_extra&&images.mapped_bytes()>=images.bytes(),"host byte accounting differs");
    need(!images.open(original,phase,1ull<<24,0,err),"second image mapping admitted");
    uint64_t n=99;need(!images.image(true,0,0,0,n)&&n==0,"unsealed image exposed");
    need(!images.seal(phase_hash,err),"partial image inventory sealed");
    for(size_t l=0;l<40;++l) for(size_t e=0;e<256;++e) {
        const int slot=int(((l%10)*256+e)*17%2560);
        auto a=payload(l,e,original[l],7);
        auto b=phase[l]==original[l]?a:payload(l,e,phase[l],111);
        if(e) need(!images.capture(l,e,int(((l%10)*256+e-1)*17%2560),a.data(),a.size(),b.data(),b.size(),err),
                   "duplicate owner slot admitted for a fresh expert");
        if(!e) {
            need(!images.capture(l,1,slot,a.data(),a.size(),b.data(),b.size(),err),"unordered expert capture admitted");
            need(!images.capture(l,e,-1,a.data(),a.size(),b.data(),b.size(),err),"negative slot admitted");
            need(!images.capture(l,e,slot,a.data(),a.size()-1,b.data(),b.size(),err),"short source image admitted");
        }
        need(images.capture(l,e,slot,a.data(),a.size(),b.data(),b.size(),err),"complete mini image capture failed");
        original_hash[l]=identity(original_hash[l],l,e,slot,a.size());
        phase_hash[l]=identity(phase_hash[l],l,e,slot,b.size());
        for(uint8_t byte:a) original_hash[l]=reference(original_hash[l],byte);
        for(uint8_t byte:b) phase_hash[l]=reference(phase_hash[l],byte);
        need(images.captured_phase_digest(l)==phase_hash[l],"captured digest differs from chronological oracle");
        need(!images.capture(l,e,slot,a.data(),a.size(),b.data(),b.size(),err),"duplicate expert capture admitted");
        std::fill(a.begin(),a.end(),0);std::fill(b.begin(),b.end(),0); // source lifetime ends here
    }
    auto wrong_hash=phase_hash;wrong_hash[39]^=1;
    need(!images.seal(wrong_hash,err)&&!images.sealed(),"bad final layer digest sealed");
    need(images.seal(phase_hash,err)&&images.sealed(),"complete image inventory refused");
    need(!images.seal(phase_hash,err),"second seal admitted");
    for(size_t l=0;l<40;++l) {
        need(images.sealed_digest(true,l)==original_hash[l]&&images.sealed_digest(false,l)==phase_hash[l],
             "sealed full identity/payload digest differs");
        for(size_t e=0;e<256;++e) {
            const int slot=int(((l%10)*256+e)*17%2560);
            const auto a=payload(l,e,original[l],7);
            const auto b=phase[l]==original[l]?a:payload(l,e,phase[l],111);
            uint64_t an=0,bn=0;const uint8_t* ap=images.image(true,l,e,slot,an);
            const uint8_t* bp=images.image(false,l,e,slot,bn);
            need(ap&&bp&&an==a.size()&&bn==b.size()&&!std::memcmp(ap,a.data(),a.size())&&
                 !std::memcmp(bp,b.data(),b.size()),"source reuse corrupted immutable image");
            need((ap==bp)==(original[l]==phase[l]),"unchanged image alias or changed image ownership differs");
            need(!images.image(true,l,e,(slot+1)%2560,n)&&n==0,"foreign fixed slot image admitted");
        }
    }
    need(!images.image(true,40,0,0,n)&&!images.image(true,-1,0,0,n)&&
         !images.image(true,0,256,0,n),"out-of-range image access admitted");
    const auto a=payload(0,0,original[0],7);
    need(!images.capture(0,0,0,a.data(),a.size(),a.data(),a.size(),err),"sealed image modified");
    const pid_t child=fork();need(child>=0,"read-only proof fork failed");
    if(child==0) {
        rlimit limit{0,0};setrlimit(RLIMIT_CORE,&limit);
        uint64_t bytes=0;
        volatile uint8_t* p=const_cast<uint8_t*>(images.image(true,0,0,0,bytes));
        *p=uint8_t(*p^1);_exit(91);
    }
    int status=0;need(waitpid(child,&status,0)==child,"read-only proof wait failed");
    need(WIFSIGNALED(status)&&(WTERMSIG(status)==SIGSEGV||WTERMSIG(status)==SIGBUS),"sealed mapping accepted a write");
}
void owner_tests() {
    std::mutex mu;std::condition_variable cv;int entered=0;bool release=false;
    std::array<std::atomic<int>,4> done{};std::vector<size_t> order;std::string err;
    const bool ok=C::parallel_modality_owners([&](size_t st,std::string& why) {
        std::unique_lock<std::mutex> lock(mu);++entered;cv.notify_all();
        if(!cv.wait_for(lock,std::chrono::seconds(3),[&]{return entered==4;})) {why="all four owners did not start";return false;}
        if(st&&!cv.wait_for(lock,std::chrono::seconds(3),[&]{return release;})) {why="ordered owner proof missing";return false;}
        ++done[st];return true;
    },[&](size_t st,double ms,std::string&) {
        need(ms>=0&&done[st]==1,"owner consumed before completion");
        order.push_back(st);
        if(st==0) {
            need(done[1]==0&&done[2]==0&&done[3]==0,"first owner marker waited for all owners");
            {std::lock_guard<std::mutex> lock(mu);release=true;}cv.notify_all();
        }
        return true;
    },err);
    need(ok&&order==std::vector<size_t>({0,1,2,3}),"parallel owner order or join failed");
    for(auto& v:done) need(v==1,"successful return preceded a worker completion");
    for(int mode=0;mode<3;++mode) {
        std::atomic<int> completed{0};int consumed=0;err.clear();
        const bool pass=C::parallel_modality_owners([&](size_t st,std::string& why) {
            ++completed;
            if(mode==0&&st==0) throw std::runtime_error("injected worker exception");
            if(mode==1&&st==1) {why="injected worker refusal";return false;}
            return true;
        },[&](size_t st,double,std::string&) {
            ++consumed;if(mode==2&&st==0) throw std::runtime_error("injected owner validation exception");
            return true;
        },err);
        need(!pass&&completed==4&&!err.empty(),"failed operation returned before every worker joined");
        need(consumed==(mode==0?0:1),"proof consumption continued after failure");
    }
}
}
namespace strata::core {
uint64_t fnv1a64(const uint8_t* p,uint64_t n,uint64_t h) {
    for(uint64_t i=0;i<n;++i) {h^=p[i];h*=1099511628211ull;}return h;
}
}
int main() {
    try {image_tests();owner_tests();
        std::printf("CPU_MODALITY_IMAGES_PASS checks=%llu identities=10240 owners=4 readonly_write_refused=1 "
                    "full_digest_oracle=1 source_lifetime=owned failure_joins=1 gpu_execution=0\n",
                    (unsigned long long)checks);return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
