// Includes and timing derived from tools/nemo_oracle/sparse.hip. Run with decode or batch.
#define main nemo_main
#include "main.hip"
#undef main
#include <cstring>

namespace {
using nemo::check;
using namespace nemo::dsa_detail;

struct Device {
    std::vector<void*> allocations;
    ~Device() { for (auto p : allocations) (void)hipFree(p); }
    template<class T> T* alloc(size_t n) {
        void* p;
        HIP_OK(hipMalloc(&p, n*sizeof(T)));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        HIP_OK(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
};

void benchmark(int last, int rows, bool tied) {
    const int first = last-rows+1, pitch = (last+31)/32*32;
    const int reps = rows == 1 ? 200 : 10;
    std::mt19937 rng(906);
    auto sample = [&] { return float(int(rng() >> 8)-8388608) / 8388608.f; };
    std::vector<Element> index(last*idim);
    std::vector<float> q(rows*ih*idim), weights(rows*ih);
    for (auto& x : index) x = sample();
    for (auto& x : q) x = sample();
    for (auto& x : weights) x = sample();
    // Mix signed scores with all-equal rows (maximal histogram collisions).
    if (tied) for (int r = 0; r < rows; ++r) std::fill_n(weights.data()+r*ih, ih, 0.f);
    Device dev;
    auto* idx = reinterpret_cast<float*>(dev.upload(index));
    auto* iq = dev.upload(q);
    auto* iw = dev.upload(weights);
    auto* keys = dev.alloc<unsigned>(rows*pitch);
    auto* hist = dev.alloc<unsigned>(rows*65536);
    auto* state = dev.alloc<unsigned>(rows*2);
    auto* ids = dev.alloc<int>(rows*top);
    std::vector<unsigned> got(rows*pitch);
    std::vector<int> actual(rows*top);
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    for (int mode = 0; mode < 3; ++mode) {
        constexpr bool tiled = true, striped = true;
        auto run = [&] {
            nemo::DSA::select_rows(idx, iq, iw, keys, hist, state, ids, first, rows, nullptr, tiled, striped);
        };
        // Distinct sentinels prevent missing stores from inheriting baseline data.
        HIP_OK(hipMemset(keys, mode, got.size()*sizeof(unsigned)));
        HIP_OK(hipMemset(ids, 0xff, actual.size()*sizeof(int)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), keys, got.size()*sizeof(unsigned), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(actual.data(), ids, actual.size()*sizeof(int), hipMemcpyDeviceToHost));
        struct FD { int fd; ~FD() { if (fd>=0) ::close(fd); } };
        sockaddr_alg addr{AF_ALG,"hash",0,0,"sha256"};
        FD alg{::socket(AF_ALG,SOCK_SEQPACKET|SOCK_CLOEXEC,0)};
        if (alg.fd<0 || ::bind(alg.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))
            throw std::runtime_error("state test requires AF_ALG sha256");
        FD op{::accept4(alg.fd,nullptr,nullptr,SOCK_CLOEXEC)};
        if (op.fd<0) throw std::runtime_error("state digest open failed");
        auto add=[&](const void* data,size_t bytes) {
            if (::send(op.fd,data,bytes,MSG_MORE)!=ssize_t(bytes))
                throw std::runtime_error("state digest update failed");
        };
        for (int r = 0; r < rows; ++r) {
            add(got.data()+pitch*r,(first+r)*sizeof(unsigned));
            add(actual.data()+top*r,top*sizeof(int));
            if (tied) for (int i=0; i<top; ++i)
                if (actual[top*r+i]!=i) throw std::runtime_error("tie mismatch");
        }
        unsigned char digest[32];
        if (::read(op.fd,digest,sizeof(digest))!=32) throw std::runtime_error("short read");
        run();
        HIP_OK(hipEventRecord(start, nullptr));
        for (int i = 0; i < reps; ++i) run();
        HIP_OK(hipEventRecord(stop, nullptr));
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventSynchronize(stop));
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, start, stop));
        std::printf("select %d %d %d %d ",last,rows,tied,mode);
        for (auto v:digest) std::printf("%02x",int(v));
        std::printf(" %.5f\n",ms/reps);
    }
    HIP_OK(hipEventDestroy(start)); HIP_OK(hipEventDestroy(stop));
}
}
int main(int argc, char **argv) {
    if (argc!=2) return 2;
    if (std::string(argv[1])=="decode") {
        for (int n : {24577,32768,65535,65536,131072,262144,349999,350000}) {
            benchmark(n,1,false);
            if (n==350000 || n==65535) benchmark(n,1,true);
        }
    } else {
        benchmark(8192,128,false);benchmark(65535,127,false);
        benchmark(131072,128,false);benchmark(262144,92,false);
        benchmark(350000,72,false);benchmark(350000,55,false);benchmark(349999,71,true);
    }
}
