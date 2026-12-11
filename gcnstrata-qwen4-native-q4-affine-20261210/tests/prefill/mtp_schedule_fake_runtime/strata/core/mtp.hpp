#pragma once
#include <cuda_runtime.h>
#include "strata/core/mtp_prefill_group.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace strata::core {
class MtpDrafter {
public:
    int dev=3,maximum=4,group=8;
    int64_t first=0;
    bool reserved=false;
    int64_t last_rows=0,last_pos=0;
    std::vector<uint32_t> consumed;
    std::vector<int32_t> tokens;
    int device() const {return dev;}
    int max_t() const {return maximum;}
    int prefill_group() const {return group;}
    int64_t first_needed() const {return first;}
    cudaStream_t stream() const {return fake_cuda::stream;}
    bool reserve_prefill(int64_t rows,std::string& e,bool required) {
        assert(fake_cuda::device==3 && rows==4096 && required);
        if(fake_cuda::fail=="reserve") {e="pinned reservation refused";return false;}
        reserved=true;return true;
    }
    bool prefill(const float* R,const int32_t* tk,int64_t rows,int64_t pos,std::string& e,bool sync) {
        assert(fake_cuda::device==3 && reserved && !sync);
        last_rows=rows;last_pos=pos;
        std::vector<int32_t> staged(tk,tk+rows); // owned upload before caller may destroy tokens.
        int64_t first_row=rows;
        for(int64_t c=0;c<rows;) {
            const auto part=mtp_prefill_group(rows-c,pos+c,first,4,8);
            if(!part.skip) {first_row=c;break;}c+=part.rows;
        }
        fake_cuda::queue.push_back([=]{
            consumed.resize(size_t(rows-first_row)*8192);
            if(!consumed.empty()) std::memcpy(consumed.data(),R+first_row*8192,consumed.size()*4);
            tokens=staged;
        });
        if(fake_cuda::fail=="enqueue") {e="injected partial enqueue";return false;}
        if(fake_cuda::fail=="enqueue_throw") throw std::runtime_error("partial enqueue throw");
        return true;
    }
};
}
