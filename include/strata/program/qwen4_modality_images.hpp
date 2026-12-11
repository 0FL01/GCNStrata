#pragma once

#include "strata/core/pinned.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::program::qwen4_affine_cache {

// work touches one disjoint owner. consume runs on the caller, in owner order,
// only after that worker has joined. A successful early owner can emit its real
// BANK marker while later workers finish, but this function returns only after
// all four joins. Failure never skips a join or consumes a later owner proof.
// Neither callback may publish the active mathematical leaf.
template<class Work,class Consume>
bool parallel_modality_owners(Work&& work,Consume&& consume,std::string& err) {
    struct Result {bool ok=false;double ms=0;std::string error;std::exception_ptr failure;};
    std::array<Result,4> results;
    struct Joined {
        std::array<std::thread,4> threads;
        ~Joined() {for(auto& thread:threads) if(thread.joinable()) thread.join();}
        void join(size_t i) {if(threads[i].joinable()) threads[i].join();}
    } joined;
    bool complete=true;
    try {
        for(size_t st=0;st<4;++st) joined.threads[st]=std::thread([&,st] {
            const auto t0=std::chrono::steady_clock::now();
            try {results[st].ok=work(st,results[st].error);}
            catch(...) {results[st].failure=std::current_exception();}
            results[st].ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        });
    } catch(const std::exception& e) {complete=false;err=e.what();}
      catch(...) {complete=false;err="modality owner thread creation failed";}
    for(size_t st=0;st<4;++st) {
        joined.join(st);
        if(!complete) continue;
        try {
            if(results[st].failure) std::rethrow_exception(results[st].failure);
            if(!results[st].ok) {complete=false;err=results[st].error.empty()?"modality owner failed":results[st].error;}
            else if(!consume(st,results[st].ms,err)) complete=false;
        } catch(const std::exception& e) {complete=false;err=e.what();}
          catch(...) {complete=false;err="modality joined owner validation failed";}
    }
    return complete;
}

// Own both CPU representations. A GGUF ExpertSource may assemble an expert in
// reusable storage; no pointer obtained from it is retained here. Only changed
// phase layers have a second copy. A scoped arena retains exactly one layer.
// All bytes become OS read-only before READY.
// No CUDA allocation or stream operation is performed by this class.
class ModalityImages {
public:
    static constexpr size_t layers = 40, experts = 256, owners = 4;
    using Extents = std::array<uint64_t,layers>;
    ModalityImages() { slots_.fill(-1); }
    ModalityImages(const ModalityImages&) = delete;
    ModalityImages& operator=(const ModalityImages&) = delete;
    ~ModalityImages() {
#if defined(__linux__)
        if (data_) ::munmap(data_,mapped_bytes_);
#endif
    }

    bool open(const Extents& original,const Extents& phase,uint64_t available,
              uint64_t floor,std::string& err,int64_t only_layer=-1) {
        if (data_ || sealed_) {err="modality CPU images already opened";return false;}
        if (only_layer < -1 || only_layer >= int64_t(layers)) {err="invalid modality CPU image scope";return false;}
        only_layer_=only_layer;
        uint64_t total=0;
        auto append=[&](uint64_t bytes,uint64_t& offset) {
            if (!bytes || bytes>uint64_t(INT64_MAX) || bytes>UINT64_MAX/experts ||
                total>UINT64_MAX-bytes*experts) return false;
            offset=total;total+=bytes*experts;return true;
        };
        for (size_t l=0;l<layers;++l) {
            if (only_layer_>=0 && int64_t(l)!=only_layer_) continue;
            if (phase[l]<original[l] || !append(original[l],original_offset_[l])) {
                err="modality original CPU extent overflow";return false;
            }
        }
        original_total_=total;
        for (size_t l=0;l<layers;++l) {
            if (only_layer_>=0 && int64_t(l)!=only_layer_) continue;
            if (phase[l]==original[l]) phase_offset_[l]=original_offset_[l];
            else if (!append(phase[l],phase_offset_[l])) {
                err="modality phase CPU extent overflow";return false;
            }
        }
        if (available<floor || total>available-floor || total>SIZE_MAX) {
            err="insufficient effective host RAM for immutable modality images";return false;
        }
#if defined(__linux__)
        const long page=::sysconf(_SC_PAGESIZE);
        if (page<=0 || (uint64_t(page)&(uint64_t(page)-1)) ||
            total>SIZE_MAX-(uint64_t(page)-1)) {
            err="modality CPU image page extent invalid";return false;
        }
        mapped_bytes_=size_t((total+uint64_t(page)-1)&~(uint64_t(page)-1));
        if (mapped_bytes_>available-floor) {
            err="insufficient effective host RAM for aligned modality images";return false;
        }
        void* p=::mmap(nullptr,mapped_bytes_,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (p==MAP_FAILED) {mapped_bytes_=0;err="modality immutable CPU image allocation failed";return false;}
        data_=static_cast<uint8_t*>(p);
        original_bytes_=original;phase_bytes_=phase;payload_bytes_=total;
        return true;
#else
        (void)original;(void)phase;
        err="immutable modality CPU images require Linux read-only mappings";return false;
#endif
    }

    // Startup only, after the phase image passed its full GPU readback. Each
    // layer is captured in original expert order, binding both digests to the
    // actual fixed owner-local slot identity as well as every payload byte.
    bool capture(int64_t layer,int64_t expert,int32_t slot,const uint8_t* original,
                 uint64_t original_bytes,const uint8_t* phase,uint64_t phase_bytes,
                 std::string& err) {
        if (!data_ || sealed_ || !original || !phase || !covers(layer) ||
            expert<0 || expert>=int64_t(experts) || slot<0 || slot>=int32_t(10*experts)) {
            err="invalid modality CPU image capture identity";return false;
        }
        const size_t l=size_t(layer),e=size_t(expert),i=l*experts+e,owner=l/10;
        if (original_bytes!=original_bytes_[l] || phase_bytes!=phase_bytes_[l] ||
            seen_[i] || count_[l]!=e || owner_slot_seen_[owner][size_t(slot)]) {
            err="duplicate, unordered or mismatched modality CPU image capture";return false;
        }
        uint8_t* a=data_+original_offset_[l]+e*original_bytes;
        uint8_t* b=data_+phase_offset_[l]+e*phase_bytes;
        std::memcpy(a,original,size_t(original_bytes));
        if (std::memcmp(a,original,size_t(original_bytes))!=0) {
            err="modality immutable original copy differs";return false;
        }
        if (b!=a) std::memcpy(b,phase,size_t(phase_bytes));
        if (std::memcmp(b,phase,size_t(phase_bytes))!=0) {
            err="modality immutable phase copy differs";return false;
        }
        if (!e) original_digest_[l]=phase_digest_[l]=core::fnv1a64(nullptr,0);
        const int64_t original_id[]={layer,expert,slot,int64_t(original_bytes)};
        original_digest_[l]=core::fnv1a64(reinterpret_cast<const uint8_t*>(original_id),sizeof(original_id),original_digest_[l]);
        original_digest_[l]=core::fnv1a64(a,original_bytes,original_digest_[l]);
        if (b==a) phase_digest_[l]=original_digest_[l];
        else {
            const int64_t phase_id[]={layer,expert,slot,int64_t(phase_bytes)};
            phase_digest_[l]=core::fnv1a64(reinterpret_cast<const uint8_t*>(phase_id),sizeof(phase_id),phase_digest_[l]);
            phase_digest_[l]=core::fnv1a64(b,phase_bytes,phase_digest_[l]);
        }
        slots_[i]=slot;seen_[i]=true;owner_slot_seen_[owner][size_t(slot)]=true;++count_[l];
        return true;
    }

    bool seal(const Extents& verified_phase_digest,std::string& err) {
        if (!data_ || sealed_) {err="modality CPU images cannot be sealed in this state";return false;}
        for (size_t l=0;l<layers;++l) {
            if (only_layer_>=0 && int64_t(l)!=only_layer_) continue;
            if (count_[l]!=experts || phase_digest_[l]!=verified_phase_digest[l]) {
                err="modality immutable CPU images lack a complete verified phase witness";return false;
            }
        }
        if (only_layer_<0) {
            for (bool v:seen_) if (!v) {err="modality CPU image identity missing";return false;}
            for (const auto& owner:owner_slot_seen_) for (bool v:owner)
                if (!v) {err="modality CPU image owner slot missing";return false;}
        }
#if defined(__linux__)
        if (::mprotect(data_,mapped_bytes_,PROT_READ)!=0) {
            err="modality CPU image read-only protection failed";return false;
        }
        sealed_=true;return true;
#else
        err="modality CPU image sealing requires Linux";return false;
#endif
    }

    const uint8_t* image(bool original,int64_t layer,int64_t expert,int32_t slot,uint64_t& bytes) const {
        bytes=0;
        if (!sealed_ || !covers(layer) || expert<0 || expert>=int64_t(experts)) return nullptr;
        const size_t l=size_t(layer),e=size_t(expert);
        if (slots_[l*experts+e]!=slot) return nullptr;
        bytes=original?original_bytes_[l]:phase_bytes_[l];
        return data_+(original?original_offset_[l]:phase_offset_[l])+e*bytes;
    }
    uint64_t captured_phase_digest(size_t layer) const {return phase_digest_.at(layer);}
    uint64_t captured_original_digest(size_t layer) const {return original_digest_.at(layer);}
    bool covers(int64_t layer) const {
        return data_ && layer>=0 && layer<int64_t(layers) && (only_layer_<0 || layer==only_layer_);
    }
    int64_t only_layer() const {return only_layer_;}
    uint64_t sealed_digest(bool original,size_t layer) const {
        return sealed_?(original?original_digest_.at(layer):phase_digest_.at(layer)):0;
    }
    bool sealed() const {return sealed_;}
    uint64_t bytes() const {return payload_bytes_;}
    uint64_t mapped_bytes() const {return mapped_bytes_;}
    uint64_t original_bytes() const {return original_total_;}
    uint64_t extra_phase_bytes() const {return payload_bytes_-original_total_;}

private:
    uint8_t* data_=nullptr;
    size_t mapped_bytes_=0;
    uint64_t payload_bytes_=0,original_total_=0;
    bool sealed_=false;
    int64_t only_layer_=-1;
    Extents original_offset_{},phase_offset_{},original_bytes_{},phase_bytes_{};
    Extents original_digest_{},phase_digest_{};
    std::array<uint16_t,layers> count_{};
    std::array<int32_t,layers*experts> slots_{};
    std::array<bool,layers*experts> seen_{};
    std::array<std::array<bool,10*experts>,owners> owner_slot_seen_{};
};
} // namespace strata::program::qwen4_affine_cache
