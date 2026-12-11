#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/qwen4_affine_gu_profile.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/program/qwen4_modality_images.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace strata::program::qwen4_affine_cache {
namespace profile = core::qwen4_affine_gu;

// Original host files/NativeFmt keep their old offsets. These extents describe
// resident device slots only; never use them to index the source arena.
inline uint64_t payload_bytes(int64_t layer) {
    return profile::cache_blob_bytes(layer,kernels::cpu::expert_layout().blob_bytes(layer));
}
inline uint64_t max_payload_bytes() {
    const auto& lay=kernels::cpu::expert_layout();
    if (!profile::requested()) return lay.max_blob;
    uint64_t largest=0;
    for (int64_t l=0;l<lay.n_layers;++l) largest=std::max(largest,payload_bytes(l));
    return largest;
}
inline kernels::NativeExpertLayout source_layout(int64_t layer) {
    const auto& f=kernels::cpu::expert_layout().fmt[(size_t)layer];
    kernels::NativeExpertLayout out;
    out.gu_type=f.gu_type; out.d_type=f.d_type; out.n_embd=f.n_embd; out.n_ff=f.n_ff;
    out.gu_row=f.gu_row; out.d_row=f.d_row; out.up_off=f.up_off;
    out.down_off=f.down_off; out.bytes=f.bytes; out.tail_off=f.tail_off;
    return out;
}
inline bool layout_ok(const core::ModelGeometry& g,std::string& err) {
    if (!profile::requested()) return true;
#if defined(STRATA_HIP_GFX906)
    const auto& lay=kernels::cpu::expert_layout();
    if (!core::kQ4Lite || g.n_layers!=40 || g.n_expert!=256 || g.n_embd!=2048 || g.n_ff!=512 ||
        !lay.native || lay.n_layers!=40 || lay.n_expert!=256 || lay.fmt.size()!=40 || lay.bytes.size()!=40) {
        err="affine GU requires the native Qwen4 40-layer/256-expert N2048/FF512 target"; return false;
    }
    for (int64_t l=0;l<40;++l) {
        const auto source=source_layout(l);
        if (source.bytes!=lay.blob_bytes(l) || !payload_bytes(l) ||
            payload_bytes(l)>uint64_t(std::numeric_limits<int64_t>::max())) {
            err="affine GU source/runtime byte extent invalid at layer "+std::to_string(l); return false;
        }
        if (profile::selected_layer(l)) {
            kernels::NativeExpertLayout runtime;
            if (source.gu_type!=12 || source.d_type!=13 ||
                !profile::runtime_layout(l,source,runtime) ||
                runtime.bytes!=(profile::resident_dual_layer(l) ? profile::kResidentOriginalOffset : payload_bytes(l)) ||
                source.down_off!=kernels::kQwen4AffineOriginalGuBytes ||
                runtime.down_off!=profile::gu_bytes() ||
                runtime.bytes-runtime.down_off!=(profile::w4a4() ? kernels::kQwen4W4A4DownBytes : source.bytes-source.down_off)) {
                err="affine GU requires exact original Q4_K GU/Q5_K down at layer "+std::to_string(l); return false;
            }
        }
    }
    return true;
#else
    (void)g; err="affine GU requires the gfx906 build"; return false;
#endif
}

// One bounded startup conversion buffer. The resident-dual policy appends
// original bytes and a zero guard only to transformed slots.
// Full byte comparisons of all identities precede d_res publication. FNV below
// is a compact receipt of those compared bytes, not a substitute for memcmp.
struct Fill {
    profile::ExpertLeaf leaf;
    uint64_t generation;
    ModalityImages* capture_images = nullptr;
    const ModalityImages* immutable_images = nullptr;
    explicit Fill(profile::ExpertLeaf target = profile::ExpertLeaf::Phase, uint64_t epoch = 0,
                  ModalityImages* capture = nullptr, const ModalityImages* immutable = nullptr)
        : leaf(target), generation(epoch), capture_images(capture), immutable_images(immutable) {}
    bool original_leaf() const { return leaf == profile::ExpertLeaf::Original; }
    bool packed(int64_t layer) const { return !original_leaf() && profile::selected_layer(layer); }
    uint64_t image_bytes(int64_t layer) const {
        return original_leaf() ? kernels::cpu::expert_layout().blob_bytes(layer)
             : profile::resident_dual_layer(layer) ? profile::kResidentOriginalOffset : payload_bytes(layer);
    }
    std::vector<uint8_t> staging;
    std::array<uint16_t,40> count{};
    std::array<uint64_t,40> bytes{},digest{};
    std::array<bool,40*256> seen{};
    std::array<uintptr_t,40*256> verified_addresses{};
    std::array<uint64_t,40> original_digest{};
    bool resident_dual_sealed = false;

    static uint64_t hash_image(uint64_t h,int64_t layer,int64_t expert,int32_t at,
                               const uint8_t* image,uint64_t payload) {
        const int64_t identity[]={layer,expert,at,(int64_t)payload};
        h=core::fnv1a64(reinterpret_cast<const uint8_t*>(identity),sizeof(identity),h);
        return core::fnv1a64(image,payload,h);
    }

    template<class Cache>
    bool slot(Cache& cache,int32_t at,int64_t layer,int64_t expert,
              const uint8_t* original,std::string& err) {
        if (profile::resident_dual_requested() && (original_leaf() || generation || immutable_images || resident_dual_sealed ||
            (profile::host_one_requested() ? !capture_images || capture_images->sealed() ||
                 capture_images->only_layer()!=profile::kHostRebindLayer || !capture_images->covers(profile::kHostRebindLayer)
                                           : capture_images!=nullptr))) {
            err="resident dual only permits the initial combined upload"; return false;
        }
        if ((original_leaf() && !profile::modality_requested()) ||
            (leaf != profile::ExpertLeaf::Phase && leaf != profile::ExpertLeaf::Original) ||
            (capture_images && immutable_images) ||
            ((capture_images || immutable_images) && !profile::modality_requested()) ||
            (capture_images && original_leaf())) {
            err="original expert rebind requires the explicit modality policy"; return false;
        }
        if (!profile::requested())
            return original && cache.fill_slot_blocking(at,original,err,
                (int64_t)kernels::cpu::expert_layout().blob_bytes(layer));
#if defined(STRATA_HIP_GFX906)
        if (!original || layer<0 || layer>=40 || expert<0 || expert>=256 || at<0 || at>=cache.slots() ||
            seen[(size_t)(layer*256+expert)] || cache.slot_of(layer,expert)!=at) {
            err="affine GU invalid or duplicate cache fill identity"; return false;
        }
        const auto source=source_layout(layer);
        const uint64_t payload=image_bytes(layer);
        const bool dual=profile::resident_dual_layer(layer);
        const uint64_t written=dual ? profile::kResidentDualSlotBytes : payload;
        if (!payload || payload>uint64_t(std::numeric_limits<int64_t>::max()) ||
            cache.slot_room(at)<payload_bytes(layer) || !cache.device_slot(at) ||
            (profile::resident_dual_requested() && reinterpret_cast<uintptr_t>(cache.device_slot(at))%256)) {
            err="affine GU cache slot does not cover the full runtime payload"; return false;
        }
        const uint8_t* image=original;
        if (immutable_images) {
            uint64_t bytes=0,source_bytes=0;
            const uint8_t* source_image=immutable_images->image(true,layer,expert,at,source_bytes);
            image=immutable_images->image(original_leaf(),layer,expert,at,bytes);
            if (count[(size_t)layer]!=expert || !image || bytes!=payload ||
                original!=source_image || source_bytes!=source.bytes) {
                err="modality immutable image, source or fixed slot identity differs";return false;
            }
        } else if (packed(layer)) {
            kernels::NativeExpertLayout runtime;
            if (!profile::runtime_layout(layer,source,runtime) || runtime.bytes!=payload) {
                err="affine GU cache fill layout changed"; return false;
            }
            staging.resize((size_t)written);
            if (profile::w4a4()) {
                if (!kernels::qwen4_w4a4_pack_expert_v1(original,source.bytes,source,
                        staging.data(),(size_t)payload,err)) return false;
                if (dual) {
                    std::memcpy(staging.data()+payload,original,source.bytes);
                    std::memset(staging.data()+payload+source.bytes,0,profile::kResidentOriginalGuard);
                }
            } else {
                if (!kernels::qwen4_affine_pack_gu_v1(original,source.bytes,source,
                        staging.data(),kernels::kQwen4AffineGuBytes,err)) return false;
                std::memcpy(staging.data()+runtime.down_off,original+source.down_off,source.bytes-source.down_off);
            }
            image=staging.data();
        }
        const bool rebound=profile::host_rebind_layer(layer);
        // Prove Original on the actual rebound slot before restoring the
        // startup Phase image. Neither byte comparison can be skipped.
        if (rebound && (!cache.fill_slot_blocking(at,original,err,int64_t(source.bytes)) ||
                        !cache.verify_slot(at,original,err,int64_t(source.bytes)))) return false;
        // Combined memcmp covers both images, including the zero guard, at
        // the actual slot address. Never retain the conversion/source bytes.
        if (!cache.fill_slot_blocking(at,image,err,(int64_t)written) ||
            !cache.verify_slot(at,image,err,(int64_t)written)) return false;
        auto& h=digest[(size_t)layer];
        if (capture_images && (!profile::resident_dual_requested() || rebound)) {
            if (!capture_images->capture(layer,expert,at,original,source.bytes,image,payload,err)) return false;
            h=capture_images->captured_phase_digest((size_t)layer);
        } else if (immutable_images) {
            // Every destination byte has just been read back and compared with
            // the sealed canonical image. That equality proves the cached
            // identity+payload digest; no hash-only replacement of readback.
            if (count[(size_t)layer]==255) h=immutable_images->sealed_digest(original_leaf(),(size_t)layer);
        } else {
            if (!count[(size_t)layer]) h=core::fnv1a64(nullptr,0);
            h=hash_image(h,layer,expert,at,image,payload);
        }
        if (profile::resident_dual_requested()) {
            verified_addresses[(size_t)(layer*256+expert)]=reinterpret_cast<uintptr_t>(cache.device_slot(at));
            auto& oh=original_digest[(size_t)layer];
            if (dual) oh=hash_image(count[(size_t)layer]?oh:core::fnv1a64(nullptr,0),layer,expert,at,
                                    image+payload,source.bytes);
            else if (rebound) oh=hash_image(count[(size_t)layer]?oh:core::fnv1a64(nullptr,0),layer,expert,at,
                                           original,source.bytes);
            else oh=h; // identical address and bytes for both leaves
        }
        ++count[(size_t)layer]; bytes[(size_t)layer]+=payload; seen[(size_t)(layer*256+expert)]=true;
        return true;
#else
        (void)at; (void)layer; (void)expert;
        err="affine GU cache fill requires gfx906"; return false;
#endif
    }
    // At selection time revalidate every address against the startup bytes
    // witness. No device I/O; no caller can change the residency map or move
    // the immutable arena under the admitted full-resident PP4 policy.
    template<class Cache>
    bool dual_owner_view(const Cache& cache,int dev,int64_t lb,int64_t le,
                         profile::ExpertLeaf wanted,std::string& err) const {
        if (!profile::resident_dual_requested() || lb != int64_t(dev)*10 || dev<0 || dev>=4 || le!=lb+10 ||
            cache.slots()!=2560 || cache.resident()!=2560 ||
            (wanted!=profile::ExpertLeaf::Phase && wanted!=profile::ExpertLeaf::Original)) {
            err="resident dual has the wrong complete owner/view"; return false;
        }
        std::array<bool,2560> slots{};
        for (int64_t l=0;l<40;++l) {
            const bool owned=l>=lb && l<le;
            const auto view=profile::payload_offset(l,wanted);
            const auto extent=wanted==profile::ExpertLeaf::Phase ? image_bytes(l) : source_layout(l).bytes;
            for (int64_t e=0;e<256;++e) {
                const int32_t at=cache.slot_of(l,e);
                if (!owned) {
                    if (at==core::kNotResident) continue;
                } else if (at>=0 && at<2560 && !slots[(size_t)at] && seen[(size_t)(l*256+e)]) {
                    const auto address=reinterpret_cast<uintptr_t>(cache.device_slot(at));
                    const auto room=cache.slot_room(at);
                    const auto tail=wanted==profile::ExpertLeaf::Original && (view || profile::host_rebind_layer(l))
                        ? profile::kResidentOriginalGuard : 0;
                    if (address && address%256==0 && address==verified_addresses[(size_t)(l*256+e)] &&
                        room==uint64_t(core::ExpertCache::slot_stride((int64_t)payload_bytes(l),cache.slot_guard())) &&
                        extent && view+extent+tail<=room) {
                        slots[(size_t)at]=true; continue;
                    }
                }
                err="resident dual address/extent/identity changed at layer "+std::to_string(l)+
                    " expert "+std::to_string(e); return false;
            }
        }
        return true;
    }

    // Caller has drained all owners and invalidated every old graph. This
    // operation cannot touch dual/shared banks or publish an active leaf. A
    // partial copy/readback failure poisons the process; the caller must exit.
    template<class Cache,class Progress>
    bool rebind_host_one(Cache& cache,int dev,profile::ExpertLeaf wanted,Progress&& progress,std::string& err) const {
        constexpr int l=profile::kHostRebindLayer;
        if (!profile::host_one_requested() || dev!=profile::kHostRebindOwner ||
            !resident_dual_sealed || !capture_images || !capture_images->sealed()) {
            err="host-one rebind has no sealed scoped startup proof or wrong owner";return false;
        }
        if (!dual_owner_view(cache,dev,dev*10,(dev+1)*10,wanted,err)) return false;
        const bool original=wanted==profile::ExpertLeaf::Original;
        const uint64_t extent=original?profile::kResidentOriginalBytes:profile::kResidentOriginalOffset;
        for (int e=0;e<256;++e) {
            const int32_t at=cache.slot_of(l,e);
            uint64_t bytes=0;
            const uint8_t* image=capture_images->image(original,l,e,at,bytes);
            if (!image || bytes!=extent) {err="sealed host-one image or slot mismatch";return false;}
            if (!cache.fill_slot_blocking(at,image,err,int64_t(bytes)) ||
                !cache.verify_slot(at,image,err,int64_t(bytes))) return false;
            if ((e&15)==15) progress();
        }
        return true;
    }

    template<class Cache>
    bool owner(const Cache& cache,int dev,int64_t lb,int64_t le,std::string& err) const {
        if (!profile::requested()) return true;
        if (lb<0 || le>40 || le-lb!=10 || dev!=lb/10 ||
            cache.resident()!=(le-lb)*256 || cache.slots()!=(le-lb)*256) {
            err="affine GU requires all 2560 expert identities on each canonical owner"; return false;
        }
        if (profile::resident_dual_requested() &&
            (!dual_owner_view(cache,dev,lb,le,profile::ExpertLeaf::Phase,err) ||
             !dual_owner_view(cache,dev,lb,le,profile::ExpertLeaf::Original,err))) return false;
        std::set<int32_t> slots;
        for (int64_t l=0;l<40;++l) for (int64_t e=0;e<256;++e) {
            const int32_t at=cache.slot_of(l,e);
            if (l<lb || l>=le) {
                if (at!=core::kNotResident) {err="affine GU foreign cache identity";return false;}
            } else if (at<0 || at>=cache.slots() || !slots.insert(at).second ||
                !seen[(size_t)(l*256+e)] || !cache.device_slot(at) || cache.slot_room(at)<payload_bytes(l)) {
                err="affine GU incomplete/aliased runtime residency map";return false;
            }
        }
        for (int64_t l=lb;l<le;++l) {
            if (count[(size_t)l]!=256 || bytes[(size_t)l]!=256*image_bytes(l)) {
                err="affine GU full-byte readback inventory incomplete"; return false;
            }
            const auto source=source_layout(l);
            const bool is_packed=packed(l);
            if (profile::resident_dual_requested()) {
                const auto offset=profile::payload_offset(l,profile::ExpertLeaf::Original);
                const bool rebound=profile::host_rebind_layer(l);
                if (profile::host_one_requested()) {
                    std::fprintf(stderr,"QWEN4_MODALITY_HOST_ONE_BANK dev=%d layer=%lld experts=256 mode=%s "
                        "slot_payload_bytes=%llu phase_bytes=%llu original_offset=%zu original_bytes=%zu guard_bytes=%zu "
                        "phase_fnv=%016llx original_fnv=%016llx startup_verified_bytes=%llu full_byte_readback=1\n",
                        dev,(long long)l,rebound?"rebind":offset?"dual":"shared",(unsigned long long)payload_bytes(l),
                        (unsigned long long)image_bytes(l),offset,source.bytes,offset?profile::kResidentOriginalGuard:0,
                        (unsigned long long)digest[(size_t)l],(unsigned long long)original_digest[(size_t)l],
                        (unsigned long long)(256*(payload_bytes(l)+(rebound?source.bytes:0))));
                    continue;
                }
                std::fprintf(stderr,"QWEN4_MODALITY_DUAL_BANK dev=%d layer=%lld experts=256 "
                    "slot_payload_bytes=%llu phase_bytes=%llu original_offset=%zu original_bytes=%zu guard_bytes=%zu "
                    "phase_fnv=%016llx original_fnv=%016llx unique_verified_bytes=%llu full_byte_readback=1\n",
                    dev,(long long)l,(unsigned long long)payload_bytes(l),(unsigned long long)image_bytes(l),
                    offset,source.bytes,offset?profile::kResidentOriginalGuard:0,
                    (unsigned long long)digest[(size_t)l],(unsigned long long)original_digest[(size_t)l],
                    (unsigned long long)(256*payload_bytes(l)));
                continue;
            }
            if (profile::modality_requested()) {
                std::fprintf(stderr,"QWEN4_MODALITY_BANK generation=%llu leaf=%s dev=%d layer=%lld experts=256 "
                    "gu_type=%d down_type=%d source_bytes=%zu slot_payload_bytes=%llu active_payload_bytes=%llu "
                    "down_offset=%zu verified_bytes=%llu full_payload_fnv=%016llx\n",
                    (unsigned long long)generation,profile::leaf_identity(leaf),dev,(long long)l,
                    source.gu_type,source.d_type,source.bytes,(unsigned long long)payload_bytes(l),
                    (unsigned long long)image_bytes(l),is_packed?profile::gu_bytes():source.down_off,
                    (unsigned long long)bytes[(size_t)l],(unsigned long long)digest[(size_t)l]);
                continue;
            }
            std::fprintf(stderr,"AFFINE_GU_BANK dev=%d layer=%lld experts=256 gu_type=%d down_type=%d "
                "source_bytes=%zu runtime_bytes=%llu packed_gu_bytes=%zu down_offset=%zu "
                "verified_bytes=%llu full_payload_fnv=%016llx\n",dev,(long long)l,source.gu_type,source.d_type,
                source.bytes,(unsigned long long)payload_bytes(l),
                is_packed?profile::gu_bytes():size_t(0),
                is_packed?profile::gu_bytes():source.down_off,
                (unsigned long long)bytes[(size_t)l],(unsigned long long)digest[(size_t)l]);
        }
        return true;
    }
    // Called only after the corresponding owner thread has joined and its
    // complete cache map passed owner(). No worker mutates this aggregate.
    bool absorb_owner(const Fill& part,int dev,int64_t lb,int64_t le,std::string& err) {
        if (!immutable_images || part.immutable_images!=immutable_images || capture_images || part.capture_images ||
            part.leaf!=leaf || part.generation!=generation || lb<0 || le>40 || le-lb!=10 || dev!=lb/10) {
            err="modality owner proof has a different immutable image or generation";return false;
        }
        for (int64_t l=0;l<40;++l) {
            const bool owned=l>=lb && l<le;
            if (part.count[(size_t)l]!=(owned?256:0) || (!owned && part.bytes[(size_t)l]) ||
                (owned && count[(size_t)l])) {
                err="modality owner proof count overlaps or is incomplete";return false;
            }
            for (int64_t e=0;e<256;++e) {
                const size_t i=(size_t)(l*256+e);
                if (part.seen[i]!=owned || (owned && seen[i])) {
                    err="modality owner proof identity overlaps or is incomplete";return false;
                }
            }
        }
        for (int64_t l=lb;l<le;++l) {
            count[(size_t)l]=part.count[(size_t)l];bytes[(size_t)l]=part.bytes[(size_t)l];
            digest[(size_t)l]=part.digest[(size_t)l];
            for (int64_t e=0;e<256;++e) seen[(size_t)(l*256+e)]=true;
        }
        return true;
    }
    bool finish(std::string& err) {
        if (!profile::requested()) return true;
        uint64_t total=0;
        for (int64_t l=0;l<40;++l) {
            if (count[(size_t)l]!=256 || bytes[(size_t)l]!=256*image_bytes(l)) {
                err="affine GU incomplete whole-model byte witness"; return false;
            }
            total+=bytes[(size_t)l];
        }
        if (!std::all_of(seen.begin(),seen.end(),[](bool v){return v;})) {
            err="affine GU missing whole-model expert identity"; return false;
        }
        constexpr int l=profile::kHostRebindLayer;
        if (profile::host_one_requested() &&
            (!capture_images || capture_images->only_layer()!=l || capture_images->bytes()!=profile::kHostRebindImageBytes ||
             capture_images->captured_original_digest(l)!=original_digest[l])) {
            err="host-one original bytes lack the exact scoped startup witness";return false;
        }
        if (capture_images && !capture_images->seal(digest,err)) return false;
        if (profile::host_one_requested()) {
            resident_dual_sealed=true;
            const auto extra=profile::resident_dual_extra(0)+profile::resident_dual_extra(1)+
                             profile::resident_dual_extra(2)+profile::resident_dual_extra(3);
            std::fprintf(stderr,"QWEN4_MODALITY_HOST_ONE_COMPLETE policy=%s owners=4 layers=40 experts=10240 "
                "dual_experts=5888 shared_experts=4096 rebound_experts=256 rebind_layer=%d rebind_dev=%d "
                "extra_gpu_bytes=%llu startup_verified_bytes=%llu full_byte_readback=1 "
                "host_image_bytes=%llu readonly=1\n",profile::math_identity(),l,profile::kHostRebindOwner,
                (unsigned long long)extra,(unsigned long long)(total+extra+capture_images->original_bytes()),
                (unsigned long long)capture_images->mapped_bytes());
        } else if (profile::resident_dual_requested()) {
            resident_dual_sealed=true;
            constexpr uint64_t extra=6144*(profile::kResidentOriginalBytes+profile::kResidentOriginalGuard);
            std::fprintf(stderr,"QWEN4_MODALITY_DUAL_COMPLETE policy=%s owners=4 layers=40 experts=10240 "
                "dual_experts=6144 shared_experts=4096 extra_gpu_bytes=%llu unique_verified_bytes=%llu "
                "full_byte_readback=1 host_image_bytes=0\n",profile::math_identity(),(unsigned long long)extra,
                (unsigned long long)(total+extra));
        } else if (profile::modality_requested()) {
            std::fprintf(stderr,"QWEN4_MODALITY_BANKS_COMPLETE policy=%s generation=%llu leaf=%s owners=4 "
                "layers=40 experts=10240 packed_experts=%u storage_extra_bytes=%llu active_extra_bytes=%llu "
                "verified_bytes=%llu full_byte_readback=1\n",profile::math_identity(),
                (unsigned long long)generation,profile::leaf_identity(leaf),original_leaf()?0u:6144u,
                (unsigned long long)(6144*profile::extra_bytes()),
                (unsigned long long)(original_leaf()?0:6144*profile::extra_bytes()),(unsigned long long)total);
        } else std::fprintf(stderr,"AFFINE_GU_BANKS_COMPLETE math=%s dot=%u owners=4 layers=40 experts=10240 "
            "packed_experts=6144 extra_bytes=%llu verified_bytes=%llu full_byte_readback=1\n",
            profile::math_identity(),(unsigned)profile::config().dot,
            (unsigned long long)(6144*profile::extra_bytes()),(unsigned long long)total);
        std::vector<uint8_t>().swap(staging);
        return true;
    }
};
} // namespace strata::program::qwen4_affine_cache
