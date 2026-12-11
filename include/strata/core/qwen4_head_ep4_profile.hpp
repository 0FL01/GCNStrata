#pragma once
#include <string_view>

namespace strata::core {
// Immutable constructor option. The default preserves the retained full40
// target. No environment read or late graph/session profile mutation is allowed.
enum class Qwen4HeadEp4GdnProfile { Legacy=0, Rows2Commit64=1 };
enum class Qwen4HeadEp4ExpertProfile { Phase8To31=0, Original=1, OriginalSplit32=2 };
enum class Qwen4HeadEp4Transport { Baseline=0, ChunkPush8=1 };
inline constexpr const char* kQwen4HeadEp4PhaseMath =
    "qwen4-head-ep4-gdn4-qsa2-phase-experts-original-dense-head-v1";
inline constexpr const char* kQwen4HeadEp4Rows2PhaseMath =
    "qwen4-head-ep4-gdn4-r2-commit64-qsa2-phase-experts-original-dense-head-v1";
inline constexpr const char* kQwen4HeadEp4Rows2ComponentMath =
    "qwen4-head-ep4-gdn4-r2-commit64-qsa2-f32rank-v1";
inline constexpr const char* kQwen4HeadEp4OriginalMath =
    "qwen4-head-ep4-gdn4-qsa2-original-experts-dense-head-v1";
inline constexpr const char* kQwen4HeadEp4Rows2OriginalMath =
    "qwen4-head-ep4-gdn4-r2-commit64-qsa2-original-experts-dense-head-v1";

inline constexpr const char* kQwen4HeadEp4Split32Math =
    "qwen4-head-ep4-gdn4-qsa2-original-split32-dense-head-v1";
inline constexpr const char* kQwen4HeadEp4Rows2Split32Math =
    "qwen4-head-ep4-gdn4-r2-commit64-qsa2-original-split32-dense-head-v1";

constexpr bool qwen4_head_ep4_gdn_profile_valid(Qwen4HeadEp4GdnProfile p) {
    return p==Qwen4HeadEp4GdnProfile::Legacy || p==Qwen4HeadEp4GdnProfile::Rows2Commit64;
}
constexpr bool qwen4_head_ep4_gdn_rows2(Qwen4HeadEp4GdnProfile p,int tokens) {
    return p==Qwen4HeadEp4GdnProfile::Rows2Commit64 && tokens>=1 && tokens<=8;
}
constexpr const char* qwen4_head_ep4_math(Qwen4HeadEp4GdnProfile p) {
    return p==Qwen4HeadEp4GdnProfile::Legacy?kQwen4HeadEp4PhaseMath:
           p==Qwen4HeadEp4GdnProfile::Rows2Commit64?kQwen4HeadEp4Rows2PhaseMath:nullptr;
}
constexpr bool qwen4_head_ep4_expert_profile_valid(Qwen4HeadEp4ExpertProfile p) {
    return p==Qwen4HeadEp4ExpertProfile::Phase8To31 || p==Qwen4HeadEp4ExpertProfile::Original || p==Qwen4HeadEp4ExpertProfile::OriginalSplit32;
}
constexpr const char* qwen4_head_ep4_math(Qwen4HeadEp4GdnProfile g,Qwen4HeadEp4ExpertProfile e) {
    if(!qwen4_head_ep4_gdn_profile_valid(g)||!qwen4_head_ep4_expert_profile_valid(e))return nullptr;
    if(e==Qwen4HeadEp4ExpertProfile::Phase8To31)return qwen4_head_ep4_math(g);
    if(e==Qwen4HeadEp4ExpertProfile::OriginalSplit32)
        return g==Qwen4HeadEp4GdnProfile::Legacy?kQwen4HeadEp4Split32Math:kQwen4HeadEp4Rows2Split32Math;
    return g==Qwen4HeadEp4GdnProfile::Legacy?kQwen4HeadEp4OriginalMath:kQwen4HeadEp4Rows2OriginalMath;
}
constexpr const char* qwen4_head_ep4_expert_profile_name(Qwen4HeadEp4ExpertProfile p) {
    return p==Qwen4HeadEp4ExpertProfile::Phase8To31?"phase8-31":p==Qwen4HeadEp4ExpertProfile::Original?"original":
        p==Qwen4HeadEp4ExpertProfile::OriginalSplit32?"original-split32":nullptr;
}
inline bool qwen4_head_ep4_expert_profile_parse(std::string_view name,Qwen4HeadEp4ExpertProfile& p) {
    if(name=="phase8-31"){p=Qwen4HeadEp4ExpertProfile::Phase8To31;return true;}
    if(name=="original"){p=Qwen4HeadEp4ExpertProfile::Original;return true;}
    if(name=="original-split32"){p=Qwen4HeadEp4ExpertProfile::OriginalSplit32;return true;}
    return false;
}
constexpr bool qwen4_head_ep4_transport_valid(Qwen4HeadEp4Transport p) {
    return p==Qwen4HeadEp4Transport::Baseline || p==Qwen4HeadEp4Transport::ChunkPush8;
}
constexpr const char* qwen4_head_ep4_transport_name(Qwen4HeadEp4Transport p) {
    return p==Qwen4HeadEp4Transport::Baseline?"baseline":p==Qwen4HeadEp4Transport::ChunkPush8?"push8":nullptr;
}
inline bool qwen4_head_ep4_transport_parse(std::string_view name,Qwen4HeadEp4Transport& p) {
    if(name=="baseline"){p=Qwen4HeadEp4Transport::Baseline;return true;}
    if(name=="push8"){p=Qwen4HeadEp4Transport::ChunkPush8;return true;}
    return false;
}
constexpr const char* qwen4_head_ep4_gdn_profile_name(Qwen4HeadEp4GdnProfile p) {
    return p==Qwen4HeadEp4GdnProfile::Legacy?"legacy":
           p==Qwen4HeadEp4GdnProfile::Rows2Commit64?"rows2-commit64":nullptr;
}
inline bool qwen4_head_ep4_gdn_profile_parse(std::string_view name,Qwen4HeadEp4GdnProfile& p) {
    if(name=="legacy"){p=Qwen4HeadEp4GdnProfile::Legacy;return true;}
    if(name=="rows2-commit64"){p=Qwen4HeadEp4GdnProfile::Rows2Commit64;return true;}
    return false;
}
}
