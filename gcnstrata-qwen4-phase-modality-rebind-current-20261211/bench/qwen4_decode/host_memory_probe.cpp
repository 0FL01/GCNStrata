// CPU only: inspect the real host/container namespace without allocating the
// proposed arena, loading a model, or opening a GPU device.
#include "strata/core/conversation_memory.hpp"
#include <cstdio>

int main() {
    const auto r=strata::core::sample_host_memory_strict();
    const auto legacy=strata::core::sample_host_memory();
    constexpr uint64_t bytes=34644951040ull, floor=2ull<<30;
    if(!r) {
        std::printf("{\"status\":\"UNKNOWN_STRICT_CGROUP\",\"legacy_known\":%s,\"gpu_execution\":false,"
                    "\"model_loaded\":false,\"arena_allocated\":false}\n",legacy?"true":"false");
        return 1;
    }
    std::printf("{\"status\":\"PASS_STRICT_MEMORY_NAMESPACE\",\"source\":\"%s\","
                "\"available_bytes\":%llu,\"limit_bytes\":%llu,\"charged_bytes\":%llu,"
                "\"credit_bytes\":%llu,\"mem_available_bytes\":%llu,\"legacy_known\":%s,"
                "\"hypothetical_image_bytes\":%llu,\"hypothetical_floor_bytes\":%llu,\"fits_now\":%s,"
                "\"gpu_execution\":false,\"model_loaded\":false,\"arena_allocated\":false}\n",
                strata::core::memory_source_name(r->source),(unsigned long long)r->available,
                (unsigned long long)r->limit,(unsigned long long)r->current,(unsigned long long)r->credit,
                (unsigned long long)r->mem_available,legacy?"true":"false",(unsigned long long)bytes,
                (unsigned long long)floor,strata::core::conversation_memory_admit(r->available,bytes,floor)?"true":"false");
    return 0;
}
