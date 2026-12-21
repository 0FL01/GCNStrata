#pragma once
#include <cstdint>
#include <iostream>
#include <stdexcept>
namespace nemo {
// Host-only, one cold P. The last active run can be shorter than its microtile.
struct RouteResponse {
    static_assert(architecture::cuts[1]==12 && moe_detail::experts==512 && moe_detail::picks==10);
    static_assert(width==3072 && moe_detail::embed==width && vocab==262144);
    static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && sizeof(int)==4 && sizeof(float)==4);
    struct Row {
        int ids[moe_detail::picks];
        float values[width];
        bool ready=false;
    } rows[2];
    int length=0;
    uint32_t routes=0;

    void capture(int slot,const MoE& moe,const float* route,int count,hipStream_t stream) {
        auto& row=rows[slot];
        const int* ids=count==1 ? moe.ids : moe.scratch->ids+(count-1)*moe_detail::picks;
        // Probe runs on stream; primary singleton joins its fork in finish().
        // Fence the nonblocking stream explicitly, then finish both host copies
        // before the primary or the next block can reuse any scratch.
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(row.ids,ids,sizeof(row.ids),hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(row.values,route+(count-1)*width,sizeof(row.values),hipMemcpyDeviceToHost));
        row.ready=true;
    }
    void send(const float* scores) const {
        for(uint32_t i=0;i<routes;++i)
            if(!rows[i].ready) throw std::runtime_error("missing block 12 response");
        const uint32_t header[]={routes,0};
        std::cout.write("NEMORS01",8);
        std::cout.write(reinterpret_cast<const char*>(header),sizeof(header));
        std::cout.write(reinterpret_cast<const char*>(scores),vocab*sizeof(float));
        for(uint32_t i=0;i<routes;++i) {
            std::cout.write(reinterpret_cast<const char*>(rows[i].ids),sizeof(rows[i].ids));
            std::cout.write(reinterpret_cast<const char*>(rows[i].values),sizeof(rows[i].values));
        }
        std::cout.flush();
    }
};
} // namespace nemo
