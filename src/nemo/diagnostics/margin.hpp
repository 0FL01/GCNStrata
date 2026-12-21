#pragma once
#include "margin_pair.hpp"

namespace nemo {
__global__ void margin_mix(float* repeat,const float* original) {
    int i=blockIdx.x*256+threadIdx.x;
    repeat[i]=original[i]+0.25f*(repeat[i]-original[i]);
}

// A cold P has drained all stages, joined the draft and saved host logits.
// Borrow only transient block buffers, never the live split-head projection.
inline std::string margin_report(Session& session) {
    static_assert(architecture::graph.blocks[43].mixer==architecture::Mixer::Dense);
    static_assert(tile_rows*width>=wide && wide%256==0);
    const int row=session.margin_row;
    if (row<0 || row>=tile_rows || session.device_winner>=0)
        throw std::runtime_error("invalid margin frontier");
    const MarginPair pair(session.scores);
    const double base=MarginPair::gap(session.scores[pair.a],session.scores[pair.b]);
    auto& last=*session.stages[3];
    auto& block=*last.blocks.back();
    const float* original=last.r+row*wide;
    auto evaluate=[&](bool frozen) {
        last.select();
        auto s=last.stream;
        float* repeat=block.shortcut;
        move_rows(repeat,original,wide,hipMemcpyDeviceToDevice,s);
        if (frozen) block.ffn->add(repeat,block.y+row*width,s,1);
        else block.run(repeat,0,1,s,nullptr);
        margin_mix<<<wide/256,256,0,s>>>(repeat,original);
        wide_input(repeat,last.read,last.gain,block.x,s,1);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s));
        std::array<float,width> hidden;
        HIP_OK(hipMemcpy(hidden.data(),block.x,sizeof(hidden),hipMemcpyDeviceToHost));

        // Same full-shard kernel and layout as SplitHead::project_host. Only
        // project shards containing A/B. Keep y intact until DAL is consumed.
        constexpr int rows=SplitHead::rows;
        static_assert(tile_rows*width>=rows);
        float a=0,b=0;
        for (int d=0;d<4;++d) {
            if (pair.a/rows!=d && pair.b/rows!=d) continue;
            auto& stage=*session.stages[d];
            stage.select();
            auto& buf=*stage.blocks.back();
            HIP_OK(hipMemcpy(buf.x,hidden.data(),sizeof(hidden),hipMemcpyHostToDevice));
            q8_plane(session.split->part[d].w,buf.x,buf.shortcut,width,rows,stage.stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(stage.stream));
            if (pair.a/rows==d) HIP_OK(hipMemcpy(&a,buf.shortcut+pair.a%rows,sizeof(a),hipMemcpyDeviceToHost));
            if (pair.b/rows==d) HIP_OK(hipMemcpy(&b,buf.shortcut+pair.b%rows,sizeof(b),hipMemcpyDeviceToHost));
        }
        return MarginPair::gap(a,b);
    };
    // T2 writes block.y[0]; the frozen read must come first even at row 0.
    const double dal=evaluate(true);
    const double t2=evaluate(false);
    last.select();
    return pair.report(base,dal,t2);
}
} // namespace nemo
