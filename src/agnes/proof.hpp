#pragma once
#include "pipeline.hpp"

namespace agnes {
// This diagnostic runs only on built-in synthetic tokens. Compare the actual
// committed words, not statistics, including all logical GDN matrices. Never
// compare unused ring slots or abandoned speculative KV.
inline void Pipeline::proof() {
    require(capacity>=64 && draft_state,"proof configuration");
    drafting=true;
    auto last_logits=[&](int pos,int row) {
        auto r=run(head_gpu,pos,1);
        auto* logits=project(r,row);
        std::vector<float> out(V);
        check(hipMemcpyAsync(out.data(),logits,V*4,hipMemcpyDeviceToHost,r.stream));
        dev[head_gpu].sync();
        return out;
    };
    auto capture=[&](int position) {
        std::vector<std::vector<char>> values;
        auto copy=[&](Device& d,const void* from,size_t bytes) {
            auto& dst=values.emplace_back(bytes);
            if(bytes) check(hipMemcpyAsync(dst.data(),from,bytes,hipMemcpyDeviceToHost,d.stream));
        };
        for(int i=0;i<Layers;i++) {
            Device& d=dev[owner(i)]; d.select();
            if(i%4==3) {
                size_t off,bytes;
                qsa_tail(position,off,bytes);
                auto* base=static_cast<char*>(state[i]);
                copy(d,base+off,bytes);
                copy(d,base+QsaRing,1088*position);
                copy(d,base+QsaRing+1088*capacity,(position/4)*128*4);
            } else {
                gdn_save(d.stream,position,state[i],d.tmp.ptr);
                copy(d,d.tmp.ptr,gdn_snapshot_bytes());
            }
            d.sync();
        }
        dev[0].select();
        for(int i=position-9;i<position;++i)
            copy(dev[0],static_cast<float*>(ple_state)+(i%17)*HC,HC*4);
        dev[0].sync();
        auto& d=dev[head_gpu]; d.select();
        // Five layers, K and V in separate chronological rings.
        for(int i=0;i<10;i++) copy(d,static_cast<float*>(draft_state)+i*DRAFT_WINDOW*1024,position*1024*4);
        d.sync();
        return values;
    };
    Tokens ids(40);
    for(int i=0;i<40;++i) ids[i]=(i*4217+23)%V;
    ids[16]=248044;
    constexpr int start=19;
    // Width one and grouped predictors must agree even on non-winning
    // vocabulary items; a matching ID alone is not an arithmetic witness.
    reset();
    forward(ids,0,start,false); dev[head_gpu].sync();
    std::vector<std::vector<float>> single;
    for(int i=0;i<8;i++) {
        forward(ids,start+i,1,false);
        single.push_back(last_logits(start+i,0));
    }
    for(int width=2;width<=8;width++) {
        reset();
        forward(ids,0,start,false); dev[head_gpu].sync();
        forward(ids,start,width,true);
        auto r=run(head_gpu,start,width);
        auto* logits=project(r);
        std::vector<float> batch_scores(width*V);
        check(hipMemcpyAsync(batch_scores.data(),logits,width*V*4,hipMemcpyDeviceToHost,r.stream));
        dev[head_gpu].sync();
        for(int i=0;i<width;i++)
            require(std::equal(single[i].begin(),single[i].end(),batch_scores.begin()+size_t(i)*V),
                    "AR/verification logits at width "+std::to_string(width)+" row "+std::to_string(i));
    }
    progress("AR and verification logits match");
    for(int cut:{0,4,7,10}) for(int accepted=0;accepted<=8;accepted++) {
        int prefix=start+accepted, end=prefix+2;
        reset();
        forward(ids,0,end,false); dev[head_gpu].sync();
        auto scores=last_logits(end-1,end-1);
        auto reference=capture(end);
        reset();
        forward(ids,0,start,false); dev[head_gpu].sync();
        auto offered=ids;
        for(int j=prefix;j<start+8;j++) offered[j]+=400;
        if(cut==10) {
            using Rows=Handoff<Cards>;
            Rows rows(3,[&](int g,const Rows::Row& r) {
                auto p=packets[r.index%Cards].view(r.epoch,r.base+r.index);
                if(!g) fill(p,r.epoch==1?offered:ids,p.pos,1);
                submit(g,p,true,r.index);
                dev[g].sync();
            });
            rows.begin(start,8); rows.publish();
            rows.run([&](int i) {
                if(i<accepted) require(single[i]==last_logits(start+i,0),"handoff logits");
                return i+1<accepted;
            });
            // No intervening fence: the new anchor starts before the rejected
            // tail has finished on the middle devices. Taps still precede it.
            rows.begin(prefix,2);
            append_taps(start,accepted);
            rows.publish(); rows.run([](int){return true;});
            rows.drain(); append_taps(prefix,2);
        } else {
            if(cut==7) {
                verify_wave(offered,start,8,3,[]{},[&](int i) {
                    if(i<accepted) require(single[i]==last_logits(start+i,0),"wave logits");
                    return i+1<accepted;
                });
            } else if(!cut) {
                forward(offered,start,8,true); dev[head_gpu].sync();
            } else {
                forward(offered,start,cut,true); dev[head_gpu].sync();
                fill(packets[1],offered,start+cut,8-cut);
                for(int g=0;g<Cards-(accepted<cut);++g) {
                    submit(g,packets[1],true,cut);
                    dev[g].sync();
                }
            }
            append_taps(start,accepted);
            if(accepted%2) {
                Snapshot s{prefix,{}};
                checkpoint(s,false);
                forward(ids,prefix,8,false); dev[head_gpu].sync();
                checkpoint(s,true);
            }
            forward(ids,prefix,1,false); dev[head_gpu].sync();
            forward(ids,prefix+1,1,true); dev[head_gpu].sync();
            append_taps(prefix+1,1);
        }
        require(scores==last_logits(end-1,0),"rollback logits for length "+std::to_string(accepted));
        auto test=capture(end);
        for(size_t j=0;j<test.size();j++) if(reference[j]!=test[j]) {
            auto mismatch=std::mismatch(reference[j].begin(),reference[j].end(),test[j].begin());
            throw std::runtime_error("rollback disagreement length="+std::to_string(accepted)+
                " span="+std::to_string(j)+" byte="+std::to_string(mismatch.first-reference[j].begin()));
        }
        progress("verified prefix "+std::to_string(accepted)+" cut "+std::to_string(cut));
    }
    reset();
}
}
