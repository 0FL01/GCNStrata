#pragma once
// Included inside Session. D/J do not consume proposals or change ownership.
using Layout=StateLayout<Session>;
Layout committed() {return {*this};}
template<class F> void history(F fn) {committed().history(fn);}

std::string state_digest(bool draft_only=false) {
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
    const uint64_t pos=tokens.size();
    std::vector<float> buf(vocab);
    auto device=[&](const float* p,size_t bytes) {
        while (bytes) {
            size_t n=std::min(bytes,buf.size()*sizeof(float));
            HIP_OK(hipMemcpy(buf.data(),p,n,hipMemcpyDeviceToHost));
            add(buf.data(),n);
            p+=n/sizeof(float); bytes-=n;
        }
    };
    auto layout=committed();
    auto cache=[&](Layout::Rows r) {device(r.row.ptr,r.bytes(0,int(pos)));};
    if (draft_only) {
        int saved_device;
        HIP_OK(hipGetDevice(&saved_device));
        draft->owner.select();
        layout.mtp(cache);
        HIP_OK(hipSetDevice(saved_device));
    } else {
        // GDP before KV, independent of physical partition boundaries.
        add(&pos,sizeof(pos));
        if(profile!=Profile::Off) {
            add(digest_recipe.c_str(),digest_recipe.size()+1);
            const int age=think_phase();
            add(&age,sizeof(age));
        }
        history([&](Span h){device(h.ptr,h.count*sizeof(float));});
        for (auto& stage:stages) {
            stage->select();
            for (auto& b:stage->blocks) Layout::target(b->l,cache);
        }
        auto h=layout.hidden(), out=layout.scores();
        add(h.ptr,h.count*sizeof(float));
        size_t bytes=out.count*sizeof(float);
        if (!Layout::device_scores(device_winner)) add(out.ptr,bytes);
        else if (split) { split->gather(buf.data()); add(buf.data(),bytes); }
        else device(stages[3]->logits,bytes);
    }
    unsigned char digest[32];
    if (::read(op.fd,digest,sizeof(digest))!=sizeof(digest))
        throw std::runtime_error("state digest final failed");
    std::string hex;
    for (unsigned char c:digest) {
        hex+="0123456789abcdef"[c>>4];
        hex+="0123456789abcdef"[c&15];
    }
    return hex;
}
// Lab-only companion to D/J: one hash cannot say where two runs over equal
// IDs part. Block L depends only on blocks <=L, so the origin is no deeper
// than the shallowest differing span (quantized KV and decayed GDP state can
// hide it in between). Empty = no such span. Parts:
//   0/1 GDP history/matrix (lo=hi=0); 2/3 KV/index for positions [lo,hi)
//   (block 44 = MTP); block 45 = previous hidden/scores as 0/1.
// Read-only: proposals, score ownership and the selected device are kept.
std::string part_digest(int block,int part,int lo,int hi) {
    constexpr int mtp=cuts.back(), tail=mtp+1;
    const bool rows=part>=2;
    if (block<0 || block>tail || part<0 || part>3 || (block==mtp && !draft) ||
        (rows ? block==tail || lo<0 || lo>=hi || hi>int(tokens.size()) : block==mtp || lo || hi)) return {};
    std::vector<float> buf(vocab);
    std::string chain; // SHA-256 of the ordered per-chunk SHA-256 values
    auto add=[&](const void* data,size_t bytes) {
        auto one=snapshot::sha(data,bytes);
        if (one.size()!=64) throw std::runtime_error("state part digest failed");
        chain+=one;
    };
    auto device=[&](const float* p,size_t bytes) {
        while (bytes) {
            size_t n=std::min(bytes,buf.size()*sizeof(float));
            HIP_OK(hipMemcpy(buf.data(),p,n,hipMemcpyDeviceToHost));
            add(buf.data(),n);
            p+=n/sizeof(float); bytes-=n;
        }
    };
    int saved_device;
    HIP_OK(hipGetDevice(&saved_device));
    auto layout=committed();
    int index=2;
    auto cache=[&](Layout::Rows r) {if (index++==part) device(r.at(lo),r.bytes(lo,hi));};
    if (block==tail) {
        if (!part) add(layout.hidden().ptr,layout.hidden().count*sizeof(float));
        else if (!Layout::device_scores(device_winner)) add(scores.data(),vocab*sizeof(float));
        else if (split) { split->gather(buf.data()); add(buf.data(),vocab*sizeof(float)); }
        else { stages[3]->select(); device(stages[3]->logits,vocab*sizeof(float)); }
    } else if (block==mtp) {
        draft->owner.select();
        layout.mtp(cache);
    } else {
        int d=0;
        while (block>=cuts[d+1]) ++d;
        stages[d]->select();
        auto& l=stages[d]->blocks[block-cuts[d]]->l;
        if (rows) Layout::target(l,cache);
        else if (part<int(l.states.size())) device(l.states[part].ptr,l.states[part].count*sizeof(float));
    }
    HIP_OK(hipSetDevice(saved_device));
    return chain.empty() ? chain : snapshot::sha(chain.data(),chain.size());
}
void save(bool parking=false) {
    int pos=int(tokens.size());
    if (!pos || (!snapshots.empty() && snapshots.back().pos==pos)) return;
    // The temporary parking tip must not evict the planned rewind point.
    if (!parking && snapshots.size()==6) {
        if (early_anchor && snapshots.front().pos==early_anchor)
            snapshots.erase(snapshots.begin()+1);
        else snapshots.pop_front();
    }
    if (Layout::device_scores(device_winner)) materialize();
    Checkpoint cp{pos,{},scores,{}};
    auto h=committed().hidden();
    if (h.count) cp.hidden.assign(h.ptr,h.ptr+h.count);
    cp.state.resize(committed().words()); // one recycled pinned block per checkpoint
    size_t k=0;
    history([&](Span h) {
        HIP_OK(hipMemcpy(cp.state.data()+k,h.ptr,h.count*4,hipMemcpyDeviceToHost));
        k+=h.count;
    });
    snapshots.emplace_back(std::move(cp));
}
void rewind(int common) {
    discard();
    if (common>0 && common==int(tokens.size())) return;
    while (!snapshots.empty() && snapshots.back().pos>common) snapshots.pop_back();
    Checkpoint* cp=snapshots.empty()?nullptr:&snapshots.back();
    size_t k=0;
    history([&](Span h) {
        if (cp) HIP_OK(hipMemcpy(h.ptr,cp->state.data()+k,h.count*4,hipMemcpyHostToDevice));
        else HIP_OK(hipMemset(h.ptr,0,h.count*4));
        k+=h.count;
    });
    for (auto& stage:stages) { stage->select(); HIP_OK(hipDeviceSynchronize()); }
    device_winner=-1;
    tokens.resize(cp?cp->pos:0);
    if(early_anchor>int(tokens.size())) early_anchor=0;
    committed().reset_copy_index();
    if (cp) {
        std::copy(cp->scores.begin(),cp->scores.end(),scores.begin());
        if (previous) std::copy(cp->hidden.begin(),cp->hidden.end(),previous);
    }
}
