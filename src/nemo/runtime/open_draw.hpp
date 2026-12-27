#pragma once
// Included inside namespace nemo, after Session::decode. A draw is open while
// only a prefix of the target head has been seen (ColdHead).

// Every reader of target scores other than an open draw needs all of them.
// previous still holds the head input of the last committed token.
inline void Session::whole() {
    if (split && split->partial && device_winner>=0) device_winner=split->project_host(previous);
}

// The provisional ID, or -1 when the ordinary sampler has to run.
inline int Session::guess(double temp,double p,int k,uint64_t seed,double min_p) {
    if (!cold || device_winner<0 || !split->partial || !defers(temp,p,k,min_p)) return -1;
    return cold->draw(reinterpret_cast<top_detail::Best*>(cdf_host),seed,tentative);
}

// Decode a provisional ID and return the exact one. reply(id) runs exactly
// once, on the exact ID, after its draft verdict has been counted.
template<class Reply>
int Session::decode_open(int id,uint64_t seed,Reply reply) {
    const int tentative_before=tentative;
    const bool offered=tentative>=0, hit=offered && tentative==id;
    int exact=-1;
    auto certify=[&] {
        exact=cold->certify(id,seed);
        if (exact<0) exact=sample(1,1,0,seed,ColdHead::min_p); // projects the full vocabulary
        cold->rejected+=exact!=id;
        return exact==id;
    };
    // A short masked fork may destructively choose a branch: hold the
    // committed GDP banks and replay from the prefix on a changed draw.
    // Only the two speculative KV rows are ever overwritten.
    const int pos=int(tokens.size());
    const bool forked=amber && profile==Profile::Off && (sibling>=0 || reseed>=0) && (pos<long_gate || far);
    const bool masked=forked && defer && stages[0]->graft && committed_suffix().masked;
    const bool refill=masked && hit && id>=1000 && !draft_head->foreign && draft_head->inlex[id]
                      && pos+3<ctx && (pos+1<long_gate || far);
    const bool ready=baton.on && pos+2<ctx && (forked ? (hit ? refill : masked) :
        sibling<0 && (hit ? tentative2>=0 : !stages[0]->graft || committed_suffix().masked));
    if (ready) {
        const std::function<bool()> confirm=[&] {
            if (!certify()) return false;
            if (offered) draft->observe(hit);
            reply(id);
            return true;
        };
        if (forked) ++(hit ? hot_primary : id==sibling || id==reseed ? hot_recover : hot_miss);
        if (decode(id,true,-1,-1,&confirm)) return id;
        if (forked) {
            ++redrawn;
            if (offered) draft->observe(tentative_before==exact);
            discard();
            reply(exact);
            decode(exact,true);
            return exact;
        }
        // The wrong token's stage 0 replaced the primary's KV rows at this
        // position. Only a primary that turns out right still needs them.
        if (offered && tentative==exact) restore_primary(exact);
    } else (void)certify();
    observe(exact);
    reply(exact);
    decode(exact,true);
    return exact;
}

// Repeat the primary's stage 0 from the committed banks into its own bank.
// Same kernels and inputs as the first time, so the same bits.
inline void Session::restore_primary(int id) {
    ++cold->repaired;
    auto& stage=*stages[0];
    stage.select();
    for (auto& b:stage.blocks) if (b->gdp) b->gdp->ring_open(b->gdp->committed,b->gdp->spec.at(0));
    auto path=stage.graft ? committed_suffix() : engram::Context{};
    stage.step(&id,int(tokens.size()),1,nullptr,baton.edge(0),true,0,nullptr,stage.graft ? &path : nullptr);
    stage.settle();
}
