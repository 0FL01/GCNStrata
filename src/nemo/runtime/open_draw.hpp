#pragma once
// Included inside namespace nemo, after Session::decode. A draw is open while
// only the hot half of the target head has been seen (ColdHead).

// Every reader of target scores other than an open draw needs all of them.
// previous still holds the head input of the last committed token.
inline void Session::whole() {
    if (split && split->partial && device_winner>=0) device_winner=split->project_host(previous);
}

// The provisional ID, or -1 when the ordinary sampler has to run.
inline int Session::guess(double temp,double p,int k,uint64_t seed,double min_p) {
    if (!cold || device_winner<0 || !split->partial || !defers(temp,p,k,min_p)) return -1;
    return cold->draw(reinterpret_cast<top_detail::Best*>(cdf_host),seed);
}

// Decode a provisional ID and return the exact one. reply(id) runs exactly
// once, on the exact ID, after its draft verdict has been counted.
template<class Reply>
int Session::decode_open(int id,uint64_t seed,Reply reply) {
    const bool offered=tentative>=0, hit=offered && tentative==id;
    int exact=-1;
    auto certify=[&] {
        exact=cold->certify(id,seed);
        if (exact<0) exact=sample(1,1,0,seed,ColdHead::min_p); // projects the full vocabulary
        cold->rejected+=exact!=id;
        return exact==id;
    };
    // Provisional work must be reversible. A sibling owns extra stage-0 rows,
    // and an unmasked Engram restart orders disk reads behind the token.
    const bool ready=baton.on && sibling<0 && int(tokens.size())+2<ctx &&
        (hit ? tentative2>=0 : !stages[0]->graft || committed_suffix().masked);
    if (ready) {
        const std::function<bool()> confirm=[&] {
            if (!certify()) return false;
            if (offered) draft->observe(hit);
            reply(id);
            return true;
        };
        if (decode(id,true,-1,-1,&confirm)) return id;
        // The wrong token's stage 0 replaced the primary's KV rows at this
        // position. Only a primary that turns out right still needs them.
        if (offered && tentative==exact) {
            restore_primary(exact);
            if (late.cut) restore_follower(exact);
        }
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

// The same for its descendant, when the wrong ID had already called it off.
// Both proposals, and with them every later verdict, stay those of D18.
inline void Session::restore_follower(int parent) {
    ++late.redone;
    late.cut=false;
    auto& stage=*stages[0];
    stage.select();
    for (auto& b:stage.blocks) if (b->gdp) b->gdp->ring_open(b->gdp->spec.at(0),b->gdp->spec.at(1));
    const int id=tentative2, pos=int(tokens.size())+1;
    auto path=committed_suffix();
    stage.graft->push(path,parent);
    stage.step(&id,pos,1,nullptr,slot_edge(0,pos),true,0,nullptr,&path);
    stage.settle();
}
