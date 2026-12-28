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
    return cold->draw(reinterpret_cast<top_detail::Best*>(cdf_host),seed,tentative);
}

// Decode a provisional ID and return the exact one. reply(id) runs exactly
// once, on the exact ID, after its draft verdict has been counted.
template<class Reply>
int Session::decode_open(int id,uint64_t seed,Reply reply) {
    if (helix_ready(id)) return helix_open(id,seed,reply);
    const bool leaving=helix && helix->live;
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
    const bool forked=profile==Profile::Off && (sibling>=0 || reseed>=0) && pos<long_gate;
    const bool masked=forked && defer && stages[0]->graft && committed_suffix().masked;
    const bool refill=masked && hit && id>=1000 && !draft_head->foreign && draft_head->inlex[id]
                      && pos+3<ctx && pos+1<long_gate;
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
        if (leaving) {
            // helix_land dropped all lanes before trying this miss. Count
            // the offer against the *certified* ID, never resurrect a lane.
            if (offered) draft->observe(tentative_before==exact);
            reply(exact);
            decode(exact,true);
            return exact;
        }
        if (forked) {
            ++redrawn;
            if (offered) draft->observe(tentative_before==exact);
            discard_proposals();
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

// Helix takes masked text drawn under the .005 policy. Its lanes never read
// Engram rows, and its drafts always use the lexical half. The target may be
// any text token: the certificate covers the whole vocabulary. Leave
// only when tokens outside that half are common, not on a single symbol.
inline bool Session::helix_ready(int id) {
    if (!helix || !defer || id<Helix::first_text) return false;
    const int pos=int(tokens.size());
    {
        // Bounded suffix only, reconstructed after rewind or RAM restore.
        const int n=std::min(pos,int(DraftHead::window));
        int other=0;
        for (int i=pos-n;i<pos;++i) other+=!draft_head->inlex[tokens[i]];
        if (other*4>n) return false;
    }
    if (pos<2 || pos+4>=ctx) return false;
    return committed_suffix().masked;
}

// The ordinary sampler already drew this ID from all scores, either because
// the last head was a full projection or because a hot tile was crowded.
inline bool Session::helix_resume(int id) { return helix_ready(id); }

// decode_open for the Helix pipeline. The provisional ID is one more
// speculative lane; the certificate renames its banks or drops them all.
// drawn: the ID is exact and there is no certificate to wait for.
template<class Reply>
int Session::helix_open(int id,uint64_t seed,Reply reply,bool drawn) {
    auto& h=*helix;
    const auto start=Helix::Clock::now();
    const int pos=int(tokens.size());
    const auto prefix=committed_suffix();
    const int before=tentative;
    const bool entering=!h.live;
    if (entering) {
        resolve(pos,false,false); // ordinary Pipe3 lanes end here
        h.begin(pos);
    }
    auto choice=h.choose(id,pos,prefix,previous);
    auto surface=[&] { if (h.failed) helix_land(); }; // throws the first worker error
    surface();
    const int proposed=entering ? before : choice.proposed;
    int exact=id;
    if (!drawn) {
        exact=cold->certify(id,seed);
        if (exact<0) exact=sample(1,1,0,seed,ColdHead::min_p); // projects the full vocabulary
    } else ++h.entries;
    if (exact!=id) {
        ++cold->rejected;
        ++h.rejected;
        if (!helix_ready(exact)) {
            helix_land();
            if (proposed>=0) draft->observe(proposed==exact);
            reply(exact);
            decode(exact,true);
            return exact;
        }
        // Same committed prefix, same hidden row: replace the lane in place.
        choice=h.choose(exact,pos,prefix,previous);
        surface();
    }
    h.certify();
    h.tally(exact,pos,proposed,choice.side);
    if (proposed>=0) draft->observe(proposed==exact);
    reply(exact);
    if (!h.approach(choice.hit)) surface();
    const bool early=h.listen();
    // Lend temporarily swaps this lane event with the ordinary Baton
    // event. The launch deadline is the original S3 publication.
    const auto final_edge=h.landed[h.current->slot][3];
    const std::function<void()> idle=[&,final_edge] { h.scout(upcoming,final_edge); };
    // Queue the head on this lane instead of the single Pipe3 row. The baton
    // belongs to this thread, and no other lane uses the slot of current.
    const int slot=h.current->slot;
    const float* hidden=h.edge(slot,3);
    int winner=-1;
    {
        struct Lend {
            hipEvent_t &a,&b;
            Lend(hipEvent_t& x,hipEvent_t& y): a(x),b(y) { std::swap(a,b); }
            ~Lend() { std::swap(a,b); }
        } lend(baton.landed[3],h.landed[slot][3]);
        winner=cold->project(hidden,reinterpret_cast<top_detail::Best*>(cdf_host),baton,early ? &idle : nullptr);
        baton.settle(3);
    }
    if (winner<0) winner=split->project_host(hidden); // special value: S3 has landed
    std::copy_n(hidden,width,previous+width);
    commit(&exact,1,winner);
    surface();
    tentative=h.proposal(choice.hit); // cold->draw guards a primary outside the fast rows
    observed=false;
    h.account(choice,std::chrono::duration<double,std::milli>(Helix::Clock::now()-start).count());
    return exact;
}
