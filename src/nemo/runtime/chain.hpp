#pragma once
// Host order of one verified token over the stages. Stage `first` is already
// queued. A gated successor is queued while its producer still runs; settle
// is the producer's fence and the only point that publishes it to followers.
// Queue at most one stage ahead: issuing a stage costs host time, and a late
// settle would hold back the drafts waiting for the producer's GPU.
template<class Gate,class Issue,class Settle>
void relay_stages(int first,int count,Gate gate,Issue issue,Settle settle) {
    for (int d=first;d+1<count;++d) {
        const bool early=gate(d+1);
        if (early) issue(d+1);
        settle(d);
        if (!early) issue(d+1);
    }
}

// A restart leaves B under the entire last stage + projection, unlike a
// steady B racing A's suffix. Spend one more block only when B reaches S2
// within 45% of a stage of A. Use A's just-fenced S2 as the local clock;
// a bad estimate may cost time but never cancels or skips a launched block.
inline bool restart_room(double start,double end,double arrival) {
    return end>start && arrival-end<=0.45*(end-start);
}
