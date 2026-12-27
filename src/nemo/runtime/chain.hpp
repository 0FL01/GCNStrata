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
