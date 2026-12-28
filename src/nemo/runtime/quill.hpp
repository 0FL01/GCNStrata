#pragma once
// Included inside nemo. Session-thread only. A matching suffix must include
// BOTH the reached ID and whichever children of that ID are already bought.
// This pays down prediction work (a real MTP KV append is still mandatory),
// not target work. No copied ID is ever confirmed without the normal draw.
class Quill {
    static constexpr int width=8, bins=1<<17;
    std::vector<int> last;
    int end=0;
    static unsigned key(const int* p) {
        unsigned h=2166136261u;
        for (int i=0;i<width;++i) h=(h^unsigned(p[i]))*16777619u;
        return (h^(h>>16))&(bins-1);
    }
public:
    static constexpr int limit=3;
    using Run=std::array<int,limit>;
    void clear() { end=0; }
    Run extend(const std::vector<int>& ids, int current, Run chain, int n) {
        Run draft{-1,-1,-1};
        const int size=int(ids.size());
        if (current<1000 || n>=limit || size<width) return draft;
        if (!end || end>size) { last.assign(bins,0); end=width; }
        // Publish a row only once its successor exists in this prefix.
        for (;end<size;++end) last[key(ids.data()+end-width)]=end;
        int suffix[width];
        std::copy_n(ids.end()-(width-n-1),width-n-1,suffix);
        suffix[width-n-1]=current;
        std::copy_n(chain.begin(),n,suffix+width-n);
        for (int x:suffix) if (x<1000) return draft;
        int at=last[key(suffix)];
        if (!at || !std::equal(suffix,suffix+width,ids.data()+at-width)) return draft;
        for(int i=0;i<limit-n && at<size && ids[at]>=1000;++i,++at) draft[i]=ids[at];
        return draft;
    }
};
