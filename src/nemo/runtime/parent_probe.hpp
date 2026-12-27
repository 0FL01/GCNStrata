#pragma once
// Research only. A record is made at the instant MTP could use the true
// parent residual. It is labelled on the exact reply, *not* on guess().
// Keep at most B and C; never log a C behind a rejected B.
struct ParentProbe {
    enum { Off, Pair, Record };
    struct Frame {
        char kind=0;
        int at=-1, first=-1, second=-1;
        float gap=0, signal[4]={};
        bool full=false;
    };
    Frame primary,child,current;
    cold_draw::Interval label;
    const QBlock* output=nullptr;
    const QBlock* embeddings=nullptr;
    int mode=Off;
    bool active=false;
    void open(Model& model) {
        const char* request=state_test ? std::getenv("D19_S0") : nullptr;
        if (!request) return;
        if (!std::strcmp(request,"record")) mode=Record;
        else if (!std::strcmp(request,"pair")) mode=Pair;
        else throw std::runtime_error("unknown parent probe");
        output=static_cast<const QBlock*>(model.data("output.weight"));
        embeddings=static_cast<const QBlock*>(model.data("token_embd.weight"));
    }
    void start(int at,int proposal,bool filtered) {
        active=filtered && mode!=Off;
        current=Frame{};
        if (!active || proposal<0 || !primary.kind || mode!=Record) return;
        if (primary.at!=at || primary.first!=proposal) throw std::runtime_error("parent probe lost proposal");
        current=primary;
        label={}; label.id[0]=current.first; label.id[1]=current.second;
        cold_draw::measure=&label;
    }
    void close(int id,uint64_t seed) {
        cold_draw::measure=nullptr;
        active=false;
        if (!current.kind) return;
        // This is a retrospective instrument. The next uniform does not
        // reach a live draft unless the serving side provides a future hint.
        const double u=sampling_detail::uniform(seed);
        for (int k=0;k<2;++k) if (label.lo[k]>=0) {
            if (label.inside(k,u)!=(id==label.id[k]))
                throw std::runtime_error("parent probe CDF drift");
        }
        // Columns: position, B=restart fresh / C=restart chain / S=steady
        // chain, full, gap, embedding, streams 0..2, actual rank or outside,
        // lo/hi for the two exact target CDF intervals (-1 unavailable), u.
        const Frame& w=current;
        std::fprintf(stderr,"S0 %d %c %d %.9g %.9g %.9g %.9g %.9g %d %.17g %.17g %.17g %.17g %.17g\n",
            w.at,w.kind,int(w.full),w.gap,w.signal[0],w.signal[1],w.signal[2],w.signal[3],
            id==w.first ? 1 : id==w.second ? 2 : 0,label.lo[0],label.hi[0],label.lo[1],label.hi[1],u);
    }
    // CPU-only shadow on the two selected output rows, not another head.
    // Difference is runner - winner; RMS is per stream, including raw embedding.
    Frame score(char kind,int at,int token,int winner,const DraftHead& head,const float* edge) const {
        if (mode!=Record) return {};
        Frame f;
        f.kind=kind; f.at=at; f.first=winner; f.second=head.runner; f.gap=head.gap;
        f.full=(head.restart && !head.masked_pick) || head.foreign>0;
        if (!head.pair || f.first<0 || f.second<0 || f.first>=vocab || f.second>=vocab ||
            f.first==f.second || !(f.gap>=0)) throw std::runtime_error("invalid parent candidates");
        static_assert(wide==3*width && width%32==0);
        constexpr int blocks=width/32;
        const auto* a=output+winner*blocks;
        const auto* b=output+head.runner*blocks;
        const auto* e=embeddings+token*blocks;
        double dot[4]={}, norm[4]={};
        for (int j=0;j<blocks;++j) {
            float da=__half2float(a[j].d),db=__half2float(b[j].d),de=__half2float(e[j].d);
            for (int k=0;k<32;++k) {
                int p=32*j+k;
                const float w=db*b[j].q[k]-da*a[j].q[k];
                float x[]={de*e[j].q[k],edge[p],edge[p+width],edge[p+2*width]};
                for (int l=0;l<4;++l) {
                    dot[l]+=w*x[l]; norm[l]+=x[l]*x[l];
                }
            }
        }
        for (int l=0;l<4;++l) f.signal[l]=float(dot[l]/std::sqrt(norm[l]/width+1.e-6));
        return f;
    }
};
