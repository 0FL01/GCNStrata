#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>
#include "../cold_draw.hpp"

// Host half of Eclipse (eclipse.hpp). Proposals only: nothing here can reach
// a target pass, a committed bank or the sampler.
namespace nemo::umbra {

// Predict the residual that leaves stage 2 from the one that leaves stage 0.
// Per channel, y(t) ~ a*x(t) + b*y(t-1) + c, fitted online on verified tokens
// only. Both edges are already in host memory. y(t-1) carries the context
// which the skipped stages would have added again.
// observe() and aim() belong to one thread; apply() may run on another.
class Bridge {
    const size_t n;
    std::vector<float> mx,mp,my,xx,xp,pp,xy,py,last,gain,base;
    int seen=0, at=-1, target=-1;
    std::mutex lock;
    void learn(const float* x,const float* y) {
        seen=std::min(seen+1,int(window));
        const float w=1.f/float(seen), k=1.f-w;
        const float* p=last.data();
        for (size_t i=0; i < n; ++i) {
            const float dx=x[i]-mx[i], dp=p[i]-mp[i], dy=y[i]-my[i];
            mx[i]+=w*dx; mp[i]+=w*dp; my[i]+=w*dy;
            xx[i]=k*(xx[i]+w*dx*dx);
            xp[i]=k*(xp[i]+w*dx*dp);
            pp[i]=k*(pp[i]+w*dp*dp);
            xy[i]=k*(xy[i]+w*dx*dy);
            py[i]=k*(py[i]+w*dp*dy);
        }
    }
public:
    static constexpr int warm=32, window=128;
    explicit Bridge(size_t count): n(count),mx(n),mp(n),my(n),xx(n),xp(n),pp(n),xy(n),py(n),
        last(n),gain(n),base(n) {}
    // All workers idle. At seen==0 the online moments start with unit
    // update weight; clear old values as well, even after a failed stream.
    void clear() {
        seen=0; at=target=-1;
        for (auto v:{&mx,&mp,&my,&xx,&xp,&pp,&xy,&py,&last,&gain,&base})
            std::fill(v->begin(),v->end(),0.f);
    }
    // Edges of the verified token at pos. A gap only costs that sample.
    void observe(int pos,const float* x,const float* y) {
        if (at > -1 && at+1==pos) learn(x,y);
        std::copy_n(y,n,last.data());
        at=pos;
    }
    // Fix the map for pos. Its own stage-0 edge does not exist yet.
    void aim(int pos) {
        std::lock_guard<std::mutex> g(lock);
        target=-1;
        if (seen < warm || at+1!=pos) return;
        for (size_t i=0; i < n; ++i) {
            // The ridge bounds the determinant away from zero.
            const float u=xx[i]*1.01f+1e-6f, v=pp[i]*1.01f+1e-6f;
            const float det=u*v-xp[i]*xp[i];
            const float a=(xy[i]*v-py[i]*xp[i])/det, b=(py[i]*u-xy[i]*xp[i])/det;
            gain[i]=a;
            base[i]=my[i]-a*mx[i]+b*(last[i]-mp[i]);
        }
        target=pos;
    }
    bool apply(int pos,const float* x,float* out) {
        std::lock_guard<std::mutex> g(lock);
        if (target!=pos) return false;
        bool finite=true;
        for (size_t i=0; i < n; ++i) {
            const float v=base[i]+gain[i]*x[i];
            out[i]=v;
            finite=finite && std::fabs(v) < 1e8f; // false for NaN
        }
        return finite;
    }
};

// Even product of two filtered distributions, filtered again. A token seen
// by one side only takes a value just under the other side's cutoff.
template<class Best>
int blend(const Best* a,int na,const Best* b,int nb,Best* out,int capacity,double level) {
    if (na < 1 || nb < 1 || na+nb > capacity) return -1;
    auto norm=[](const Best* v,int n,double& low) {
        double top=v[0].score, mass=0;
        for (int i=1; i < n; ++i) top=std::max(top,double(v[i].score));
        low=top;
        for (int i=0; i < n; ++i) {
            mass+=std::exp(double(v[i].score)-top);
            low=std::min(low,double(v[i].score));
        }
        const double total=top+std::log(mass);
        low-=total+1;
        return total;
    };
    double la=0, lb=0;
    const double za=norm(a,na,la), zb=norm(b,nb,lb);
    for (int i=0; i < na; ++i) out[i]=Best{float((a[i].score-za+lb)/2),a[i].id};
    for (int i=0; i < nb; ++i) out[na+i]=Best{float((b[i].score-zb+la)/2),b[i].id};
    std::sort(out,out+na+nb,[](const Best& x,const Best& y) { return x.id < y.id; });
    int n=0;
    for (int i=0; i < na+nb; ++i) {
        // Each side holds an ID once, so a pair is exactly one from each.
        if (n && out[n-1].id==out[i].id) out[n-1].score+=out[i].score-float((la+lb)/2);
        else out[n++]=out[i];
    }
    float top=out[0].score;
    for (int i=1; i < n; ++i) top=std::max(top,out[i].score);
    int kept=0;
    for (int i=0; i < n; ++i) if (!(double(out[i].score)-top < level)) out[kept++]=out[i];
    return kept;
}

// With the seed of that draw, the same ranked CDF as the target. Else greedy.
template<class Best>
int pick(Best* items,int n,bool known,uint64_t seed) {
    if (n < 1) return -1;
    if (known) return cold_draw::draw(items,n,seed);
    int top=0;
    for (int i=1; i < n; ++i)
        if (items[i].score > items[top].score ||
            (items[i].score==items[top].score && items[i].id < items[top].id)) top=i;
    return items[top].id;
}
} // namespace nemo::umbra
