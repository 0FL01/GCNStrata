#pragma once
// D26 state-test only, after P/K of ONE new row. Reconstruct attention in
// double from the actual support, Q and quantized K. Do not expose target
// values, keys, IDs, expert identities, text or positions in the receipt.
namespace visits {
using namespace dsa_detail;
template<class T> std::vector<T> host(const T* p,size_t n) {
    std::vector<T> data(n);
    HIP_OK(hipMemcpy(data.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));
    return data;
}
std::pair<double,double> mass(const TargetDSA& d,const std::vector<int>& rows,int n,int lo,int hi) {
    const auto query=host(d.q,heads*dim);
    const auto kv=host(d.cache,n*row_slots<true>);
    double sink=0,record=0;
    for(int h=0;h<heads;++h) {
        double logits[top];
        for(int t=0;t<top;++t) {
            const float* k=kv.data()+rows[t]*row_slots<true>;
            const auto* raw=reinterpret_cast<const unsigned char*>(k);
            double dot=0;
            for(int i=0;i<dim;++i) {
                unsigned b=raw[i];
                int exp=(b>>3)&15, mant=b&7;
                const double key=std::ldexp(double(exp ? 8+mant : mant),std::max(exp,1)-10)*k[128+i/128];
                dot+=query[h*dim+i]*(b&128?-key:key);
            }
            logits[t]=dot/16;
        }
        double peak=*std::max_element(logits,logits+top),sum=0,a=0,b=0;
        for(int t=0;t<top;++t) {
            const double w=std::exp(logits[t]-peak);
            sum+=w;
            if(rows[t]<4) a+=w;
            if(lo<=rows[t] && rows[t]<hi) b+=w;
        }
        if(!std::isfinite(sum) || sum<=0) throw std::logic_error("D26 attention");
        sink+=a/sum;record+=b/sum;
    }
    return {sink/heads,record/heads};
}
std::vector<int> support(const int* p,int count,int limit) {
    auto ids=host(p,count);
    std::sort(ids.begin(),ids.end());
    if(ids.front()<0 || ids.back()>=limit || std::adjacent_find(ids.begin(),ids.end())!=ids.end())
        throw std::logic_error("D26 invalid support");
    return ids;
}
int common(const std::vector<int>& a,const std::vector<int>& b) {
    std::vector<int> tmp(a.size());
    return int(std::set_intersection(a.begin(),a.end(),b.begin(),b.end(),tmp.begin())-tmp.begin());
}
// Only following a fresh, linked serial singleton. Route buffers are local
// to the MoE even after the residual has moved on. Measure both potential
// contributions *before* rounding into the residual, including withheld ones.
void edges(Session& s) {
    auto& stage=*s.stages[1];
    if(stage.last_feedback!=int(s.tokens.size())-1 || s.tokens.empty() || s.lead || s.tentative>=0) {
        std::cout<<"STALE"<<std::endl; return;
    }
    stage.select();
    std::vector<double> early(wide),local(wide);
    for(auto& b:stage.blocks) if(b->edge) {
        auto x=host(b->route0,width), y=host(b->moe->routed,width);
        auto& dst=b->idx==19 ? local : early;
        for(int k=0;k<3;++k) for(int j=0;j<width;++j)
            dst[k*width+j]+=double(b->edge->push[k])*(y[j]-x[j]);
    }
    double a=0,b=0,c=0;
    for(int j=0;j<wide;++j) {
        a+=early[j]*early[j]; b+=local[j]*local[j]; c+=early[j]*local[j];
    }
    if(!std::isfinite(a+b+c)) throw std::logic_error("D26 nonfinite edge");
    std::cout<<"GRAM "<<a<<' '<<b<<' '<<c<<std::endl;
}
// All values correspond to the same fixed position, never a speculative lane.
void report(Session& s,int lo,int hi) {
    const int n=int(s.tokens.size());
    auto p=repeat::plan();
    if(!p.active() || n<=top || n>16384 || lo<4 || lo>=hi || hi>n || s.lead || s.tentative>=0)
        throw std::logic_error("D26 witness extent");
    std::cout<<"AUDIT "<<p.name;
    for(auto& stage:s.stages) {
        stage->select();
        for(auto& b:stage->blocks) if(p.covers(b->idx) && b->moe) {
            if(b->last_single!=n-1) throw std::logic_error("D26 expected singleton P");
            auto& first=*stage->blocks[b->idx-cuts[stage->device]];
            auto route=[](const Block& x){return support(x.moe->ids,moe_detail::picks,moe_detail::experts);};
            const auto u=host(first.moe->routed,width),v=host(b->moe->routed,width);
            double uv=0,uu=0,vv=0;
            for(int j=0;j<width;++j) {uv+=u[j]*v[j];uu+=u[j]*u[j];vv+=v[j]*v[j];}
            std::cout<<' '<<b->idx<<':'<<b->visit<<':'<<common(route(first),route(*b))<<':'<<uv/std::sqrt(uu*vv);
            if(b->dsa) {
                auto ids=support(b->dsa->selected,top,n);
                auto prob=mass(*b->dsa,ids,n,lo,hi);
                std::cout<<':'<<common(support(first.dsa->selected,top,n),ids)
                         <<':'<<std::lower_bound(ids.begin(),ids.end(),hi)-std::lower_bound(ids.begin(),ids.end(),lo)
                         <<':'<<prob.first<<':'<<prob.second;
            }
        }
    }
    std::cout<<std::endl;
}
} // namespace visits
