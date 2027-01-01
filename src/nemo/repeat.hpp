#pragma once
// Private C1 experiments. Read once before any stage is built, never switch
// a graph underneath the caller's tokens, checkpoints, drafts or RAM donors.
namespace nemo::repeat {
enum Rule { identity, delta, matched, projection, feedback, query };
struct Plan {
    const char* name;
    int begin, end, passes;
    Rule rule;
    double first=0;
    bool endpoint=false;
    int after=0; // conditional visits only: age in a committed, tool-armed THINK
    int echo=0; // sign of the DSA response in the routing counterfactual
    // Factorial: early edges (16/17) and the local post-DSA edge (19).
    // Serial arms pay for all three routes even when a write is withheld.
    unsigned writes=3;
    bool pipe=false; // ordinary Pipe3, never deferred forks or Helix
    bool inject(int idx) const {return writes & (idx==19 ? 2u : 1u);}
    bool corrector() const {return rule==feedback || rule==query;}
    bool serial() const {return cross() || after;}
    bool covers(int i) const {return begin<=i && i<end;}
    bool cross() const {return begin==11;}
    bool active() const {return passes>0;}
};
inline const Plan& plan() {
    static const Plan p=[]() -> Plan {
        const auto* key=std::getenv("NEMO_D26");
        if(!key) return {"off",0,0,0,identity};
        for(auto a: {Plan{"t1",16,20,1,identity},Plan{"s1",11,33,1,identity},
                    Plan{"s2",11,33,2,delta},Plan{"s2m",11,33,2,matched},
                    Plan{"a3",16,20,3,delta},Plan{"a3w",16,20,3,projection},
                    Plan{"a3m",16,20,3,matched},Plan{"a2m",16,20,2,matched},
                    Plan{"a3q",16,20,3,matched,.75},Plan{"s2q",11,33,2,matched,.75},
                    Plan{"s2b",11,33,2,matched,.75,true},Plan{"a3b",16,20,3,matched,.75,true},
                    Plan{"a3t",16,20,3,matched,0,false,256},Plan{"a2t",16,20,2,matched,0,false,256},
                    Plan{"a3u",16,20,3,matched,0,false,500000},
                    Plan{"r1t",16,20,1,feedback,0,false,256,1},Plan{"r1u",16,20,1,feedback,0,false,256,0},
                    Plan{"r1d",16,20,1,feedback,0,false,256,-1},
                    Plan{"r1l",16,20,1,feedback,0,false,256,1,2},Plan{"r1e",16,20,1,feedback,0,false,256,1,1},
                    Plan{"r1p",16,20,1,feedback,0,false,256,1,3,true},
                    Plan{"r1c",16,20,1,feedback,0,false,256,1,2,true},
                    Plan{"r1b",16,20,1,feedback,0,false,256,1,1,true},
                    Plan{"q1t",16,20,1,query,0,false,256,1},Plan{"q1u",16,20,1,query,0,false,256,0},
                    Plan{"q1d",16,20,1,query,0,false,256,-1}})
            if(a.name==std::string_view(key)) return a;
        throw std::runtime_error("unknown D26 graph");
    }();
    return p;
}
struct Gains {float keep[3],write[3];};
// Compute from the mapped F32 logits, not the file name or a donor model.
// A visit with fraction f keeps R^f. For frozen u the output coefficient
// w_i*S_i is partitioned as a telescoping geometric sum across visits.
inline Gains gains(Model& model,int idx,bool ffn,int visit) {
    const auto& p=plan();
    const double weight=p.first ? (visit ? (1-p.first)/(p.passes-1) : p.first) : 1./p.passes;
    Gains out{};
    for(int lane=0;lane<3;++lane) {
        double product=1,suffix=1,rho=0,w=0;
        for(int i=p.begin;i<p.end;++i) {
            auto spec=architecture::graph.blocks[i];
            for(int j=0;j<2;++j) {
                const bool dense=spec.mixer==architecture::Mixer::Dense;
                if(j ? !dense&&!spec.moe : dense) continue;
                const auto base="blk."+std::to_string(i)+(j?".ffn_":".attn_");
                auto value=[&](const char* key) {
                    return double(static_cast<const float*>(model.data(base+key))[lane]);
                };
                const double r=1-.1/(1+std::exp(value("retain.weight")));
                product*=r;
                if(i==idx && j==int(ffn)) {
                    rho=r; w=2/(1+std::exp(-value("write.weight")));
                } else if(rho) suffix*=r;
            }
        }
        if(!(rho>0 && product>0 && product<=1 && std::isfinite(w))) throw std::logic_error("D26 gates");
        // For long spans, a small step can still dominate the final sum.
        // Bound its weight in the frozen-response basis instead. The direct
        // transmission through the *later* visits is 1-(1-R)*later. Solve
        // R^share for this visit per stream before applying the same rule.
        double share=weight;
        if(p.endpoint && product!=1) {
            const double later=(p.passes-visit-1)*(1-p.first)/(p.passes-1);
            share=std::log1p(-weight*(1-product)/(1-later*(1-product)))/std::log(product);
            if(!(share>0 && share<1)) throw std::logic_error("D26 schedule");
        }
        const double z=product==1 ? share : -std::expm1(share*std::log(product))/(1-product);
        out.keep[lane]=p.rule==projection ? rho : std::pow(rho,share);
        out.write[lane]=p.rule==projection ? w*share : w*std::pow(suffix,1-share)*z;
    }
    return out;
}
__global__ void apply(float* r,const float* u,Gains g) {
    const int i=blockIdx.x*256+threadIdx.x;
    r+=blockIdx.y*wide;
    for(int k=0;k<3;++k) {
        float& x=r[k*width+i];
        x=fmaf(x,g.keep[k],u[blockIdx.y*width+i]*g.write[k]);
    }
}

// Backward edge within ONE position. Pull just the DSA19 write back
// through the linear residual path to the *pre*-mixer shortcut. The MoE
// branch is stateless; don't run GDP, attention or the shared FFN twice.
// This is an additive path calculation, NOT inversion of the network.
struct Edge {
    float pull[3],push[3];
    Edge(Model& model,int idx,int sign) {
        for(int k=0;k<3;++k) {
            double carry=1,tail=1;
            auto value=[&](int i,const std::string& key) {
                const auto name="blk."+std::to_string(i)+"."+key+".weight";
                return double(static_cast<const float*>(model.data(name))[k]);
            };
            for(int i=idx;i<=19;++i) {
                const double a=1-.1/(1+std::exp(value(i,"attn_retain")));
                const double b=i==18 ? 1 : 1-.1/(1+std::exp(value(i,"ffn_retain")));
                carry*=a*(i==19 ? 1 : b);
                if(i!=idx) tail*=a*b;
            }
            pull[k]=sign*2/((1+std::exp(-value(19,"attn_write")))*carry);
            push[k]=tail/(1+std::exp(-value(idx,"ffn_write"))); // half replacement
        }
    }
};
__global__ void feedback_input(float* saved,const float* signal,Edge e) {
    int i=blockIdx.x*256+threadIdx.x;
    for(int k=0;k<3;++k) {
        auto& x=saved[blockIdx.y*wide+k*width+i];
        x=fmaf(e.pull[k],signal[blockIdx.y*width+i],x);
    }
}
__global__ void correct(float* r,const float* current,const float* old,Edge e) {
    int i=blockIdx.x*256+threadIdx.x;
    int j=blockIdx.y*width+i;
    for(int k=0;k<3;++k) {
        auto& x=r[blockIdx.y*wide+k*width+i];
        x=fmaf(e.push[k],current[j]-old[j],x);
    }
}
// An explicit trapezoid on the response only. Do not retain twice.
__global__ void midpoint(float* y,const float* second,int sign) {
    const int j=blockIdx.x*256+threadIdx.x;
    y[j]=fmaf(.5f*sign,second[j]-y[j],y[j]);
}
} // namespace nemo::repeat
