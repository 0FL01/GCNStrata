#pragma once
namespace feedback {
// Backward edge within ONE position. Pull just the DSA19 write back
// through the linear residual path to the *pre*-mixer shortcut. The MoE
// branch is stateless; don't run GDP, attention or the shared FFN twice.
// This is an additive path calculation, NOT inversion of the network.
struct Edge {
    float pull[3],push[3];
    Edge(Model& model,int idx) {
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
            pull[k]=2/((1+std::exp(-value(19,"attn_write")))*carry);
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
} // namespace feedback
