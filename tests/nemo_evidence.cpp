// Host only: marks, plans, policy bytes and the arithmetic of the memory edit.
#include <cassert>
#include <functional>
#include <limits>
#include <random>
#include <unistd.h>
#include "../src/nemo/evidence.hpp"
using namespace nemo::evidence;
using Ids=std::vector<int>;
using Raw=std::array<unsigned char,file_bytes>;

template<class F> bool fails(F f) {
    try { f(); } catch(const std::runtime_error&) { return true; }
    return false;
}
struct File {
    char path[36]="/tmp/nemo-evidence-XXXXXX";
    File() { const int fd=mkstemp(path); assert(fd>=0); close(fd); }
    ~File() { unlink(path); }
    template<class T> void write(const T& raw) {
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()),std::streamsize(raw.size()));
        assert(out.flush());
    }
};
static std::string sha(const Raw& r) { return nemo::credit::sha256(r.data(),r.size()); }
template<class T> void put(Raw& raw,size_t at,T v) { std::memcpy(raw.data()+at,&v,sizeof(v)); }

// The two kernels, on the host.
constexpr int cells=512;
using Matrix=std::vector<float>;
static std::vector<Sums> survey(const Matrix& s,const Matrix& a) {
    std::vector<Sums> out(heads);
    for(int h=0;h<heads;++h) for(int i=0;i<cells;++i) {
        const int j=h*cells+i, k=(h+1)%heads*cells+i;
        const double x=s[j], d=x-double(a[j]), n=double(s[k])-double(a[k]);
        out[h].ss+=x*x; out[h].sd+=x*d; out[h].dd+=d*d; out[h].sx+=x*n;
    }
    return out;
}
static Matrix apply(const Matrix& s,const Matrix& a,const std::vector<Blend>& b,bool sham) {
    Matrix out(s.size());
    for(int h=0;h<heads;++h) for(int i=0;i<cells;++i) {
        const int j=h*cells+i, k=(h+sham)%heads*cells+i;
        out[j]=mix(s[j],double(s[k])-double(a[k]),b[h]);
    }
    return out;
}
static double dot(const Matrix& a,const Matrix& b,int h) {
    double z=0;
    for(int i=h*cells;i<(h+1)*cells;++i) z+=double(a[i])*b[i];
    return z;
}
static double angle(const Matrix& a,const Matrix& b,int h) {
    return dot(a,b,h)/std::sqrt(dot(a,a,h)*dot(b,b,h));
}
static bool near(double a,double b,double e=1e-5) { return std::fabs(a-b)<=e*std::max(1.,std::fabs(b)); }

int main() {
    assert(Control::kl({1000,1000},{0,0})==0);
    assert(std::fabs(Control::kl({0,0},{0,2})-std::log(std::cosh(1.)))<1e-12);
    assert(fails([]{Control::kl({0,1},{0});}));
    {
        ReferenceBlock block;
        Contrast c;
        Ids prefix{1,2};
        const Matrix base{1,0,0}, alt{0,0,1};
        assert(!block.check(0,prefix,alt,c) && !block.record(1,prefix,0,base));
        assert(!block.record(0,prefix,-1,base) && !block.record(0,prefix,3,base));
        assert(block.record(0,prefix,0,base));
        assert(!block.record(1,prefix,1,base) && !block.record(1,{1,2,1},1,base));
        assert(!block.record(2,{1,2,0},1,base));
        for(int i=1;i<=64;++i) {
            prefix.push_back((i-1)%3);
            assert(block.record(i,prefix,i%3,base)==(i<64));
        }
        assert(!block.check(64,prefix,alt,c));
        prefix.pop_back();
        assert(block.check(63,prefix,base,c) && c.kl==0 && c.tv==0 && c.different==0);
        assert(!block.check(62,prefix,alt,c));
        prefix[0]=0;
        assert(!block.check(63,prefix,alt,c));
        assert(block.check(0,{1,2},alt,c));
        const double e=std::exp(1.), z=e+2;
        assert(near(c.base,1-std::log(z),1e-14) && near(c.alt,-std::log(z),1e-14));
        assert(near(c.kl,(e-1)/z,1e-14) && near(c.tv,(e-1)/z,1e-14));
        assert(near(c.different,e/z,1e-14)); // middle bin moves despite unchanged mass
        assert(block.check(1,{1,2,0},alt,c) && c.base==c.alt);
        assert(block.record(0,{2},1,{1000,0}));
        assert(!block.check(1,{1,2,0},alt,c));
        assert(block.check(0,{2},{0,1000},c));
        assert(c.base==-1000 && c.alt==0 && c.kl==1000 && c.tv==1 && c.different==1);
    }
    // Marks. IDs as in the vocabulary: 7/8 results, 34 [THINK], 2 EOS.
    const Markers m{34,7,8,3,4,35};
    assert(m.at(2,7)==Mark::Anchor && m.at(8,7)==Mark::None && m.at(8,34)==Mark::Decide);
    assert(m.at(4,34)==Mark::Decide && m.at(8,9)==Mark::None && m.at(2,34)==Mark::None);
    assert(m.barrier(2) && m.barrier(8) && !m.barrier(7) && !m.barrier(34));
    //            0 1    2 3  4  5    6 7 8    9 10   11 12   13 14   15 16
    const Ids ids{1,1100,4,34,35,1101,2,7,1102,8,7,1103,8,34,1104,2,7,1105,8,34};
    assert(m.anchor(ids.data(),13)==7);  // two parallel results, one observation
    assert(m.anchor(ids.data(),19)==16);
    assert(m.anchor(ids.data(),3)==-1);
    const Ids stale{1,2,7,8,34,1100,8,34};
    assert(m.anchor(stale.data(),4)==2 && m.anchor(stale.data(),7)==-1);
    const Ids metered{1,2,7,1100,8,7,1101,8,1102,1103,2,3,1104,4,34};
    assert(m.anchor(metered.data(),14)==2 && m.barrier(4));
    const Ids user{1,2,7,8,34,35,1100,2,3,1104,4,34};
    assert(m.anchor(user.data(),11)==8);
    // The INST after a tool can look just like an ordinary user block.
    // Require that prefill partitioning and replay preserve the correct anchor.
    for (const auto* sample:{&user,&metered}) {
        const int tip=int(sample->size())-1;
        const int expected=sample==&user?8:2;
        for(int chunk:{1,4,64}) {
            Control c({},m);
            c.install({{tip,{{.25,.25,.25,.25},false}}});
            int last=-1;
            Ids prefix;
            for(int i=0;i<=tip;) {
                auto entry=c.entering(prefix,(*sample)[i]);
                if(entry.mark==Mark::Anchor) last=i;
                if(i==tip) assert(last==expected && entry.mark==Mark::Decide && entry.action &&
                                  c.last.rows==tip-expected && c.last.planned);
                int n=m.clip(sample->data(),i,std::min(chunk,tip+1-i));
                prefix.insert(prefix.end(),sample->begin()+i,sample->begin()+i+n);
                i+=n;
            }
        }
    }
    const Ids missing{1,1100,2,3,1101,4,34};
    assert(m.anchor(missing.data(),6)==-1 && !m.ticket(missing.data(),3));
    // Every partition starts a run at each marked row.
    std::mt19937 rng(20261224);
    for(int round=0;round<200;++round) {
        std::vector<int> starts;
        for(int pos=0;pos<int(ids.size());) {
            starts.push_back(pos);
            pos+=m.clip(ids.data(),pos,std::min(int(ids.size())-pos,1+int(rng()%20)));
        }
        for(int row:{7,13,16,19}) assert(std::binary_search(starts.begin(),starts.end(),row));
    }

    // Plans and RAM labels.
    const Action plus{{1,1,1,1},false}, minus{{-1,-1,-1,-1},false}, sham{{1,1,1,1},true}, null{};
    const Plan a{{13,plus},{19,null}}, b{{13,plus},{19,minus}};
    assert(diverge(a,a)==INT_MAX && diverge(a,b)==19 && diverge(a,{})==13 && diverge({},b)==13);
    assert(diverge(a,{{13,plus}})==19 && diverge(a,{{5,plus},{13,plus}})==5);
    assert(valid(a,20) && !valid(a,19) && valid({},1) && !valid({{0,plus}},9) && !valid({{4,plus},{4,plus}},9));
    assert(!valid({{4,{{2.5,0,0,0},false}}},9) && !valid({{4,{{std::nan(""),0,0,0},false}}},9));
    Control c({},m);
    Ids out;
    assert(&c.relabel(ids,out)==&ids);
    c.install(a);
    const Ids first=c.relabel(ids,out);
    assert(first[13]<0 && first[19]<0 && first[13]!=first[19] && first[12]==8 && first[14]==1104);
    assert(c.planned(13)->lambda==plus.lambda && !c.planned(14));
    c.install(b);
    const Ids second=c.relabel(ids,out);
    assert(second[13]==first[13] && second[19]!=first[19] && second[19]<0);
    c.install({{13,sham}});
    assert(c.relabel(ids,out)[13]!=first[13]);
    const Ids prompt(ids.begin(),ids.begin()+13);
    assert(&c.relabel(prompt,out)==&prompt); // the fork point itself is shared
    c.install(a);
    assert(c.relabel(ids,out)==first);

    // A cold prefill, a checkpoint in the second parallel result, and
    // single-token decode must all select the same action before row 13.
    for(int resume:{0,7,9,11,13}) for(int chunk:{1,3,32}) {
        Control replay({},m);
        replay.install(b);
        Ids prefix(ids.begin(),ids.begin()+resume);
        int anchors=0;
        for(int pos=resume;pos<int(ids.size());) {
            const auto entry=replay.entering(prefix,ids[pos]);
            if(entry.mark==Mark::Anchor) ++anchors;
            if(entry.mark==Mark::Decide) {
                assert(pos==13 || pos==19);
                assert(entry.action && *entry.action==(pos==13 ? plus : minus));
                assert(replay.last.row==pos && replay.last.rows==(pos==13 ? 6 : 3));
                assert(replay.last.planned && !replay.last.sham);
            }
            int n=m.clip(ids.data(),pos,std::min(chunk,int(ids.size())-pos));
            prefix.insert(prefix.end(),ids.begin()+pos,ids.begin()+pos+n);
            pos+=n;
        }
        assert(anchors==1+(resume<=7) && replay.applied==2);
    }

    // Policy bytes. The default is the canonical null.
    Raw raw{};
    std::memcpy(raw.data(),"D13EVI03",8); put(raw,8,1.);
    const auto none=load(nullptr,"");
    assert(none.sha==sha(raw) && none.lambda(2,1.3,40000)==0 && !std::signbit(none.lambda(0,0,1)));
    assert(fails([&]{load(nullptr,none.sha);}));
    put(raw,16,0.5); put(raw,16+8*11,-1.); put(raw,8,2.);
    File file; file.write(raw);
    const auto policy=load(file.path,sha(raw));
    assert(policy.w[0][0]==0.5 && policy.w[3][2]==-1 && policy.lambda(0,2,9)==2*std::tanh(0.5));
    assert(policy.lambda(3,2,255)==2*std::tanh(-0.5) && policy.lambda(1,2,255)==0);
    assert(fails([&]{load(file.path,none.sha);}) && fails([&]{load("/nonexistent",sha(raw));}));
    const auto rejected=[&](std::function<void(Raw&)> change) {
        Raw r=raw; change(r); file.write(r);
        const auto own=sha(r);
        return fails([&]{load(file.path,own);});
    };
    const double inf=std::numeric_limits<double>::infinity();
    assert(!rejected([](Raw&){}));
    assert(rejected([](Raw& r){r[7]='2';}) && rejected([&](Raw& r){put(r,96,inf);}));
    for(double v:{0.,-1.,2.5,inf,std::nan("")}) assert(rejected([&](Raw& r){put(r,8,v);}));
    file.write(std::string(file_bytes+1,'x'));
    assert(fails([&]{load(file.path,none.sha);}));

    // Memory that kept part of the past and took new content.
    std::normal_distribution<float> normal;
    Matrix A(heads*cells), S(A.size());
    for(int h=0;h<heads;++h) for(int i=0;i<cells;++i) {
        const int j=h*cells+i;
        A[j]=normal(rng);
        S[j]=A[j]*(0.02f*h)+normal(rng)*(0.1f+0.05f*h);
    }
    S[5]=-0.f;
    const auto sums=survey(S,A);
    std::vector<Blend> mixb(heads);
    const auto run=[&](const Action* action,const Policy& p,Decision& made) {
        for(int d=0;d<stages;++d) decide(d,sums.data(),heads,p,action,mixb.data(),made);
        return apply(S,A,mixb,action && action->sham);
    };
    Decision made;
    made.rows=100;
    for(const Action* action:{&null,(const Action*)nullptr}) {
        const auto same=run(action,none,made);
        assert(!std::memcmp(same.data(),S.data(),S.size()*4)); // bits, not values
        assert(made.turn==(std::array<double,4>{}) && made.novelty[0]>0 && made.novelty[0]<=2);
    }
    const auto more=run(&plus,none,made);
    const auto turn=made.turn[0];
    const auto less=run(&minus,none,made);
    const auto other=run(&sham,none,made);
    assert(turn>0.05 && near(made.turn[0],turn,1e-9)); // same dose
    for(int h=0;h<heads;++h) {
        for(const auto* arm:{&more,&less,&other}) assert(near(dot(*arm,*arm,h),dot(S,S,h))); // no gain
        const double r=angle(S,A,h);
        if(r<=0) {
            assert(near(angle(more,S,h),1) && near(angle(less,S,h),1));
            continue;
        }
        assert(angle(more,A,h)>=0 && angle(more,A,h)<r);
        assert(angle(less,A,h)>r);
        // Projection onto the old head relative to the orthogonal write.
        const auto odds=[](double c){return c/std::sqrt(1-c*c);};
        assert(near(odds(angle(more,A,h)),std::exp(-1.)*odds(r)));
        assert(near(odds(angle(less,A,h)),std::exp(1.)*odds(r)));
        assert(near(angle(other,S,h),angle(more,S,h)));
    }
    // Without a usable direction a head is left alone, never divided by zero.
    double cosine=0;
    assert(blend({},0,1,false,cosine).self==1 && cosine==1);
    assert(blend({4,4,4,0},0,-1,false,cosine).cross==0 && cosine==1); // A=0
    assert(blend({4,2,3,0},0,1,true,cosine).cross==0 && cosine==1);   // empty sham
    // gamma=0: adding 0.25*(S-A) would inject a negative projection.
    assert(blend({1,1,2,0},1,.25,false,cosine).cross==0 && cosine==1);
    std::vector<Sums> bad=sums; bad[3].dd=inf;
    assert(fails([&]{decide(0,bad.data(),heads,none,&plus,mixb.data(),made);}));
}
