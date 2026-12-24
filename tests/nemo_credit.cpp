// Host only: the production policy, loader and choice ownership, driven with the
// run splitting of Stage::adapt over synthetic shortcut rows.
#include <cassert>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <unistd.h>
#include "../src/nemo/credit.hpp"
using namespace nemo::credit;
using Bytes=std::vector<unsigned char>;
using Ids=std::vector<int>;

template<class T> void put(Bytes& raw,size_t at,T value) { std::memcpy(raw.data()+at,&value,sizeof(value)); }
static Bytes fixture() {
    Bytes raw(file_bytes);
    std::memcpy(raw.data(),"D13OPT02",8);
    put(raw,8,0.5f);
    for(int i=16;i<32;++i) raw[i]=(unsigned char)(i*37+11);
    put(raw,32,0.25); put(raw,40,1.5);
    put(raw,48,1.f); put(raw,48+3071*4,-2.f);
    return raw;
}
struct File {
    char path[32]="/tmp/nemo-credit-XXXXXX";
    File() { const int fd=mkstemp(path); assert(fd>=0); close(fd); }
    ~File() { unlink(path); }
    void write(const Bytes& raw) {
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()),std::streamsize(raw.size()));
        assert(out.flush());
    }
};
template<class F> bool fails(F f) {
    try { f(); } catch(const std::runtime_error&) { return true; }
    return false;
}
static std::string sha(const std::string& s) { return sha256(reinterpret_cast<const unsigned char*>(s.data()),s.size()); }

// One history on stage 1. pass() runs rows after the tip without accepting them.
struct Lane {
    Option option;
    int reads=0;
    Ids ids;
    std::vector<int> age{0};
    std::vector<uint64_t> hash; // image binding, then every ID through a row
    explicit Lane(const Policy& p,uint64_t image=0): option(p),hash{image} {}
    static int next_age(int age,int id) { return id==34 ? 1 : age && id!=35 && id!=2 ? age+1 : 0; }
    static uint64_t mix(uint64_t h,int id) { return prf(h,~h,uint64_t(id)); }
    std::vector<float> pass(const Ids& tail) {
        const int pos=int(ids.size()), n=int(tail.size());
        std::vector<uint64_t> h{hash.back()};
        for(int id:tail) h.push_back(mix(h.back(),id));
        std::vector<float> gains;
        int a=age.back();
        option.truncate(pos);
        for(int t=0;t<n;) {
            a=next_age(a,tail[t]);
            const int start=a;
            const bool late=start>64;
            int end=t+1;
            while(end<n) {
                const int next=next_age(a,tail[end]);
                if((next>64)!=late) break;
                a=next; ++end;
            }
            float gain=0;
            if(late) gain=option.gain(pos+t,start,[&](float* x) {
                ++reads;
                std::fill_n(x,inputs,0.f);
                x[0]=float(int(h[t+1]>>56)-128)/64;
            });
            gains.insert(gains.end(),end-t,gain);
            t=end;
        }
        return gains;
    }
    std::vector<float> append(const Ids& tail) {
        auto gains=pass(tail);
        for(int id:tail) {
            age.push_back(next_age(age.back(),id));
            hash.push_back(mix(hash.back(),id));
            ids.push_back(id);
        }
        return gains;
    }
    void rewind(int n) { ids.resize(n); age.resize(n+1); hash.resize(n+1); option.truncate(n); }
};

int main() {
    assert(sha("")=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(sha("abc")=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")==
           "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    assert(sha(std::string(1000000,'a'))=="cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    // Loader: exact size, own pin and every numerical bound.
    File file;
    const Bytes good=fixture();
    const auto pin=sha256(good.data(),good.size());
    file.write(good);
    const Policy policy=load(file.path,pin);
    assert(policy.sha==pin && policy.strength==0.5f && policy.offset==0.25 && policy.limit==1.5);
    assert(policy.v[0]==1 && policy.v[1]==0 && policy.v[3071]==-2);
    for(const std::string& other:{std::string(),std::string(64,'0'),pin.substr(1),pin+"0"})
        assert(fails([&]{load(file.path,other);}));
    assert(fails([&]{load(nullptr,pin);}) && fails([&]{load("/nonexistent/policy",pin);}));
    const auto rejected=[&](std::function<void(Bytes&)> change) {
        Bytes raw=good;
        change(raw);
        file.write(raw);
        const auto own=sha256(raw.data(),raw.size());
        return fails([&]{load(file.path,own);});
    };
    assert(!rejected([](Bytes&){}));
    assert(!rejected([](Bytes& r){put(r,40,32.);}) && !rejected([](Bytes& r){put(r,32,-7.);}));
    const double inf=std::numeric_limits<double>::infinity(), nan=std::numeric_limits<double>::quiet_NaN();
    assert(rejected([](Bytes& r){r.pop_back();}) && rejected([](Bytes& r){r.push_back(0);}) && rejected([](Bytes& r){r.clear();}));
    assert(rejected([](Bytes& r){r[7]='1';}) && rejected([](Bytes& r){r[12]=1;}));
    for(float strength:{0.f,0.25f,1.f,-0.5f,std::nextafter(0.5f,1.f),float(nan)})
        assert(rejected([&](Bytes& r){put(r,8,strength);}));
    for(double offset:{inf,-inf,nan}) assert(rejected([&](Bytes& r){put(r,32,offset);}));
    for(double limit:{0.,-0.,-1.,32.5,inf,nan}) assert(rejected([&](Bytes& r){put(r,40,limit);}));
    for(double value:{inf,nan}) assert(rejected([&](Bytes& r){put(r,48+4*77,float(value));}));
    assert(rejected([](Bytes& r){std::fill(r.begin()+48,r.end(),0);}));

    // Decision arithmetic.
    std::array<float,inputs> x{};
    x[0]=0.5f; x[3071]=0.125f;
    assert(policy.logit(x.data())==0.5);
    x[0]=100; assert(policy.logit(x.data())==1.5);
    x[0]=-100; assert(policy.logit(x.data())==-1.5);
    x[1]=float(nan); assert(fails([&]{policy.logit(x.data());}));
    assert(policy.gain(1)==0.75f && policy.gain(-1)==0.25f);
    assert(draw(0,32)==-1 && draw(~uint64_t(0),-32)==1);
    int positive=0;
    for(int row=64;row<4160;++row) {
        assert(policy.noise(row)==prf(policy.key[0],policy.key[1],uint64_t(row-64)));
        assert(draw(policy.noise(row),0)==policy.uniform(row));
        assert(draw(policy.noise(row),1.5)>=draw(policy.noise(row),-1.5));
        positive+=draw(policy.noise(row),1.5)>0;
    }
    assert(positive>3200 && positive<3500); // 4096*sigmoid(1.5)=3349, sd 25

    // Any partition, with rejected proposals in between, gives one result.
    std::mt19937 rng(20261224);
    const auto random_ids=[&](int n) {
        Ids out(n);
        for(int& id:out) {
            const unsigned r=rng()%600;
            id=r<3 ? 34 : r<5 ? 35 : int(1000+rng()%5000);
        }
        return out;
    };
    const Ids tape=random_ids(20000);
    Lane whole(policy);
    const auto gains=whole.append(tape);
    const Choices made=whole.option.choices;
    assert(made.size()>10 && made.size()*65<=tape.size() && whole.reads==int(made.size()));
    for(const auto& c:made) {
        assert(tape[c.row-64]==34 && gains[c.row]==policy.gain(c.sign));
        assert(c.row==0 || gains[c.row-1]==0);
        assert(c==policy.choose(c.row,[&]{x.fill(0); x[0]=float(int(whole.hash[c.row+1]>>56)-128)/64; return x.data();}()));
    }
    for(size_t i=0;i<tape.size();++i) assert((whole.age[i+1]>64)==(gains[i]!=0));
    const int sizes[]={1,1,1,1,2,17,64,65,256,1000};
    for(int round=0;round<4;++round) {
        Lane lane(policy);
        std::vector<float> got;
        while(lane.ids.size()<tape.size()) {
            const int at=int(lane.ids.size());
            const int n=round ? std::min(int(tape.size())-at,sizes[rng()%10]) : 1;
            if(rng()%3==0) {
                Ids wrong(tape.begin()+at,tape.begin()+at+n);
                wrong.front()=7000;
                (void)lane.pass(wrong);
            }
            const auto part=lane.append(Ids(tape.begin()+at,tape.begin()+at+n));
            got.insert(got.end(),part.begin(),part.end());
        }
        assert(got==gains && lane.option.choices==made);
    }

    // Rewind, including into a steered thought: same suffix, then another one.
    const Ids other=random_ids(3000);
    for(size_t i=0;i<made.size();i+=3) for(int delta:{0,1,2}) {
        const int n=made[i].row+delta; // before the choice, just after it, later
        if(n>int(tape.size())) continue;
        Lane lane(policy);
        lane.append(tape);
        lane.rewind(n);
        assert(lane.option.choices==Choices(made.begin(),made.begin()+before(made,n)));
        const auto rest=lane.append(Ids(tape.begin()+n,tape.end()));
        assert(std::equal(rest.begin(),rest.end(),gains.begin()+n) && lane.option.choices==made);
        lane.rewind(n);
        lane.append(other);
        Ids joined(tape.begin(),tape.begin()+n);
        joined.insert(joined.end(),other.begin(),other.end());
        Lane cold(policy);
        cold.append(joined);
        assert(lane.option.choices==cold.option.choices);
    }

    // A restored prefix needs its choice. Never guess, never fall back to T2.
    size_t inside=0;
    while(inside<made.size() && (size_t(made[inside].row)+2>=tape.size() || gains[made[inside].row+1]==0)) ++inside;
    assert(inside<made.size());
    whole.rewind(made[inside].row+1);
    whole.option.choices.pop_back();
    assert(fails([&]{whole.pass({1000});}));

    // Same IDs under another image binding choose again from their own rows.
    Lane text(policy), image(policy,99);
    text.append(tape); image.append(tape);
    assert(text.option.choices==made && image.option.choices!=made && image.option.choices.size()==made.size());
    text.rewind(0);
    assert(text.option.choices.empty());
    text.hash.front()=99;
    text.append(tape);
    assert(text.option.choices==image.option.choices);
}
