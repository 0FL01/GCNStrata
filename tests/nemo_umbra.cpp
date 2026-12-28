#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <poll.h>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include "../src/nemo/runtime/umbra.hpp"
#include "../src/nemo/command_input.hpp"

// Host half of Eclipse. Synthetic edges and logits, no model and no GPU.
struct Best { float score; int id; };
const double level=std::log(.005);
const char first[]="S 1.0 1.0 0 77 0.005\n", half[]="S 1 1 0 ", rest[]="78 0.005\nQ\n";
const char want_first[]="S 1.0 1.0 0 77 0.005", want_second[]="S 1 1 0 78 0.005", want_last[]="Q";

// A map which is linear in the current input and the previous output.
void bridge() {
    constexpr size_t n=64;
    nemo::umbra::Bridge b(n);
    std::mt19937 rng(19);
    std::normal_distribution<float> noise;
    std::vector<float> x(n), y(n), last(n), out(n);
    auto next=[&] {
        for (size_t i=0; i < n; ++i) {
            x[i]=3+noise(rng);
            y[i]=.5f*float(i%7)+1.5f*x[i]-.4f*last[i];
        }
    };
    int pos=100;
    for (; pos < 160; ++pos) {
        b.aim(pos);
        // Not before enough verified pairs, and only for the aimed position.
        next();
        const bool ready=b.apply(pos,x.data(),out.data());
        assert(ready==(pos > 100+nemo::umbra::Bridge::warm));
        assert(!b.apply(pos+1,x.data(),out.data()));
        if (pos > 150) for (size_t i=0; i < n; ++i) assert(std::fabs(out[i]-y[i]) < .25f);
        b.observe(pos,x.data(),y.data());
        last=y;
    }
    // A gap: no map across it, and the next consecutive token recovers.
    next();
    b.observe(pos+5,x.data(),y.data());
    last=y;
    b.aim(pos+5);
    assert(!b.apply(pos+5,x.data(),out.data()));
    b.aim(pos+6);
    next();
    assert(b.apply(pos+6,x.data(),out.data()));
    x[3]=std::nanf(want_last);
    assert(!b.apply(pos+6,x.data(),out.data()));
    x[3]=0;
    b.clear();
    assert(!b.apply(pos+6,x.data(),out.data()));
    b.aim(pos+6);
    assert(!b.apply(pos+6,x.data(),out.data()));
}

void proposals() {
    std::mt19937 rng(23);
    for (int test=0; test < 300; ++test) {
        std::vector<Best> a;
        std::vector<float> dense(400,-60.f);
        for (int i=0; i < 1+test%40; ++i) {
            const float s=float(rng()%4000)/1000;
            a.push_back(Best{s,i*7});
            dense[i*7]=s;
        }
        const int n=int(a.size());
        // One seed, one distribution: the coupled pick is the target's draw.
        const uint64_t seed=rng();
        auto copy=a;
        std::shuffle(copy.begin(),copy.end(),rng);
        assert(nemo::umbra::pick(copy.data(),n,true,seed)==nemo::sample_cpu(dense,1,1,0,seed,.005));
        assert(nemo::umbra::pick(copy.data(),n,false,seed)==
               int(std::max_element(dense.begin(),dense.end())-dense.begin()));
        // Blending equal sides only shifts all scores.
        std::vector<Best> out(2*n);
        auto shifted=a;
        for (auto& v:shifted) v.score+=9;
        const int m=nemo::umbra::blend(a.data(),n,shifted.data(),n,out.data(),2*n,level);
        assert(m==n);
        for (int i=0; i < n; ++i) {
            assert(out[i].id==a[i].id);
            assert(std::fabs((out[i].score-out[0].score)-(a[i].score-a[0].score)) < 1e-4f);
        }
    }
    // Agreement beats either private favourite. IDs stay unique.
    const Best l[]={Best{2,5},Best{1.8f,9}}, r[]={Best{2,4},Best{1.8f,9}};
    Best out[4];
    const int n=nemo::umbra::blend(l,2,r,2,out,4,level);
    assert(n > 0 && nemo::umbra::pick(out,n,false,0)==9);
    for (int i=1; i < n; ++i) assert(out[i-1].id < out[i].id);
    assert(nemo::umbra::blend(l,2,r,2,out,3,level)==-1);
    assert(nemo::umbra::blend(l,0,r,2,out,4,level)==-1);
    assert(nemo::umbra::pick(out,0,true,1)==-1);
}

// peek() never consumes, never blocks and survives a split command.
void input() {
    int fd[2];
    assert(!::pipe(fd));
    auto send=[&](const char* s) {
        const auto size=std::strlen(s);
        assert(::write(fd[1],s,size)==ssize_t(size));
    };
    CommandInput in(fd[0]);
    std::string s;
    auto idle=[] {};
    assert(!in.peek(s));
    send(first);
    assert(in.peek(s) && s==want_first);
    assert(in.peek(s) && s==want_first);
    assert(in.line(s,idle) && s==want_first);
    assert(!in.peek(s));
    send(half);
    assert(!in.peek(s) && !in.peek(s));
    send(rest);
    assert(in.peek(s) && s==want_second);
    assert(in.line(s,idle) && s==want_second);
    assert(in.peek(s) && s==want_last);
    ::close(fd[1]);
    assert(in.line(s,idle) && s==want_last);
    assert(!in.peek(s) && !in.line(s,idle));
    ::close(fd[0]);
}

int main() {
    bridge();
    proposals();
    input();
}
