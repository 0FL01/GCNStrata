// c++ -std=c++17 -O2 tests/nemo_cascade.cpp
#include "../src/nemo/runtime/cascade.hpp"
#include <cassert>

int main() {
    using C=nemo::Cascade;
    C predictor;
    std::vector<std::string> vocab(1000);
    for (int i=0;i<128;++i) vocab.emplace_back(1,char(i));
    predictor.init(vocab);
    auto ask=[&](std::string prefix) {
        std::vector<int> ids;
        for (char c:prefix) ids.push_back(c=='|' ? 1 : 1000+c);
        int drawn=ids.back(); ids.pop_back();
        return predictor.predict(C::Window(ids,drawn),vocab);
    };
    auto expect=[&](std::string prefix,char next,C::Rule rule) {
        auto p=ask(prefix);
        if (p.id!=1000+next || p.rule!=rule) std::cerr<<prefix<<" -> "<<p.id<<" rule="<<p.rule<<"\n";
        assert(p.id==1000+next && p.rule==rule);
    };
    expect("\n1. hello\n2. next\n3. last line\n",'4',C::Ordinal);
    assert(!ask("\n1. hello\n2. next\n4. last line\n").rule);
    expect("1. 2. 3. ",'4',C::Ordinal);
    assert(!ask("C..B..A..").rule); // no predecessor of A
    expect("g;f;e;",'d',C::Ordinal);
    expect("a() -> a; b() -> ",'b',C::Binding);
    expect("x = x + x; y = y + ",'y',C::Binding);
    expect(".:;!%.:;!~.:;!@.:;",'!',C::Consensus);
    expect("abcdefg? abcdefg",'?',C::Run);
    assert(!ask("abcdefg? abcdefg! abcdefg").rule);
    assert(!ask("abcdefg?|abcdefg").rule);
    assert(!ask("abcdefg?"+std::string(4096,'.')+"abcdefg").rule);
    assert(!ask("a; b; 3; ").rule);
    assert(!ask("a").rule);
    // Counterfactuals are local to the same parent; unoffered descendants
    // and missing receipts do not enter the denominator.
    predictor.resolve({C::Run,-1,0},1002,1002);
    for (int actual:{1001,1002,1003}) predictor.resolve({C::Run,1001,0},1002,actual);
    predictor.resolve({C::Run,1002,1},1002,1002);
    assert(predictor.by_level[0].n==3 && predictor.by_level[1].both==1);
    auto s=predictor.by_rule[C::Run];
    assert(s.n==4 && s.agree==1 && s.win==1 && s.loss==1);
}
