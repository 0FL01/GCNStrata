// c++ -std=c++17 -O2 tests/nemo_semantic_copy.cpp
#include "../src/nemo/runtime/semantic_copy.hpp"
#include <cassert>

int main() {
    enum { inst=11,tool=12,args=13 };
    std::vector<std::string> vocab(1000);
    for (int i=0;i<256;++i) vocab.emplace_back(1,char(i));
    const int indent=int(vocab.size());
    vocab.insert(vocab.end(),{"  ","   ","    ","\\n","\\\"","ab"});
    auto fresh=[&] { return nemo::SemanticCopy(vocab,inst,tool,args); };
    auto copy=fresh();
    using IDs=std::vector<int>;
    auto append=[](IDs& ids,std::string_view text) {
        for (unsigned char c:text) ids.push_back(1000+c);
    };
    auto source=[&](std::string_view text,int end=tool) {
        IDs ids{1}; append(ids,text); ids.push_back(end); return ids;
    };
    auto offer=[&](auto& index,IDs ids,std::string_view output) {
        append(ids,output);
        int next=ids.back(); ids.pop_back();
        int id=ids.back(); ids.pop_back();
        return index.offer(ids,id,next);
    };
    auto ids=source("<content>\n101: def calculate(x):\r\n102:     result = x * 2\n103:     return result\n</content>");
    copy.sync(ids);
    assert(offer(copy,ids,"calculate(x):")==1000+'\n');
    assert(offer(copy,ids,"calculate(x):\n")==indent+1);
    copy.discard();
    assert(offer(copy,ids,"x):\n    result = ")==1000+'x');
    copy.discard();
    ids.push_back(args);
    assert(offer(copy,ids,"calculate(x):")==indent+3);
    assert(offer(copy,ids,"calculate(x):\\n")==indent+1);
    copy.discard();
    assert(offer(copy,ids,"x):\\n    result = ")==1000+'x');
    // Same length donor, same suffix but different continuation.
    auto other=ids;
    *std::find(other.rbegin(),other.rend(),1000+'x')=1000+'y';
    copy.discard();
    assert(offer(copy,other,"x):\\n    result = ")==1000+'y');
    auto cold=fresh();
    assert(offer(cold,other,"x):\\n    result = ")==1000+'y');
    copy.discard();
    auto quoted=source("9: first\n10: abcdefghijkl\"quoted\"",inst);
    quoted.push_back(args);
    assert(offer(copy,quoted,"abcdefghijkl")==indent+4);
    copy.discard();
    // Byte length alone cannot meet the 12-ID gate, even with merged pieces.
    auto short_key=quoted;
    short_key.push_back(indent+5); // ab
    assert(offer(copy,short_key,"cdefghijkl")==-1);
    assert(copy.offer(short_key,args,indent)==-1);
    // Append a new read, then rewind before it. Replaying a different
    // control tail must restore plain vs JSON choice as well as content.
    copy.discard();
    auto extended=quoted;
    auto more=source("5: first\n6: abcdefghijklZ");
    extended.insert(extended.end(),more.begin(),more.end());
    assert(offer(copy,extended,"abcdefghijkl")==1000+'Z');
    copy.discard();
    assert(offer(copy,quoted,"abcdefghijkl")==indent+4);
    for (auto text:{"1: abcdefghijklX", "1: abcdefghijklX\n3: gap", "abcdefghijklX\n2: second",
                   "1: abcdefghijklX\n2: second\n4: boundary"}) {
        auto x=fresh(); auto prefix=source(text);
        assert(offer(x,prefix,"abcdefghijkl")== (std::string_view(text).find("4:")!=std::string_view::npos ? 1000+'X' : -1));
        x.discard();
        assert(offer(x,prefix,"ghijklX\nsecond")==-1);
    }
    copy.discard();
    assert(offer(copy,IDs{1},"abcdefghijkl")==-1);

    // Every eligible continuation in a multi-line byte-token replay,
    // including where the original numbered suffix cannot match.
    auto replay=fresh();
    auto history=source("51: alpha = 7\n52: beta = 5\n53: gamma = alpha + beta");
    std::string answer="alpha = 7\nbeta = 5\ngamma = alpha + beta";
    for (size_t i=12;i<answer.size();++i) {
        assert(offer(replay,history,std::string_view(answer).substr(0,i))==1000+answer[i]);
    }
}
