#pragma once
#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nemo {
// Lab-only CPU proposal. Index bytes, not source IDs: stripping a line
// number or escaping a quote can change Tekken boundaries on both sides.
class SemanticCopy {
    using View=std::string_view;
    using IDs=std::vector<int>;
    static constexpr size_t window=24;
    const std::vector<std::string>& pieces;
    const int inst_end,tool_end,args;
    std::unordered_map<View,int> ranks;
    struct Source {
        static constexpr size_t limit=4<<20, slots=1<<20, width=12;
        std::string text;
        std::vector<int> last;
        static size_t key(View suffix) {
            return std::hash<View>{}(suffix.substr(suffix.size()-width)) & (slots-1);
        }
        void add(View block) {
            if (text.size()+block.size()+1>limit) return;
            if (last.empty()) last.resize(slots);
            size_t start=text.size();
            text.append(block);
            for (size_t i=start+width;i<text.size();++i)
                last[key(View(text).substr(i-width,width))]=int(i);
            text+='\0'; // no match or prediction may cross a block
        }
        View find(View suffix) const {
            if (last.empty() || suffix.size()<width) return {};
            size_t end=last[key(suffix)];
            if (end<suffix.size() || View(text).substr(end-suffix.size(),suffix.size())!=suffix) return {};
            View tail=View(text).substr(end,window);
            return tail.substr(0,tail.find('\0'));
        }
    } plain,json;

    // Only consecutive OpenCode read lines. Keep exactly the indentation
    // following the single separator space. Never join separate snippets.
    void numbered(View input) {
        int previous=-1,lines=0;
        std::string block;
        auto flush=[&] {
            if (lines>=2) {
                plain.add(block);
                std::string escaped;
                for (char c:block) {
                    if (c=='\n') escaped+="\\n";
                    else if (c=='\t') escaped+="\\t";
                    else {
                        if (c=='"' || c=='\\') escaped+='\\';
                        escaped+=c;
                    }
                }
                json.add(escaped);
            }
            lines=0; block.clear();
        };
        while (!input.empty()) {
            size_t nl=input.find('\n');
            View line=input.substr(0,nl);
            input.remove_prefix(nl==View::npos ? input.size() : nl+1);
            if (!line.empty() && line.back()=='\r') line.remove_suffix(1);
            int number=0;
            size_t i=0;
            while (i<line.size() && i<8 && line[i]>='0' && line[i]<='9')
                number=number*10+(line[i++]-'0');
            if (!i || line.substr(i,2)!=": " || line.find('\0')!=View::npos) { flush(); continue; }
            if (number!=previous+1) flush();
            previous=number;
            if (lines++) block+='\n';
            block.append(line.substr(i+2));
        }
        flush();
    }

    // Approximate only the next ordinary token, never re-tokenize the
    // prompt. Use leftmost lowest-rank merges on a bounded byte window.
    // Reserve the last indent space for the following word/punctuation.
    int predict(View tail) const {
        if (tail.empty()) return -1;
        size_t spaces=tail.find_first_not_of(' ');
        if (spaces!=View::npos && spaces>1 && tail[spaces]!='\n') tail=tail.substr(0,spaces-1);
        if (tail[0]>='0' && tail[0]<='9') {
            size_t digits=tail.find_first_not_of("0123456789");
            if (digits==View::npos) digits=tail.size();
            tail=tail.substr(0,1+(digits-1)%3);
        }
        std::array<size_t,window+1> edge;
        size_t n=tail.size();
        for (size_t i=0;i<=n;++i) edge[i]=i;
        while (n>1) {
            size_t at=0;
            int best=int(pieces.size());
            for (size_t i=1;i<n;++i) {
                auto it=ranks.find(tail.substr(edge[i-1],edge[i+1]-edge[i-1]));
                if (it!=ranks.end() && it->second<best) { best=it->second; at=i; }
            }
            if (!at) break;
            std::move(edge.begin()+at+1,edge.begin()+n+1,edge.begin()+at);
            --n;
        }
        auto it=ranks.find(tail.substr(0,edge[1]));
        return it==ranks.end() ? -1 : it->second;
    }

    IDs indexed;
    size_t through=0,segment=0;
    bool in_args=false,validate=false;
public:
    long steady=0,restart=0;
    SemanticCopy(const std::vector<std::string>& raw,int inst,int tool,int arguments):
        pieces(raw),inst_end(inst),tool_end(tool),args(arguments) {
        ranks.reserve(raw.size());
        for (size_t i=1000;i<raw.size();++i) ranks.emplace(raw[i],int(i));
    }
    void discard() {
        // A client may reserialize the last assistant reply. Recheck only
        // through the last source terminator, then replay the control tail.
        indexed.resize(through);
        segment=through;
        in_args=false;
        validate=true;
    }
    void sync(const IDs& ids) {
        // RAM donors and SL can replace even equal-length prefixes. Retain
        // the index on append only when the entire indexed prefix agrees.
        if (validate) {
            if (ids.size()<indexed.size() || !std::equal(indexed.begin(),indexed.end(),ids.begin())) {
                plain={}; json={}; indexed.clear(); through=segment=0;
            }
            validate=false;
        }
        for (size_t i=indexed.size();i<ids.size();++i) {
            int id=ids[i];
            if (id<1000) {
                if (id==tool_end || id==inst_end) {
                    std::string text;
                    for (size_t j=segment;j<i;++j) text+=pieces[ids[j]];
                    numbered(text);
                    through=i+1;
                }
                segment=i+1;
                in_args=id==args;
            }
            indexed.push_back(id);
        }
    }
    int offer(const IDs& ids,int id,int next) {
        sync(ids);
        if (ids.size()-segment<10 || id<1000 || next<1000) return -1;
        const auto& source=in_args ? json : plain;
        if (source.last.empty()) return -1;
        std::string suffix;
        for (size_t i=ids.size()-10;i<ids.size();++i) suffix+=pieces[ids[i]];
        suffix+=pieces[id]; suffix+=pieces[next];
        if (suffix.find('\0')!=View::npos) return -1;
        return predict(source.find(suffix));
    }
};
} // namespace nemo
