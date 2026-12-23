#pragma once
// Diagnostic build only. Compare a bounded public teacher-forced window
// across two executions, without changing fusion, sampling or the graph.
// Synchronization is intentional. Never export activations, IDs or logits.
struct CompareRows {
    enum Point { input, shortcut, query, iq, iw, keys, selected, mixer, ffn, experts, weights, routed, count };
    int lo=0, hi=0;
    bool replay=false;
    struct Part { std::vector<unsigned> words; int row=-1, differences=0; };
    using Key=std::array<int,3>;
    // One writer per layer in a P command. Command thread reads after join.
    std::array<std::map<Key,Part>,44> blocks;
    void read(int block, Point what, int pos, int n, const void* p, int dim, hipStream_t stream) {
        if (block<0 || pos>=hi || pos+n<=lo) return;
        HIP_OK(hipStreamSynchronize(stream));
        for(int i=std::max(lo,pos);i<std::min(hi,pos+n);++i) {
            int size=what==keys ? i+1 : dim;
            if(size>dim) throw std::runtime_error("invalid score pitch");
            auto& part=blocks.at(block)[{i,what,size}];
            std::vector<unsigned> words(size);
            HIP_OK(hipMemcpy(words.data(), static_cast<const unsigned*>(p)+(i-pos)*dim,size*4,hipMemcpyDeviceToHost));
            if(!replay) {
                if(!part.words.empty()) throw std::runtime_error("duplicate reference row");
                part.words.swap(words);
            } else {
                if(part.words.size()!=words.size() || part.row!=-1) throw std::runtime_error("unpaired row");
                part.row=i;
                for(int j=0;j<size;++j) part.differences+=words[j]!=part.words[j];
            }
        }
    }
    std::string finish() {
        std::string result;
        int pairs=0;
        for(int b=0;b<44;++b) {
            std::array<bool,count> found{};
            for(const auto& [key,v]:blocks[b]) {
                if(v.row<0) throw std::runtime_error("unmatched reference row");
                ++pairs;
                if(v.differences && !std::exchange(found[key[1]],true)) {
                    result+=" "+std::to_string(v.row)+":"+std::to_string(b)+":"+std::to_string(key[1])+":"+std::to_string(v.differences);
                }
            }
            blocks[b].clear();
        }
        lo=hi=0; replay=false;
        return std::to_string(pairs)+result;
    }
};
inline CompareRows compare_rows;
