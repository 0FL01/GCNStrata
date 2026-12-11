// Included by the generated host adapter after its identical down-product
// dispatch helper. Consumer events are separate from full-chain timings.
#pragma once
struct DownConsumerCheck {
    std::vector<float> samples;
    Comparison timed,replay;
    InputDigest timed_input{"hq_q8"},replay_input{"hq_q8"};
    Integrity integrity;
    size_t values=0;
    bool exact() const {
        return timed.exact() && replay.exact() && !timed_input.different_bytes &&
               !replay_input.different_bytes && integrity.exact();
    }
    void print() const {
        std::printf(",\"down_consumer\":{\"scope\":\"down_product_only_precomputed_validated_hq\",\"exact\":%s,\"median_ms\":%.6f,\"values\":%zu,\"timed_different\":%zu,\"timed_nonfinite\":%zu,\"replay_different\":%zu,\"replay_nonfinite\":%zu,\"replay_poison_words\":%zu,\"hq_bytes_checked\":%zu,\"timed_hq_different_bytes\":%zu,\"replay_hq_different_bytes\":%zu,\"hq_hash\":\"fnv1a64\",\"expected_hq_hash\":\"%016llx\",\"timed_hq_hash\":\"%016llx\",\"replay_hq_hash\":\"%016llx\"",
            exact()?"true":"false",median(samples),values,timed.different,timed.nonfinite,
            replay.different,replay.nonfinite,replay.poison_words,timed_input.bytes,
            timed_input.different_bytes,replay_input.different_bytes,
            (unsigned long long)timed_input.expected_hash,(unsigned long long)timed_input.device_hash,
            (unsigned long long)replay_input.device_hash);
        integrity.print("integrity");
        std::printf(",\"samples_ms\":[");
        for(size_t i=0;i<samples.size();++i)std::printf("%s%.6f",i?",":"",samples[i]);
        std::printf("]}");
    }
};

static DownConsumerCheck measure_down_consumer(Device& dev,const Layout& layout,
        const PlanarAux& aux,bool candidate,int iterations,const std::vector<float>& reference,
        cudaEvent_t begin,cudaEvent_t end) {
    DownConsumerCheck result;result.values=reference.size();
    const auto bytes=mmq::q8_bytes(dev.d.t*dev.d.k,dev.d.ff);
    std::vector<uint8_t> expected(bytes),actual(bytes);
    ck(cudaMemcpy(expected.data(),dev.hq,bytes,cudaMemcpyDeviceToHost));
    auto check_input=[&]() {
        InputDigest digest{"hq_q8",bytes};
        ck(cudaMemcpy(actual.data(),dev.hq,bytes,cudaMemcpyDeviceToHost));
        for(size_t i=0;i<bytes;++i) {
            digest.different_bytes+=actual[i]!=expected[i];
            digest.expected_hash=(digest.expected_hash^expected[i])*1099511628211ull;
            digest.device_hash=(digest.device_hash^actual[i])*1099511628211ull;
        }
        return digest;
    };
    for(int i=-3;i<iterations;++i) {
        ck(cudaEventRecord(begin));down_product(dev,layout,aux,candidate,nullptr);
        ck(cudaEventRecord(end));ck(cudaEventSynchronize(end));
        float ms;ck(cudaEventElapsedTime(&ms,begin,end));if(i>=0)result.samples.push_back(ms);
    }
    result.timed=compare(dev.canonical(layout),reference);
    result.timed_input=check_input();
    // Only output is poisoned: the validated hidden-Q8 input stays intact.
    ck(cudaMemset(dev.out,0xff,reference.size()*sizeof(float)));
    down_product(dev,layout,aux,candidate,nullptr);ck(cudaDeviceSynchronize());
    result.replay=compare(dev.canonical(layout),reference);
    result.replay_input=check_input();
    result.integrity=aux.integrity(dev,layout);
    return result;
}
