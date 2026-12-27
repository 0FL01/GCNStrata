// c++ -std=c++17 -O2 -pthread tests/nemo_engram_table.cpp
#include "../src/nemo/engram_table.hpp"
#include "../src/nemo/engram_lane.hpp"
#include <array>
#include <cstdlib>
#include <iostream>
#include <random>

namespace {
using nemo::engram::Table;
using nemo::engram::Lane;
constexpr uint32_t rows = 384006168;
constexpr off_t bytes = 104449681792;
using Row = std::array<unsigned char, 272>;

void check(bool ok) {
    if (!ok) throw std::runtime_error("table test failed");
}
template<class E, class F> void rejects(F f) {
    try { f(); } catch (const E&) { return; }
    throw std::runtime_error("expected exception");
}
Row pattern(uint32_t row) {
    Row data{};
    if (row != UINT32_MAX) {
        std::mt19937 rng(row);
        for (auto& x : data) x = static_cast<unsigned char>(rng());
    }
    return data;
}

// Only the selected rows occupy disk space. Use the actual 64-bit geometry.
struct Fixture {
    char dir[64] = "engram-test-XXXXXX";
    std::string path;
    int fd = -1;
    Fixture() {
        check(mkdtemp(dir));
        path = std::string(dir) + "/DS41-Flash-1214-Engram-L1-Q8_0.gguf";
        fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        check(fd >= 0);
    }
    ~Fixture() { close(fd); unlink(path.c_str()); rmdir(dir); }
    void populate(uint32_t id) {
        if (id == UINT32_MAX) return;
        auto data = pattern(id);
        check(pwrite(fd, data.data(), 272, 4096 + off_t(id) * 272) == 272);
    }
};
}

int main() {
    Fixture f;
    rejects<std::runtime_error>([&] { Table t(f.dir); });
    check(!ftruncate(f.fd, bytes));
    rejects<std::runtime_error>([&] { Table t(f.dir); });
    // Fixed GGUF v3 fixture, independent of the reader's schema builder.
    const char header[] =
        "GGUF\003\000\000\000\001\000\000\000\000\000\000\000\003\000\000\000\000\000\000\000\024\000\000\000\000\000\000\000"
        "general.architecture\010\000\000\000\012\000\000\000\000\000\000\000"
        "strata-ple\014\000\000\000\000\000\000\000general.name\010\000"
        "\000\000'\000\000\000\000\000\000\000DeepSeek-V4.1-Flash-12"
        "14 Engram L1 Q8_0\021\000\000\000\000\000\000\000general"
        ".alignment\004\000\000\000\000\020\000\000\033\000\000\000\000\000\000\000per_la"
        "yer_token_embd.weight\002\000\000\000\000\001\000\000\000\000\000"
        "\000\030x\343\026\000\000\000\000\010\000\000\000\000\000\000\000\000\000\000\000";
    check(pwrite(f.fd, header, sizeof header, 0) == ssize_t(sizeof header));
    check(pwrite(f.fd, "X", 1, sizeof header - 13) == 1); // tensor type
    rejects<std::runtime_error>([&] { Table t(f.dir); });
    check(pwrite(f.fd, header, sizeof header, 0) == ssize_t(sizeof header));

    std::vector<uint32_t> ids(24, 15); // split across first two pages
    ids[0] = 0;
    ids[1] = rows - 1;
    ids[2] = UINT32_MAX;
    for (auto id : ids) f.populate(id);
    std::mt19937 rng(44);
    std::vector<uint32_t> pool(1024);
    for (auto& id : pool) {
        id = rng() % rows;
        f.populate(id);
    }
    Table t(f.dir);
    auto verify = [&] {
        std::vector<unsigned char> data(272 * ids.size(), 0xaa);
        t.gather(ids.data(), int(ids.size() / 24), data.data());
        for (size_t i = 0; i < ids.size(); ++i)
            check(!std::memcmp(data.data() + i * 272, pattern(ids[i]).data(), 272));
    };
    Lane lane;
    int cold=0;
    auto ahead=[&](Lane::Ticket& ticket,unsigned char* dst) {
        lane.issue(ticket,[&,dst] {
            t.gather(ids.data(),1,dst,[&]{++cold;});
            return dst;
        });
    };
    std::array<unsigned char,24*272> first{},second{};
    {
        Lane::Ticket a;
        ahead(a,first.data());
        check(a.result.get()==first.data());
        check(cold==1);
        for (size_t i=0; i<24; ++i)
            check(!std::memcmp(first.data()+i*272,pattern(ids[i]).data(),272));
    }
    auto s = t.stats();
    check(s.reads == 2 && s.bytes == 8192 + bytes % 4096 && s.unique_misses == 3);
    check(s.zeros == 1 && s.duplicates == 20 && s.cache_hits == 0);
    {
        Lane::Ticket b;
        ahead(b,second.data());
        rejects<std::logic_error>([&]{ahead(b,first.data());});
        // Simulate a launch failure before the stage reaches the graft.
        // Ticket destruction must drain before the slot can be reused.
    }
    check(first==second && cold==1);
    check(t.stats().reads == 2 && t.stats().cache_hits == 23);
    for (int i = 0; i < 32; ++i) {
        std::copy_n(pool.begin() + i * 24, 24, ids.begin());
        verify();
    }
    ids.resize(24 * 1025);
    for (auto& id : ids) id = pool[rng() % pool.size()];
    verify();
    s = t.stats();
    check(s.requests == s.zeros + s.cache_hits + s.unique_misses + s.duplicates);
    t.gather(nullptr, 0, nullptr);
    rejects<std::invalid_argument>([&] { t.gather(nullptr, -1, nullptr); });
    ids.resize(24);
    ids[23] = rows;
    rejects<std::out_of_range>(verify);
    // Truncation after validation: a failed parallel batch must drain before
    // throwing, and must not publish incomplete rows into the cache.
    std::fill(ids.begin(), ids.end(), rows - 2);
    check(!ftruncate(f.fd, bytes - 273)); // partial positive return on the last page
    {
        Lane::Ticket failed;
        ahead(failed,first.data());
        rejects<std::system_error>([&]{failed.result.get();});
    }
    for (uint32_t i = 0; i < 24; ++i) ids[i] = rows - 1000 + i * 32;
    check(!ftruncate(f.fd, bytes - 272 * 1024));
    rejects<std::system_error>(verify);
    check(t.stats().requests == s.requests);
    check(!ftruncate(f.fd, bytes));
    for (auto id : ids) f.populate(id);
    {
        Lane::Ticket retry;
        ahead(retry,second.data());
        check(retry.result.get()==second.data() && cold==3);
    }
    verify();
    std::cout << "engram table OK\n";
}
