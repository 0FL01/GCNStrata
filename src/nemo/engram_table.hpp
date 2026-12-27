#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace nemo::engram {

// Immutable, externally SHA-pinned DS4.1 L1. Serialize all calls per instance.
// Like PleReader, use an 8-way FIFO row cache and merge page reads; unlike
// PleReader, no tickets or io_uring dependency. The caller owns overlap.
class Table {
    static constexpr uint32_t rows = 384006168, stride = 272, page = 4096;
    static constexpr size_t ways = 8, set_bits = 17, slots = ways << set_bits, batch = 24 * 1024;
    static_assert(sizeof(off_t) >= 8 && sizeof(size_t) >= 8);
    static off_t offset(uint32_t row) { return page + off_t(row) * stride; }

    struct File {
        int fd;
        explicit File(const std::string& path) {
            fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
                fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            }
            if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
        }
        ~File() { close(fd); }
    } file;

    // Direct reads of the final partial page legitimately end at EOF.
    int read_pages(unsigned char* buf, off_t pos, size_t length) const {
        ssize_t got;
        do { got = pread(file.fd, buf, length, pos); } while (got < 0 && errno == EINTR);
        if (got < 0) return errno;
        return size_t(got) == std::min(length, size_t(offset(rows) - pos)) ? 0 : EIO;
    }

    void validate() const {
        struct stat st{};
        if (fstat(file.fd, &st)) throw std::system_error(errno, std::generic_category(), "Engram stat");
        if (!S_ISREG(st.st_mode) || st.st_size != offset(rows))
            throw std::runtime_error("Engram: wrong Q8_0 file size or type");
        alignas(page) unsigned char header[page];
        if (int err = read_pages(header, 0, page))
            throw std::system_error(err, std::generic_category(), "Engram header");
        // Exact little-endian staging converter schema, including directory and padding.
        std::string expected = "GGUF";
        auto u32 = [&](uint32_t x) { expected.append(reinterpret_cast<const char*>(&x), 4); };
        auto u64 = [&](uint64_t x) { expected.append(reinterpret_cast<const char*>(&x), 8); };
        auto text = [&](const char* s) { u64(std::strlen(s)); expected += s; };
        u32(3); u64(1); u64(3);
        text("general.architecture"); u32(8); text("strata-ple");
        text("general.name"); u32(8); text("DeepSeek-V4.1-Flash-1214 Engram L1 Q8_0");
        text("general.alignment"); u32(4); u32(page);
        text("per_layer_token_embd.weight"); u32(2); u64(256); u64(rows); u32(8); u64(0);
        expected.resize(page);
        if (std::memcmp(expected.data(), header, page))
            throw std::runtime_error("Engram: unexpected L1 Q8_0 GGUF header");
    }

    // 272 MiB (uninitialized until filled), 4 MiB tags, 128 KiB FIFO cursors.
    std::unique_ptr<unsigned char[]> cache;
    std::vector<uint32_t> tags;
    std::vector<unsigned char> cursor;
    static size_t set(uint32_t row) { return (row * 2654435769u) >> (32 - set_bits); }
    bool hit(uint32_t row, unsigned char* dst) const {
        const size_t base = ways * set(row);
        for (size_t w = 0; w < ways; ++w) {
            if (tags[base + w] != row) continue;
            std::memcpy(dst, cache.get() + stride * (base + w), stride);
            return true;
        }
        return false;
    }
    void insert(uint32_t row, const unsigned char* src) {
        const size_t s = set(row), slot = ways * s + cursor[s]++ % ways;
        tags[slot] = row;
        std::memcpy(cache.get() + slot * stride, src, stride);
    }

    struct Miss { uint32_t row; unsigned char* dst; };
    struct Job { size_t begin, end; off_t pos; size_t length; };
    std::vector<Miss> misses;
    std::vector<Job> jobs;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable work, done;
    size_t generation = 0, pending = 0;
    bool stopping = false;
    std::atomic<size_t> next{0};
    std::atomic<int> error{0};

    // One writer per output row. Workers never touch the cache or resize vectors.
    void drain() {
        alignas(page) unsigned char buf[2 * page];
        while (!error.load(std::memory_order_relaxed)) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= jobs.size()) break;
            const Job& j = jobs[i];
            if (int err = read_pages(buf, j.pos, j.length)) {
                error.store(err);
                break;
            }
            for (size_t k = j.begin; k < j.end; ++k) {
                const auto& m = misses[k];
                std::memcpy(m.dst, buf + (offset(m.row) - j.pos), stride);
            }
        }
    }
    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        size_t seen = 0;
        for (;;) {
            work.wait(lock, [&] { return stopping || seen != generation; });
            if (stopping) return;
            seen = generation;
            lock.unlock();
            drain();
            lock.lock();
            if (!--pending) done.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        work.notify_all();
        for (auto& t : workers) t.join();
    }
    void fetch() {
        next = 0;
        error = 0;
        if (jobs.size() == 1) {
            drain();
        } else {
            {
                std::lock_guard<std::mutex> lock(mutex);
                pending = workers.size();
                ++generation;
            }
            work.notify_all();
            drain();
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, [&] { return !pending; });
        }
        if (int err = error.load())
            throw std::system_error(err, std::generic_category(), "Engram short or failed table read");
    }

public:
    // Cumulative successful chunks only; reads/bytes count page preads and
    // returned bytes (not device traffic), excluding the constructor header.
    // requests = zeros + cache_hits + unique_misses + duplicates (cold repeats).
    struct Stats {
        uint64_t requests = 0, zeros = 0, cache_hits = 0, unique_misses = 0, duplicates = 0;
        uint64_t reads = 0, bytes = 0;
    };
    Stats stats() const { return totals; }

    explicit Table(const std::string& root)
        : file(root + "/DS41-Flash-1214-Engram-L1-Q8_0.gguf") {
        validate();
        cache.reset(new unsigned char[slots * stride]);
        tags.assign(slots, UINT32_MAX);
        cursor.resize(slots / ways);
        misses.reserve(batch);
        jobs.reserve(batch);
        try {
            for (int i = 0; i < 15; ++i) workers.emplace_back(&Table::worker, this);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Table() { stop(); }

    // Disjoint [n][24] -> [n][24][272]. Discard output on exception.
    void gather(const uint32_t* row_ids, int n, unsigned char* out,
                const std::function<void()>& on_miss = {}) {
        if (n < 0 || (n && (!row_ids || !out))) throw std::invalid_argument("Engram gather arguments");
        for (size_t left = size_t(n) * 24; left;) {
            const size_t count = std::min(left, batch);
            misses.clear();
            size_t zeros = 0;
            for (size_t i = 0; i < count; ++i) {
                const uint32_t row = row_ids[i];
                auto* dst = out + i * stride;
                if (row == UINT32_MAX) {
                    std::memset(dst, 0, stride);
                    ++zeros;
                } else if (row >= rows) {
                    throw std::out_of_range("Engram row id " + std::to_string(row));
                } else if (!hit(row, dst)) {
                    misses.push_back({row, dst});
                }
            }
            if (!misses.empty()) {
                // Release the private MTP path before the blocking reads.
                // No second cache probe, counters or speculative traffic.
                if (on_miss) on_miss();
                fill_misses();
            }
            totals.requests += count;
            totals.zeros += zeros;
            totals.cache_hits += count - zeros - misses.size();
            row_ids += count;
            out += count * stride;
            left -= count;
        }
    }

private:
    Stats totals;
    void fill_misses() {
        std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) { return a.row < b.row; });
        jobs.clear();
        for (size_t i = 0; i < misses.size();) {
            const size_t start = i;
            const off_t pos = offset(misses[i].row) / page * page;
            // Merge all starts on this page; extend only for a straddling row.
            do { ++i; } while (i < misses.size() && offset(misses[i].row) < pos + page);
            const bool split = offset(misses[i-1].row) + stride > pos + page;
            jobs.push_back({start, i, pos, split ? 2 * page : page});
        }
        fetch();
        totals.reads += jobs.size();
        for (const auto& j : jobs) totals.bytes += std::min(j.length, size_t(offset(rows) - j.pos));
        uint32_t last = UINT32_MAX;
        for (const auto& m : misses) {
            if (m.row == last) {
                ++totals.duplicates;
            } else {
                insert(m.row, m.dst);
                ++totals.unique_misses;
                last = m.row;
            }
        }
    }
};

} // namespace nemo::engram
