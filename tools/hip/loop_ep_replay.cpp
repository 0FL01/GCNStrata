// Component replay of the public W5R1 LOOP route/activation tape. No runtime or session state is changed.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/quantize_act.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

namespace {
namespace K = strata::kernels;
namespace CPU = K::cpu;
using Clock = std::chrono::steady_clock;
using Expert = std::pair<int, int>; // physical layer, expert (both LOOP passes use the same weights)
constexpr int H = 2560, F = 640, Kx = 10, Experts = 512, MaxWidth = 4, Cap = MaxWidth * Kx;
constexpr int Train = 8;
constexpr int Cuts[] = {0, 10, 23, 36, 48};
constexpr int OwnerSlots[] = {3346, 3432, 3331, 3021};
constexpr int Budgets[] = {128, 256, 512};
constexpr size_t RowBytes = H * sizeof(float);
static_assert(CPU::MAXT >= MaxWidth);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}
#define HIP(expr) hip_check((expr), #expr)

double us(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

int owner_of(int layer) {
    return static_cast<int>(std::upper_bound(std::begin(Cuts), std::end(Cuts), layer) - std::begin(Cuts)) - 1;
}

struct Row {
    int32_t mask = 0;
    int32_t bytes = 0;
    std::array<int32_t, Kx> ids{};
    std::array<float, Kx> weights{};
    std::vector<float> x;
};
using Round = std::map<std::array<int, 3>, Row>; // layer, pass, row
using Tape = std::map<int, Round>;

auto open_file(const char* path) {
    auto close = [](FILE* file) { std::fclose(file); };
    std::unique_ptr<FILE, decltype(close)> file(std::fopen(path, "rb"), close);
    if (!file) throw std::runtime_error(std::string("could not open ") + path);
    return file;
}

using Mask = std::array<std::array<bool, Experts>, Cuts[4]>;

struct Profile {
    std::array<std::vector<Expert>, 4> complement;
    Mask resident{};
};

Profile read_profile(const char* path) {
    auto file = open_file(path);
    std::array<uint32_t, 6> header{};
    require(std::fread(header.data(), sizeof(uint32_t), header.size(), file.get()) == header.size() &&
            header == std::array<uint32_t, 6>{0x50525453, 1, 48, 512, 24576, 24576}, "unexpected STRP profile");
    Profile result;
    Mask seen{};
    std::array<int, 4> count{};
    for (size_t i = 0; i < header[4]; ++i) {
        uint16_t pair[2]{};
        require(std::fread(pair, sizeof(pair), 1, file.get()) == 1, "truncated STRP rank");
        const auto [l, e] = pair;
        require(l < Cuts[4] && e < Experts && !seen[l][e], "invalid STRP rank pair");
        seen[l][e] = true;
        const int owner = owner_of(l);
        if (count[owner]++ < OwnerSlots[owner]) result.resident[l][e] = true;
        else result.complement[owner].emplace_back(l, e);
    }
    return result;
}

Tape read_tape(const char* path, const Mask& resident) {
    auto file = open_file(path);
    Tape tape;
    std::array<int32_t, 10> header{};
    size_t read = 0;
    while ((read = std::fread(header.data(), 1, sizeof(header), file.get())) == sizeof(header)) {
        const auto [magic, pos, width, row, layer, pass, device, mask, bytes, n] = header;
        require(magic == 0x57355231 && pos >= 0 && width == 2 && row >= 0 && row < width &&
                layer >= 0 && layer < 48 && (pass == 0 || (pass == 1 && layer >= 16 && layer < 32)) &&
                device == owner_of(layer) && mask >= 0 && mask < (1 << Kx) && bytes > 0 &&
                (n == 0 || (n == H && layer >= 16 && layer < 32)), "invalid W2 tape header");
        Row record;
        record.mask = mask;
        record.bytes = bytes;
        require(std::fread(record.ids.data(), sizeof(int32_t), Kx, file.get()) == Kx &&
                std::fread(record.weights.data(), sizeof(float), Kx, file.get()) == Kx, "truncated route row");
        std::array<bool, Experts> seen{};
        for (int k = 0; k < Kx; ++k) {
            const int expert = record.ids[k];
            require(expert >= 0 && expert < Experts && !seen[expert] &&
                    std::isfinite(record.weights[k]) && record.weights[k] >= 0, "invalid route entry");
            seen[expert] = true;
            const bool hit = (mask >> k) & 1;
            require(resident[layer][expert] == hit, "recorded hit mask differs from reconstructed owner profile");
        }
        if (n) {
            record.x.resize(n);
            require(std::fread(record.x.data(), sizeof(float), n, file.get()) == H &&
                    std::all_of(record.x.begin(), record.x.end(), [](float x) { return std::isfinite(x); }) &&
                    std::any_of(record.x.begin(), record.x.end(), [](float x) { return x != 0; }), "invalid activation");
        }
        require(tape[pos].emplace(std::array{layer, pass, row}, std::move(record)).second, "duplicate route row");
    }
    require(read == 0 && std::feof(file.get()) && tape.size() > Train, "truncated or insufficient tape");
    int previous = tape.begin()->first - 1;
    for (const auto& [pos, round] : tape) {
        require(pos - previous >= 1 && pos - previous <= 2 && round.size() == 128, "incomplete W2 tape");
        previous = pos;
    }
    return tape;
}

using Ranking = std::map<Expert, int>;
Ranking train(const Tape& tape, int owner, const Profile& profile) {
    std::map<Expert, int> counts;
    const auto end = std::next(tape.begin(), Train);
    for (auto it = tape.begin(); it != end; ++it) {
        for (const auto& [key, row] : it->second) {
            if (owner_of(key[0]) != owner) continue;
            for (int k = 0; k < Kx; ++k)
                if (!((row.mask >> k) & 1)) ++counts[{key[0], row.ids[k]}];
        }
    }
    // Fall back to the untouched capture profile for pairs not observed in the training windows.
    std::vector<Expert> sorted = profile.complement[owner];
    auto score = [&](Expert e) { auto it = counts.find(e); return it == counts.end() ? 0 : it->second; };
    std::stable_sort(sorted.begin(), sorted.end(), [&](Expert a, Expert b) {
        return score(a) > score(b);
    });
    Ranking result;
    for (size_t i = 0; i < sorted.size(); ++i) result.emplace(sorted[i], static_cast<int>(i));
    return result;
}

bool selected(const Ranking& rank, Expert expert, int slots) {
    auto it = rank.find(expert);
    return it != rank.end() && it->second < slots;
}

void census(const Tape& tape, const Ranking& rank, int owner) {
    int misses = 0;
    std::array<int, std::size(Budgets)> hits{};
    for (auto it = std::next(tape.begin(), Train); it != tape.end(); ++it) {
        for (const auto& [key, row] : it->second) {
            if (owner_of(key[0]) != owner) continue;
            for (int k = 0; k < Kx; ++k) {
                if ((row.mask >> k) & 1) continue;
                ++misses;
                for (size_t i = 0; i < hits.size(); ++i) hits[i] += selected(rank, {key[0], row.ids[k]}, Budgets[i]);
            }
        }
    }
    for (size_t i = 0; i < hits.size(); ++i)
        std::printf("CENSUS owner=%d train=%d heldout=%zu ranked_pairs=%zu slots=%d filled=%zu misses=%d covered=%d\n",
                    owner, Train, tape.size() - Train, rank.size(), Budgets[i],
                    std::min(rank.size(), static_cast<size_t>(Budgets[i])), misses, hits[i]);
}

struct Case {
    int pos, pass, width;
    std::array<const Row*, MaxWidth> rows{};
};

std::vector<Case> cases(const Tape& tape, int layer) {
    std::vector<Case> result;
    for (int width : {1, 2, 4}) {
        for (auto it = std::next(tape.begin(), Train); it != tape.end(); ++it) {
            const auto next = std::next(it);
            for (int pass = 0; pass <= 1; ++pass) {
                Case c{it->first, pass, width};
                for (int t = 0; t < width; ++t) {
                    const auto src = t < 2 ? it : next;
                    if (src == tape.end()) break;
                    const Row& row = src->second.at({layer, pass, t % 2});
                    if (row.x.empty()) break;
                    c.rows[t] = &row;
                }
                if (c.rows[width - 1] != nullptr) result.push_back(c);
            }
        }
    }
    require(!result.empty(), "no held-out activations for layer");
    return result;
}

struct Weights {
    std::array<const uint8_t*, 3> roles{};
    CPU::NativeFmt cpu{};
    K::NativeExpertLayout gpu{};

    CPU::NativeRoleView view(int expert) const {
        return {roles[0] + expert * cpu.up_off, roles[1] + expert * (cpu.down_off - cpu.up_off),
                roles[2] + expert * (cpu.bytes - cpu.down_off)};
    }

    void upload(uint8_t* dst, int expert) const {
        const auto v = view(expert);
        HIP(hipMemcpy(dst, v.gate, cpu.up_off, hipMemcpyHostToDevice));
        HIP(hipMemcpy(dst + cpu.up_off, v.up, cpu.down_off - cpu.up_off, hipMemcpyHostToDevice));
        HIP(hipMemcpy(dst + cpu.down_off, v.down, cpu.bytes - cpu.down_off, hipMemcpyHostToDevice));
    }
};

Weights layer_weights(const std::vector<std::unique_ptr<strata::GgufFile>>& shards, int layer) {
    Weights result;
    const std::string base = "blk." + std::to_string(layer) + ".ffn_";
    const char* suffixes[] = {"gate_exps.weight", "up_exps.weight", "down_exps.weight"};
    int types[3] = {};
    for (const auto& shard : shards) {
        for (const auto& tensor : shard->tensors()) {
            for (int role = 0; role < 3; ++role) {
                if (tensor.name != base + suffixes[role]) continue;
                const size_t in = role == 2 ? F : H, out = role == 2 ? H : F;
                require(!result.roles[role] && tensor.shape.size() == 3 && tensor.shape[0] == in &&
                        tensor.shape[1] == out && tensor.shape[2] == Experts, "unexpected expert tensor shape");
                types[role] = static_cast<int>(tensor.type);
                result.roles[role] = shard->tensor_data(tensor);
            }
        }
    }
    require(std::all_of(result.roles.begin(), result.roles.end(), [](auto p) { return p != nullptr; }) &&
            types[0] == types[1] && (types[0] == 2 || types[0] == 3) && (types[2] == 2 || types[2] == 3),
            "expected B3 Q4 native expert tensors");
    std::string err;
    if (!CPU::native_fmt(types[0], types[2], H, F, result.cpu, err)) throw std::runtime_error(err);
    result.gpu = K::native_expert_layout(types[0], types[2], H, F);
    require(result.gpu.up_off == result.cpu.up_off && result.gpu.down_off == result.cpu.down_off &&
            result.gpu.bytes == result.cpu.bytes, "CPU/GPU blob layout mismatch");
    return result;
}

auto open_shards(char** paths) {
    std::vector<std::unique_ptr<strata::GgufFile>> shards;
    for (int i = 0; i < 3; ++i) shards.push_back(std::make_unique<strata::GgufFile>(paths[i]));
    return shards;
}

void model_preflight(const Tape& tape, char** paths) {
    const auto shards = open_shards(paths);
    unsigned probe = 0;
    for (int layer = 0; layer < Cuts[4]; ++layer) {
        const auto weights = layer_weights(shards, layer);
        require(weights.cpu.bytes == static_cast<size_t>(tape.begin()->second.at({layer, 0, 0}).bytes),
                "tape versus GGUF weight bytes");
        // Fault in each tensor's first and last byte through the actual role-view mmap, as the run's UID.
        const auto first = weights.view(0), last = weights.view(Experts - 1);
        probe += first.gate[0] + first.up[0] + first.down[0];
        probe += last.gate[weights.cpu.up_off - 1] + last.up[weights.cpu.down_off - weights.cpu.up_off - 1] +
                 last.down[weights.cpu.bytes - weights.cpu.down_off - 1];
    }
    std::printf("MODEL_PREFLIGHT uid=%u mapped_roles=%d edge_byte_sum=%u\n",
                static_cast<unsigned>(geteuid()), Cuts[4] * 3, probe);
}

struct Plan {
    unsigned long long ptr[Cap];
    int32_t start[Cap + 1], dst[Cap], tok[Cap], original[Cap];
    int32_t groups = 0, entries = 0;
};

constexpr std::array HostBuffers{sizeof(Plan), sizeof(Plan), MaxWidth * RowBytes,
                                 Cap * RowBytes, Cap * RowBytes, 2 * Cap * sizeof(int32_t)};

size_t page_size() {
    const long page = sysconf(_SC_PAGESIZE);
    require(page > 0, "could not determine host page size");
    return static_cast<size_t>(page);
}

size_t page_round(size_t bytes, size_t page) { return ((bytes + page - 1) / page) * page; }

size_t host_lock_budget(size_t page) {
    size_t bytes = 0;
    // Include the worst possible leading page offset for each HIP allocation.
    for (size_t size : HostBuffers) bytes += page_round(size + page - 1, page);
    require(bytes < (1u << 20), "mapped host buffers must fit below 1 MiB");
    return bytes;
}

void memlock_preflight() {
    const size_t bytes = host_lock_budget(page_size());
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK, &limit) != 0)
        throw std::system_error(errno, std::generic_category(), "getrlimit(RLIMIT_MEMLOCK)");
    std::printf("MEMLOCK_PREFLIGHT uid=%u soft_bytes=%llu hard_bytes=%llu budget_bytes=%zu\n",
                static_cast<unsigned>(geteuid()), static_cast<unsigned long long>(limit.rlim_cur),
                static_cast<unsigned long long>(limit.rlim_max), bytes);
    require(limit.rlim_cur == RLIM_INFINITY || limit.rlim_cur >= bytes, "RLIMIT_MEMLOCK below mapped host buffer budget");
    void* memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap memlock preflight");
    const int lock_error = mlock(memory, bytes) != 0 ? errno : 0;
    if (munmap(memory, bytes) != 0) throw std::system_error(errno, std::generic_category(), "munmap memlock preflight");
    if (lock_error) throw std::system_error(lock_error, std::generic_category(), "mlock preflight (#267)");
}

Plan plan(const Case& c, const std::array<bool, Cap>& use, const std::array<const uint8_t*, Experts>& weights,
          bool compact) {
    Plan result{};
    std::array<bool, Experts> seen{};
    for (int i = 0; i < c.width * Kx; ++i) {
        if (!use[i]) continue;
        const int expert = c.rows[i / Kx]->ids[i % Kx];
        if (seen[expert]) continue;
        seen[expert] = true;
        require(weights[expert] != nullptr, "selected GPU expert not loaded");
        result.ptr[result.groups] = reinterpret_cast<unsigned long long>(weights[expert]);
        result.start[result.groups++] = result.entries;
        for (int j = i; j < c.width * Kx; ++j) {
            if (!use[j] || c.rows[j / Kx]->ids[j % Kx] != expert) continue;
            result.dst[result.entries] = compact ? result.entries : j;
            result.tok[result.entries] = j / Kx;
            result.original[result.entries++] = j;
        }
    }
    result.start[result.groups] = result.entries;
    return result;
}

class Device {
public:
    explicit Device(int ordinal) : ordinal(ordinal) {
        use();
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }
    ~Device() {
        (void)hipSetDevice(ordinal);
        (void)hipStreamSynchronize(stream);
        (void)hipStreamDestroy(stream);
        for (void* p : allocations) (void)hipFree(p);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void use() const { HIP(hipSetDevice(ordinal)); }
    template <class T = uint8_t> T* alloc(size_t bytes) {
        use();
        void* p = nullptr;
        HIP(hipMalloc(&p, bytes));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    size_t free() const {
        use();
        size_t available = 0, total = 0;
        HIP(hipMemGetInfo(&available, &total));
        return available;
    }
    void wait() const {
        use();
        hipError_t status;
        while ((status = hipStreamQuery(stream)) == hipErrorNotReady) {}
        hip_check(status, "hipStreamQuery");
    }
    const int ordinal;
    hipStream_t stream = nullptr;

private:
    std::vector<void*> allocations;
};

class Host {
public:
    ~Host() {
        // Device destructors have drained their streams. hipHostFree unmaps the pages and drops the OS locks.
        for (size_t i = 0; i < used; ++i) (void)hipHostFree(allocations[i]);
    }
    template <class T> T* alloc(size_t bytes) {
        require(used < HostBuffers.size() && bytes == HostBuffers[used], "unbudgeted mapped host allocation");
        void* p = nullptr;
        constexpr unsigned Flags = hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent;
        HIP(hipHostMalloc(&p, bytes, Flags));
        const auto address = reinterpret_cast<uintptr_t>(p);
        const size_t offset = address % page;
        const size_t span = page_round(bytes + offset, page);
        // HIP maps user pages but does not stop reclaim or compaction from moving them (#267).
        if (mlock(reinterpret_cast<void*>(address - offset), span) != 0) {
            const int why = errno;
            (void)hipHostFree(p);
            throw std::system_error(why, std::generic_category(), "mlock GPU-mapped host allocation (#267)");
        }
        allocations[used++] = p;
        locked += span;
        return static_cast<T*>(p);
    }
    template <class T> static T* alias(const Device& device, T* p) {
        device.use();
        void* d = nullptr;
        HIP(hipHostGetDevicePointer(&d, p, 0));
        return static_cast<T*>(d);
    }

    size_t locked_bytes() const { return locked; }

private:
    const size_t page = page_size();
    std::array<void*, HostBuffers.size()> allocations{};
    size_t used = 0, locked = 0;
};

struct GpuWork {
    explicit GpuWork(Device& device, Host& host)
        : d(device), x(d.alloc<float>(MaxWidth * RowBytes)), result(d.alloc<float>(Cap * RowBytes)),
          scratch(d.alloc(K::native_expert_scratch_bytes(Cap, F))), q(d.alloc(MaxWidth * (H / 32) * 36)),
          meta(d.alloc<Plan>(sizeof(Plan))), staging(host.alloc<Plan>(sizeof(Plan))) {}

    void launch(const Plan& p, const Weights& weights, int width, const float* input, float* output) {
        if (!p.entries) return;
        d.use();
        *staging = p;
        HIP(hipMemcpyAsync(meta, staging, sizeof(Plan), hipMemcpyHostToDevice, d.stream));
        K::quantize_q8_1_rows(input, width, H, q, d.stream);
        K::native_expert_grouped(weights.gpu, meta->ptr, meta->start, &meta->groups, meta->dst, meta->tok,
                                 p.groups, p.entries, q, scratch, output, d.stream);
    }

    Device& d;
    float *x, *result;
    uint8_t *scratch, *q;
    Plan *meta, *staging;
};

bool probe_p2p(GpuWork& owner, GpuWork& helper) {
    const std::array directions{std::pair{&owner, &helper}, std::pair{&helper, &owner}};
    bool available = true;
    for (const auto& [to, from] : directions) {
        int access = 0;
        HIP(hipDeviceCanAccessPeer(&access, to->d.ordinal, from->d.ordinal));
        std::printf("P2P_CAP from=%d to=%d access=%d\n", from->d.ordinal, to->d.ordinal, access);
        available &= access != 0;
    }
    if (!available) return false;
    std::array<bool, directions.size()> enabled_here{};
    auto disable = [&] {
        for (size_t i = 0; i < directions.size(); ++i) {
            if (!enabled_here[i]) continue;
            const auto [to, from] = directions[i];
            to->d.use();
            HIP(hipDeviceDisablePeerAccess(from->d.ordinal));
        }
        return false;
    };
    // The helper stream initiates both copies. Enable both directions before either sentinel so
    // a copy cannot silently take the staging path while access has only been set up on the owner.
    for (size_t i = 0; i < directions.size(); ++i) {
        const auto [to, from] = directions[i];
        to->d.use();
        const auto status = hipDeviceEnablePeerAccess(from->d.ordinal, 0);
        if (status != hipSuccess && status != hipErrorPeerAccessAlreadyEnabled) {
            std::printf("P2P_DISABLE enable=%s\n", hipGetErrorString(status));
            (void)hipGetLastError();
            return disable();
        }
        (void)hipGetLastError();
        enabled_here[i] = status == hipSuccess;
    }
    for (const auto& [to, from] : directions) {
        std::array<int, H> sentinel{}, back{};
        for (int i = 0; i < H; ++i) sentinel[i] = i * 8191 + 1;
        from->d.use();
        HIP(hipMemcpy(from->x, sentinel.data(), RowBytes, hipMemcpyHostToDevice));
        to->d.use();
        HIP(hipMemsetAsync(to->x, 0, RowBytes, to->d.stream));
        to->d.wait();
        helper.d.use();
        const auto sent = hipMemcpyPeerAsync(to->x, to->d.ordinal, from->x, from->d.ordinal, RowBytes, helper.d.stream);
        if (sent != hipSuccess) {
            std::printf("P2P_DISABLE copy=%s\n", hipGetErrorString(sent));
            (void)hipGetLastError();
            return disable();
        }
        helper.d.wait();
        to->d.use();
        HIP(hipMemcpy(back.data(), to->x, RowBytes, hipMemcpyDeviceToHost));
        if (back != sentinel) {
            std::printf("P2P_DISABLE sentinel_mismatch from=%d to=%d\n", from->d.ordinal, to->d.ordinal);
            return disable();
        }
    }
    return true;
}

enum Mode { Cpu, Local, Mapped, P2p };
const char* mode_name(Mode mode) { return std::array{"cpu", "local", "mapped", "p2p"}[mode]; }

struct Work {
    std::array<bool, Cap> local{}, cpu{}, helper{};
};

Work split(const Case& c, int layer, const Ranking& ranking, int slots, Mode mode) {
    Work work;
    for (int i = 0; i < c.width * Kx; ++i) {
        const Row& row = *c.rows[i / Kx];
        const bool hit = (row.mask >> (i % Kx)) & 1;
        const bool offload = !hit && mode != Cpu && selected(ranking, {layer, row.ids[i % Kx]}, slots);
        work.local[i] = hit || (offload && mode == Local);
        work.cpu[i] = !hit && !offload;
        work.helper[i] = offload && mode != Local;
    }
    return work;
}

struct CpuPlan {
    std::array<CPU::ExpertJobMulti, Cap> jobs{};
    std::array<int32_t, Cap> original{};
    int groups = 0, entries = 0;
};

struct Timing {
    double wall, dispatch, cpu, owner_wait, helper_wait, reduce;
    int local, cpu_rows, helper, local_groups, cpu_groups, helper_groups;
};

struct Replay {
    Replay(int owner, int helper, int workers)
        : owner(owner), helper(helper), local(this->owner, host), remote(this->helper, host), pool(workers),
          x(host.alloc<float>(MaxWidth * RowBytes)), miss(host.alloc<float>(Cap * RowBytes)),
          rx(Host::alias(this->helper, x)), rmiss(Host::alias(this->owner, miss)),
          back(host.alloc<float>(Cap * RowBytes)), back_out(Host::alias(this->helper, back)),
          back_in(Host::alias(this->owner, back)), weights(this->owner.alloc<float>(Cap * sizeof(float))),
          out(this->owner.alloc<float>(MaxWidth * RowBytes)), incoming(this->owner.alloc<float>(Cap * RowBytes)),
          ids(host.alloc<int32_t>(2 * Cap * sizeof(int32_t))), dids(this->owner.alloc<int32_t>(2 * Cap * sizeof(int32_t))) {}

    void stage(const Case& c) {
        std::array<float, Cap> w{};
        for (int t = 0; t < c.width; ++t) {
            std::copy_n(c.rows[t]->x.data(), H, x + t * H);
            std::copy_n(c.rows[t]->weights.data(), Kx, w.data() + t * Kx);
        }
        owner.use();
        HIP(hipMemcpy(local.x, x, c.width * RowBytes, hipMemcpyHostToDevice));
        HIP(hipMemcpy(weights, w.data(), c.width * Kx * sizeof(float), hipMemcpyHostToDevice));
    }

    CpuPlan cpu_plan(const Case& c, const Work& work, const Weights& model) {
        CpuPlan p;
        std::array<int, Experts> groups;
        groups.fill(-1);
        std::array<bool, MaxWidth> quantize{};
        for (int i = 0; i < c.width * Kx; ++i) {
            if (!work.cpu[i]) continue;
            const int t = i / Kx, expert = c.rows[t]->ids[i % Kx];
            int& group = groups[expert];
            if (group < 0) {
                group = p.groups++;
                p.jobs[group].view = model.view(expert);
            }
            auto& job = p.jobs[group];
            job.nact[job.nt] = acts[t].data();
            job.out[job.nt++] = miss + p.entries * H;
            p.original[p.entries++] = i;
            quantize[t] = true;
        }
        for (int t = 0; t < c.width; ++t)
            if (quantize[t]) CPU::native_quant_act(model.cpu, x + t * H, acts[t].data());
        return p;
    }

    Timing run(const Case& c, const Weights& model, int layer, const Ranking& rank, int slots, Mode mode,
               const std::array<const uint8_t*, Experts>& owner_cache, const std::array<const uint8_t*, Experts>& helper_cache) {
        const auto begin = Clock::now();
        const Work work = split(c, layer, rank, slots, mode);
        const Plan lp = plan(c, work.local, owner_cache, false);
        local.launch(lp, model, c.width, local.x, local.result);
        const Plan rp = plan(c, work.helper, helper_cache, true);
        if (rp.entries) {
            if (mode == P2p) {
                helper.use();
                HIP(hipMemcpyPeerAsync(remote.x, helper.ordinal, local.x, owner.ordinal, c.width * RowBytes, helper.stream));
                remote.launch(rp, model, c.width, remote.x, remote.result);
                HIP(hipMemcpyPeerAsync(incoming, owner.ordinal, remote.result, helper.ordinal, rp.entries * RowBytes, helper.stream));
            } else {
                remote.launch(rp, model, c.width, rx, back_out);
            }
        }
        const auto dispatch = Clock::now();
        CpuPlan cp = cpu_plan(c, work, model);
        if (cp.groups) pool.run_split_multi_native(model.cpu, cp.jobs.data(), cp.groups);
        const auto cpu_ready = Clock::now();
        owner.wait();
        const auto owner_ready = Clock::now();
        if (rp.entries) helper.wait();
        const auto joined = Clock::now();
        owner.use();
        if (cp.entries || rp.entries) {
            std::copy_n(cp.original.data(), cp.entries, ids);
            std::copy_n(rp.original, rp.entries, ids + cp.entries);
            HIP(hipMemcpyAsync(dids, ids, (cp.entries + rp.entries) * sizeof(int32_t), hipMemcpyHostToDevice, owner.stream));
            if (cp.entries) K::scatter_rows_f32(rmiss, local.result, dids, cp.entries, H, owner.stream);
            if (rp.entries) K::scatter_rows_f32(mode == P2p ? incoming : back_in, local.result, dids + cp.entries,
                                                 rp.entries, H, owner.stream);
        }
        K::native_moe_combine_multi(local.result, weights, nullptr, out, H, Kx, c.width, owner.stream);
        owner.wait();
        const auto end = Clock::now();
        return {us(begin, end), us(begin, dispatch), us(dispatch, cpu_ready), us(cpu_ready, owner_ready),
                rp.entries ? us(owner_ready, joined) : 0.0, us(joined, end), lp.entries, cp.entries, rp.entries,
                lp.groups, cp.groups, rp.groups};
    }

    std::vector<float> output(int width) {
        owner.use();
        std::vector<float> result(width * H);
        HIP(hipMemcpy(result.data(), out, width * RowBytes, hipMemcpyDeviceToHost));
        return result;
    }

    Host host;
    Device owner, helper;
    GpuWork local, remote;
    CPU::ExpertPool pool;
    float *x, *miss, *rx, *rmiss, *back, *back_out, *back_in, *weights, *out, *incoming;
    int32_t *ids, *dids;
    alignas(64) std::array<std::array<uint8_t, CPU::kNativeActBytes>, MaxWidth> acts;
};

void compare(const std::vector<float>& cpu, const std::vector<float>& local, const std::vector<float>& actual,
             Mode mode, const Case& c, int layer, int slots) {
    double abs_max = 0, diff_sq = 0, ref_sq = 0, dot = 0, actual_sq = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        const double a = actual[i], b = cpu[i], diff = a - b;
        require(std::isfinite(a) && std::isfinite(b), "non-finite routed result");
        abs_max = std::max(abs_max, std::abs(diff));
        diff_sq += diff * diff;
        ref_sq += b * b;
        actual_sq += a * a;
        dot += a * b;
    }
    require(ref_sq > 0 && actual_sq > 0, "zero routed output");
    const bool exact = std::memcmp(actual.data(), local.data(), actual.size() * sizeof(float)) == 0;
    std::printf("NUM layer=%d pos=%d pass=%d width=%d slots=%d mode=%s local_exact=%d max_abs_cpu=%.9g"
                " rel_l2_cpu=%.9g cos_cpu=%.9g\n", layer, c.pos, c.pass, c.width, slots, mode_name(mode), exact,
                abs_max, std::sqrt(diff_sq / ref_sq), dot / std::sqrt(actual_sq * ref_sq));
    require(mode == Cpu || exact, "transport or expert ownership changed GPU arithmetic");
}

struct Cache {
    std::map<Expert, const uint8_t*> slots;

    std::array<const uint8_t*, Experts> layer(int l) const {
        std::array<const uint8_t*, Experts> result{};
        for (auto it = slots.lower_bound({l, 0}); it != slots.end() && it->first.first == l; ++it)
            result[it->first.second] = it->second;
        return result;
    }
};

Cache helper_cache(Replay& replay, const Ranking& rank, const std::map<int, Weights>& model) {
    Cache cache;
    std::vector<Expert> ranked(rank.size());
    for (const auto& [expert, i] : rank) ranked[i] = expert;
    int filled = 0;
    size_t allocated = 0;
    const size_t initial = replay.helper.free();
    for (int budget : Budgets) {
        const int end = std::min(budget, static_cast<int>(ranked.size()));
        size_t bytes = 0;
        for (int i = filled; i < end; ++i) bytes += model.at(ranked[i].first).cpu.bytes;
        if (bytes) {
            uint8_t* dst = replay.helper.alloc(bytes);
            for (int i = filled; i < end; ++i) {
                const auto [layer, expert] = ranked[i];
                const Weights& w = model.at(layer);
                w.upload(dst, expert);
                cache.slots.emplace(ranked[i], dst);
                dst += w.cpu.bytes;
            }
        }
        allocated += bytes;
        filled = end;
        const int64_t delta = static_cast<int64_t>(initial) - static_cast<int64_t>(replay.helper.free());
        std::printf("HBM owner=%d helper=%d slots=%d filled=%d weight_bytes=%zu free_delta_bytes=%lld\n",
                    replay.owner.ordinal, replay.helper.ordinal, budget, filled, allocated, static_cast<long long>(delta));
    }
    return cache;
}

void bench_layer(Replay& replay, const Tape& tape, const Ranking& rank, const Cache& gpu_cache,
                 Device& owner_weights, const Weights& model, int layer, int repeats, bool p2p, uint8_t* arena) {
    const auto cohort = cases(tape, layer);
    const auto remote = gpu_cache.layer(layer);
    const size_t blob = model.cpu.bytes;
    std::array<const uint8_t*, Experts> owner{};
    owner_weights.use();
    for (const Case& c : cohort) {
        for (int t = 0; t < c.width; ++t) {
            const Row& row = *c.rows[t];
            require(static_cast<size_t>(row.bytes) == blob, "tape versus GGUF weight bytes");
            for (int k = 0; k < Kx; ++k) {
                const int expert = row.ids[k];
                if (owner[expert] || (!((row.mask >> k) & 1) && remote[expert] == nullptr)) continue;
                model.upload(arena + expert * blob, expert);
                owner[expert] = arena + expert * blob;
            }
        }
    }
    for (const Case& c : cohort) {
        replay.stage(c);
        auto run = [&](int slots, Mode mode) { return replay.run(c, model, layer, rank, slots, mode, owner, remote); };
        run(0, Cpu);
        const auto ref = replay.output(c.width);
        for (int slots : Budgets) {
            run(slots, Local);
            const auto local = replay.output(c.width);
            compare(ref, local, local, Local, c, layer, slots);
            for (Mode mode : {Mapped, P2p}) {
                if (mode == P2p && !p2p) continue;
                run(slots, mode);
                compare(ref, local, replay.output(c.width), mode, c, layer, slots);
            }
            const int modes = p2p ? 4 : 3;
            for (int rep = 0; rep < repeats; ++rep) {
                for (int arm = 0; arm < modes; ++arm) {
                    const Mode mode = static_cast<Mode>((arm + rep) % modes);
                    const Timing s = run(slots, mode);
                    require(s.local + s.cpu_rows + s.helper == c.width * Kx, "invalid per-entry owner partition");
                    std::printf("TIME layer=%d pos=%d pass=%d width=%d slots=%d rep=%d mode=%s"
                                " wall_us=%.3f dispatch_us=%.3f cpu_us=%.3f owner_wait_us=%.3f exposed_helper_us=%.3f reduce_us=%.3f"
                                " owner_rows=%d cpu_rows=%d helper_rows=%d owner_groups=%d cpu_groups=%d helper_groups=%d"
                                " owner_blob_bytes=%zu cpu_blob_bytes=%zu helper_blob_bytes=%zu send_bytes=%zu return_bytes=%zu\n",
                                layer, c.pos, c.pass, c.width, slots, rep, mode_name(mode), s.wall, s.dispatch, s.cpu,
                                s.owner_wait, s.helper_wait, s.reduce, s.local, s.cpu_rows, s.helper, s.local_groups,
                                s.cpu_groups, s.helper_groups, s.local_groups * blob, s.cpu_groups * blob,
                                s.helper_groups * blob, s.helper ? c.width * RowBytes : 0, s.helper * RowBytes);
                }
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        if (argc == 2 && std::string(argv[1]) == "--memlock-check") {
            memlock_preflight();
            return 0;
        }
        require(argc == 4 || argc == 7 || argc >= 11, "usage: loop_ep_replay --memlock-check | "
                "routes.bin profile.bin --census | routes.bin profile.bin --model-check shard1 shard2 shard3 | "
                "routes.bin profile.bin owner helper repeats workers shard1 shard2 shard3 layer [layer ...]");
        const auto profile = read_profile(argv[2]);
        const auto tape = read_tape(argv[1], profile.resident);
        if (argc == 4) {
            require(std::string(argv[3]) == "--census", "expected --census");
            for (int owner = 0; owner < 4; ++owner) census(tape, train(tape, owner, profile), owner);
            return 0;
        }
        if (argc == 7) {
            require(std::string(argv[3]) == "--model-check", "expected --model-check");
            model_preflight(tape, argv + 4);
            return 0;
        }
        const int owner = std::stoi(argv[3]), helper = std::stoi(argv[4]);
        const int repeats = std::stoi(argv[5]), workers = std::stoi(argv[6]);
        require(owner >= 0 && owner < 4 && helper >= 0 && helper < 4 && owner != helper &&
                repeats >= 4 && repeats <= 100 && workers >= 0, "invalid devices, repeats or workers");
        std::vector<int> layers;
        for (int i = 10; i < argc; ++i) {
            const int layer = std::stoi(argv[i]);
            require(layer >= 16 && layer < 32 && owner_of(layer) == owner, "layer has no activations on this owner");
            layers.push_back(layer);
        }
        const auto rank = train(tape, owner, profile);
        census(tape, rank, owner);
        const auto shards = open_shards(argv + 7);
        std::map<int, Weights> model;
        size_t max_blob = 0;
        for (int l = Cuts[owner]; l < Cuts[owner + 1]; ++l) {
            model.emplace(l, layer_weights(shards, l));
            max_blob = std::max(max_blob, model.at(l).cpu.bytes);
        }
        memlock_preflight();
        Replay replay(owner, helper, workers);
        std::printf("MEMLOCK_ACTUAL uid=%u locked_bytes=%zu coherent=1\n",
                    static_cast<unsigned>(geteuid()), replay.host.locked_bytes());
        const auto affinity = CPU::pin_current_thread(CPU::planned_host_core());
        const bool p2p = probe_p2p(replay.local, replay.remote);
        std::printf("CONFIG owner=%d helper=%d p2p=%d repeats=%d workers=%d host_pin=%d rounds=%zu\n", owner, helper,
                    p2p, repeats, replay.pool.workers(), affinity.valid, tape.size());
        const Cache remote = helper_cache(replay, rank, model);
        uint8_t* arena = replay.owner.alloc(max_blob * Experts);
        for (int layer : layers)
            bench_layer(replay, tape, rank, remote, replay.owner, model.at(layer), layer, repeats, p2p, arena);
        CPU::restore_thread_affinity(affinity);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "loop_ep_replay: %s\n", e.what());
        return 2;
    }
}
