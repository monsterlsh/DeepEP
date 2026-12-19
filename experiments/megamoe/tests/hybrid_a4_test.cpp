// Exercise the actual AIV1 interval, wait, post and quiet code with host stubs.
// Device ordering, contention and performance still need an EP64 run.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#define __aicore__
#define __gm__
#define __ubuf__
#define DEEPEP_OPTIMIZED_MEGA_MOE_GMM2_COMBINE_H
#include "kernels/mega_moe/quantized/common/mega_moe_hybrid_schedule.hpp"

namespace opt = MegaMoeOptimizedImpl;

struct Tiling {
    uint32_t peerPutMode = 1, epWorldSize = 64, aicNum = 32, blockAivNum = 64;
    uint32_t h = 5120, hiddenDim = 4608, topK = 6, sharedExpertNum = 1;
    uint32_t moeExpertPerRank = 6, variableTokenCounts = 0, bs = 32;
    uint32_t dispatchRanksPerNode = 8, topkWeightsPrefetch = 1, numMaxTokensPerRank = 1024;
    uint32_t mGroupsPerWave = 8, earlyReduce = 0, hybridFeatures = 0;
};

using bfloat16_t = uint16_t;
constexpr uint32_t WAVE_COMBINE_META_INFO_TOKEN_CAPACITY = 1536, META_INFO_SIZE = 8, RANK_ID = 0;
constexpr uint32_t RowBytes = 5120 * sizeof(bfloat16_t);
constexpr uint32_t MaxRows = 640;
static uint8_t storage[MaxRows * RowBytes];
static int32_t tags[MaxRows * META_INFO_SIZE];
struct Params {
    struct { uint8_t* gmm2MmadResPtr = storage; int32_t* metaInfoPtr = tags; } workspaceInfo;
    struct { uint8_t* combineSendPtr = storage; } peermemInfo;
};

struct WaveCombineBufferConfig {};
struct MoeStageCommonConfig {};
template<class T> struct LocalTensor {
    std::array<T, 448> values{};
    T GetValue(uint32_t i) const { return values.at(i); }
    T* GetPhyAddr() { return values.data(); }
};
struct WaveCombineScratch { LocalTensor<int32_t> metaInfoTensor; };
namespace OptimizedAscendTimer {
enum Timing { AIV_COMBINE, AIV_COMBINE_ISSUE, AIV_COMBINE_WAIT };
}
struct OptimizedAscendTimerDevice {
    bool Enabled() const { return true; }
    void StartSpan(int) {}
    void EndSpan(int) {}
};
struct OptimizedAscendTimerWaitScope { OptimizedAscendTimerWaitScope(OptimizedAscendTimerDevice*, int) {} };
struct OptimizedAscendTimerTileScope {
    OptimizedAscendTimerTileScope(OptimizedAscendTimerDevice*, int, uint32_t, uint32_t, uint32_t) {}
};

static int waits;
static std::vector<std::pair<uint32_t, int>> sent;
static std::vector<uint32_t> quiet;
static void WaitUntilGmFlagAtLeast(int32_t* flag, int32_t required)
{
    assert(*flag >= required && required > 0 && waits == 0 && sent.empty());
    ++waits;
}
static void CombineWaveTokenRange(const MoeStageCommonConfig&, const WaveCombineBufferConfig&,
                                  WaveCombineScratch&, const Params&, uint8_t*, uint32_t first,
                                  uint32_t rows, uint32_t meta, uint32_t& seq)
{
    assert(waits == 1 && first == meta);
    for (uint32_t i = 0; i < rows; ++i) sent.emplace_back(first + i, -1);
    seq += rows;
}

#if ACLSHMEM_UDMA_SUPPORTED
constexpr int PIPE_MTE3 = 3, PIPE_S = 4, ACLSHMEMX_UDMA_ODR_RO = 0, ACLSHMEM_TRANSPORT_UDMA = 1;
struct aclshmemx_udma_op_config_t { uint32_t submit, reserved1, reserved2, ordering; };
struct aclshmemx_submit_state_t {};
static int aclshmemx_submit_t(aclshmemx_submit_state_t&) { return 1; }
static int aclshmemx_defer_t(aclshmemx_submit_state_t&) { return 0; }
struct DeviceState { int topo_list[64]{}; uint32_t qp_num = 1; };
static DeviceState* aclshmemi_get_state() { static DeviceState state; return &state; }
static DeviceState* aclshmemi_udma_qp_info_fetch() { return aclshmemi_get_state(); }
static uint32_t aclshmemi_udma_compute_slot(uint32_t peer, uint32_t) { return peer; }
struct Queue { uint32_t state_addr = 1, buf_addr = 1, depth = 16, wqe_size = 64; };
static Queue* aclshmemi_udma_get_qp_ctx(DeviceState*, uint32_t slot, uint32_t)
{
    static Queue queues[64];
    return &queues[slot];
}
static int32_t ReadGmByPassDCache(int32_t* ptr) { assert(waits == 1); return *ptr; }
namespace CombineImpl {
int LoadGmCombineTokenRoute(const Params&, uint32_t) { assert(false); return 0; }
int GetCombineDstRowIndex(int, const Params&) { assert(false); return 0; }
}
template<class T, int Pipe, const aclshmemx_udma_op_config_t& Op, class... Args>
void aclshmemx_udma_qp_put_nbi(uint8_t* dst, uint8_t* src, uint8_t*, uint32_t bytes, uint32_t peer, Args...)
{
    assert(waits == 1 && dst == src && bytes == RowBytes);
    sent.emplace_back(static_cast<uint32_t>((src - storage) / RowBytes), static_cast<int>(peer));
}
static void aclshmemx_udma_qp_quiet(uint32_t peer, uint32_t qp)
{
    assert(qp == 0U);
    quiet.push_back(peer);
}
#endif

#include "kernels/mega_moe/quantized/stage/mega_moe_peer_combine.hpp"

static void CheckFeatures()
{
    Tiling t;
    constexpr auto requested = opt::HYBRID_SKIP_EMPTY | opt::HYBRID_QUIET_OVERLAP;
    for (auto experts : {6U, 7U}) for (auto bs : {1U, 32U, 64U, 128U, 256U, 257U, 512U, 1024U}) {
        for (auto early : {0U, 1U}) for (auto peer : {0U, 1U}) for (bool a4 : {false, true}) {
            t.moeExpertPerRank = experts;
            t.bs = bs;
            t.earlyReduce = early;
            t.peerPutMode = peer;
            t.hybridFeatures = opt::SelectHybridFeatures(t, a4, requested);
            assert(opt::HybridSkipEmpty(t) == (a4 && peer && bs == 32));
            assert(opt::HybridQuietOverlap(t) == (a4 && peer && early && bs > 256));
            assert(opt::SelectHybridFeatures(t, a4, 0U) == 0U);
        }
    }
    t.epWorldSize = 32;
    assert(opt::SelectHybridFeatures(t, true, requested) == 0);
}

static uint32_t CheckSlice(const LocalTensor<int32_t>& prefix, uint32_t job, uint32_t expert,
                           uint32_t first, uint32_t rows, uint32_t mask, bool deferred)
{
    std::vector<std::pair<uint32_t, int>> expected;
    uint32_t posted = 0, mte = 0;
    for (uint32_t i = first; i < first + rows; ++i) {
        const auto begin = prefix.values.begin() + expert * 64;
        const uint32_t peer = std::upper_bound(begin, begin + 64, static_cast<int32_t>(i)) - begin;
        assert(peer < 64);
        if (peer % 32 != job) continue;
        const uint32_t bit = 1U << (peer / 32U);
        const bool queue = (mask & bit) != 0;
        expected.emplace_back(i, queue ? static_cast<int>(peer) : -1);
        if (queue) posted |= bit;
        else ++mte;
    }
    sent.clear();
    waits = 0;
    // An empty, deferred owner must not read the still-unpublished counter.
    int32_t ready = expected.empty() && deferred ? 0 : 20;
    uint32_t seq = 11;
    WaveCombineScratch scratch{};
    OptimizedAscendTimerDevice timer{};
    if (!deferred) opt::WaitFlashSliceReady(&ready, 20, timer);
    const uint32_t actual = opt::SendFlashPeerSlice({}, {}, prefix, job, mask, expert, first, rows,
                                                   {}, scratch, seq, timer, deferred ? &ready : nullptr, 20);
    assert(waits == int(!deferred || !expected.empty()));
    assert(actual == posted && sent == expected && seq == 11 + mte);
    return actual;
}

static void CheckRoutes(const std::vector<uint32_t>& counts, uint32_t split, int expectedEmpty)
{
    LocalTensor<int32_t> prefix{};
    std::partial_sum(counts.begin(), counts.end(), prefix.values.begin());
    assert(prefix.values[counts.size()-1] <= static_cast<int32_t>(MaxRows));
    for (uint32_t mask = 0; mask < (ACLSHMEM_UDMA_SUPPORTED ? 4U : 1U); ++mask) {
        int empty = 0;
        for (uint32_t job = 0; job < 32; ++job) {
            uint32_t posted = 0, first = 0;
            for (uint32_t e = 0; e < counts.size()/64; ++e) {
                uint32_t end = prefix.GetValue(e * 64 + 63);
                while (first < end) {
                    const auto n = std::min(split, end-first);
                    const auto reference = CheckSlice(prefix, job, e, first, n, mask, false);
                    const auto candidate = CheckSlice(prefix, job, e, first, n, mask, true);
                    assert(reference == candidate);
                    empty += (waits == 0);
                    posted |= candidate;
                    first += n;
                }
            }
            quiet.clear();
            OptimizedAscendTimerDevice timer;
            opt::QuietFlashPeerQueues(job, posted, timer);
            std::vector<uint32_t> expected;
            if (posted & 1) expected.push_back(job);
            if (posted & 2) expected.push_back(job+32);
            assert(quiet == expected);
        }
        if (expectedEmpty >= 0) assert(empty == expectedEmpty);
    }
}

int main()
{
    CheckFeatures();
    for (uint32_t row = 0; row < MaxRows; ++row)
        tags[row*META_INFO_SIZE] = static_cast<int32_t>(0x80000000U | row);
    for (const auto experts : {6U, 7U}) {
        for (const auto bs : {32U, 64U}) {
            std::vector<uint32_t> counts(experts*64);
            for (uint32_t i = 0; i < bs*6; ++i) ++counts[(i % experts)*64 + i/(bs*6/64)];
            CheckRoutes(counts, 256, bs == 64 ? 0 : (experts == 6 ? 96 : 64));
        }
    }
    // Empty experts, local and remote-only slices, both banks and clipped edges.
    std::vector<uint32_t> skew(7*64);
    skew[0] = 1;
    skew[63] = 5;
    skew[3*64 + 1] = 270;
    skew[3*64 + 33] = 64;
    skew[6*64 + 32] = 30;
    CheckRoutes(skew, 256, -1);
    CheckRoutes(skew, 19, -1);
    CheckRoutes(std::vector<uint32_t>(6*64), 256, 0);
}
