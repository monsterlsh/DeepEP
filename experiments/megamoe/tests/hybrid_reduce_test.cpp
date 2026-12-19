// Exercise the AIV code's real probe, skip, prefetch and drain loops.
// Record slot ownership and event balance, not NPU timing or DMA visibility.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "kernels/mega_moe/quantized/stage/mega_moe_sentinel.hpp"
#include "kernels/mega_moe/quantized/stage/mega_moe_combine_rms.hpp"
#define __DAV_C310__ 1
#define __aicore__
#define __ubuf__
#define __gm__
#define MEGA_MOE_MXFP8_UTILS_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_UTILS_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_FUSED_HPP

using bfloat16_t = uint16_t;
using TEventID = uint32_t;
enum { AIC, AIV, g_coreType = AIV, PIPE_V, PIPE_ALL, COMBINE_NO_QUANT, GROUPED_MATMUL_MODE_A8W4 };
enum { EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3 };
enum { SYNC_EVENT_ID0, SYNC_EVENT_ID1, SYNC_EVENT_ID2, SYNC_EVENT_ID3 };
enum class HardEvent { MTE2_S, MTE2_V, MTE3_MTE2, MTE3_V, S_V, V_MTE2, V_MTE3, V_S };
enum class TPosition { VECCALC };
enum class RoundMode { CAST_NONE, CAST_RINT };
namespace AscendC { enum class CacheMode { CACHE_MODE_DISABLE }; }
namespace Std { template <typename T, typename U> using IsSame = std::is_same<T, U>; }
namespace Ops::Base { uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; } }
uint32_t Min(uint32_t a, uint32_t b) { return std::min(a, b); }

constexpr uint32_t H = 5120, K = 6, S = H * (K + 1), L1_TILE_M_256 = 256, INT_CACHELINE = 16;
constexpr uint32_t RANK_SYNC_COUNTER_OFFSET_BYTES = 0, RANK_SYNC_COUNTER_SLOT_BYTES = 64;
constexpr uint32_t first = 1008, rows = 16;
struct AivJobContext { uint32_t jobIndex = 63, totalJobs = 64; };
struct WorkRange { uint32_t start, count; };
WorkRange TilingByJobContext(uint32_t, uint32_t index, uint32_t jobs, uint32_t)
{
    assert(index == 63 && jobs == 64);
    return {first, rows};
}
struct MegaMoeUnpermuteBufferConfig {
    int32_t inputBufferCount = 6, tokensPerBatch = rows;
    uint32_t bf16SlotElementCount = H, fp32SlotElementCount = H;
    uint32_t topKWeightsBufferBytes = rows * K * 4, topKWeightsConversionBufferBytes = 0;
};
struct MoeStageCommonConfig { uint32_t tokenNum = 1024, tokenHiddenDim = H, topK = K, sharedExpertNum = 1; };
struct MegaMoeOptimizedTilingData {
    uint32_t topkWeightsPrefetch = 1, variableTokenCounts = 0, groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
    uint32_t numMaxTokensPerRank = 1024, earlyReduce = 1, topK = K, h = H, hybridFeatures = 0;
};
bfloat16_t input, output, shared;
int32_t counter;
struct PeermemInfo { bfloat16_t* combineSendPtr = &input; uint8_t* rankSyncInWorldPtr = nullptr; };
struct Params {
    MegaMoeOptimizedTilingData* tilingData;
    PeermemInfo peermemInfo{};
    struct { bfloat16_t* sharedExpertResultPtr = &shared; int32_t* sharedExpertGmm2TileCounterPtr = &counter; } workspaceInfo{};
    void *probsGmAddr = nullptr, *expertIdxGmAddr = nullptr, *rmsWeight = nullptr, *y2GmAddr = &output;
    float rmsEps = 0;
};
struct Policy { uint32_t gmm2TileN = 256; };
Policy SelectSharedExpertPolicy(bool, uint32_t, uint32_t) { return {}; }
int32_t* GetCombineSyncCounterAddress(int32_t* p, uint32_t group) { assert(group == 3); return p; }
int32_t ReadGmByPassDCache(int32_t* p) { return *p; }
void WaitUntilGmFlagEquals(int32_t* p, int32_t n) { assert(*p == n); }

struct Record {
    uint32_t ready, late, pending, peak, ubLimit;
    bool after, fused;
    bool flags[8][8];
    uint32_t probes[rows], routed[rows], sharedReads[rows], writes[rows];
    struct { uint32_t token; bool live, shared, reduced; } slots[3];
} rec;

template <HardEvent e> void SetFlag(TEventID id)
{
    auto& flags = rec.flags[static_cast<int>(e)];
    assert(id < 8 && !flags[id]);
    flags[id] = true;
    if (e == HardEvent::MTE2_V && rec.after)
        rec.peak = std::max(rec.peak, static_cast<uint32_t>(std::count(flags, flags + 8, true)));
}
template <HardEvent e> void WaitFlag(TEventID id)
{
    auto& flags = rec.flags[static_cast<int>(e)];
    assert(id < 8 && flags[id]);
    flags[id] = false;
}
template <HardEvent e, int id> void SyncFuncStatic() { SetFlag<e>(id); WaitFlag<e>(id); }
template <int> void PipeBarrier() {}

alignas(64) uint8_t ub[256 * 1024];
template <typename T> struct LocalTensor {
    uint32_t offset = 0;
    LocalTensor() = default;
    LocalTensor(TPosition, uint32_t off, uint32_t n) : offset(off) { assert(off + n * sizeof(T) <= sizeof(ub)); }
    LocalTensor operator[](uint32_t n) const { return {TPosition::VECCALC, offset + n * uint32_t(sizeof(T)), 0}; }
    T* GetPhyAddr() const { return reinterpret_cast<T*>(ub + offset); }
    T GetValue(uint32_t) const { return std::is_same_v<T, uint32_t> ? rec.pending : 1; }
};
template <typename T> struct GlobalTensor {
    T* base = nullptr;
    uint64_t offset = 0;
    void SetGlobalBuffer(T* p) { base = p; }
    void SetL2CacheHint(AscendC::CacheMode) {}
    T GetValue(uint64_t) const { return 0; }
    GlobalTensor operator[](uint64_t i) const { return {base, offset + i}; }
};
void DataCopy(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint32_t n)
{
    const bool route = src.base == &input;
    const uint32_t token = src.offset / (route ? K * H : H) - first;
    assert((route || src.base == &shared) && token < rows && !rec.writes[token]);
    if (rec.after) {
        assert(dst.offset + n * 2 <= rec.ubLimit);
        if (route) rec.routed[token] += n / H;
        else ++rec.sharedReads[token];
        if (!rec.fused) return;
    }
    const uint32_t id = dst.offset / (S * 2);
    assert(id < 3);
    auto& slot = rec.slots[id];
    if (route) {
        assert(!slot.live && n == K * H && dst.offset == id * S * 2);
        slot = {token, true, false, false};
        if (!rec.after) ++rec.probes[token];
    } else {
        assert(slot.live && slot.token == token && n == H && dst.offset == (id * S + K * H) * 2);
        slot.shared = true;
    }
}
void DataCopy(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, uint32_t n)
{
    const uint32_t token = dst.offset / H - first;
    assert(dst.base == &output && token < rows && n == H && rec.writes[token]++ == 0);
    if (!rec.after || rec.fused) {
        auto& slot = rec.slots[src.offset / (S * 2)];
        assert(slot.live && slot.token == token && slot.reduced);
        slot.live = false;
    }
}
void DataCopy(GlobalTensor<uint32_t>, LocalTensor<uint32_t>, uint32_t) { assert(false); }
template <typename T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, std::array<uint32_t, 5> desc,
                                      std::array<uint32_t, 4>)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) DataCopy(dst, src, desc[0] * desc[1] / 2);
    else assert(false);
}
void Duplicate(LocalTensor<float>, float, uint32_t) {}
template <typename... T> void Cast(T...) {}
template <typename... T> void Add(T...) {}
template <typename... T> void Muls(T...) {}
void FillCombineSentinel(uint32_t*, uint32_t) { assert(false); }
template <uint32_t> void FlashRmsCombineVf(bfloat16_t*, uint32_t, float*) { assert(false); }
template <uint32_t> void FlashRmsNormVf(bfloat16_t*, bfloat16_t*, float, float*) { assert(false); }
void CheckCombineTile(bfloat16_t*, uint32_t n, uint32_t*)
{
    auto& slot = rec.slots[0];
    assert(!rec.after && slot.live && slot.shared && n == K * H);
    const uint32_t ready = rec.ready | (rec.probes[slot.token] == 2 ? rec.late : 0U);
    rec.pending = (ready & (1U << slot.token)) == 0U;
    if (rec.pending) slot.live = false;
}
template <bool hasShared, bool alreadyWeighted = false> void WeightedUnpermuteVf(bfloat16_t* ptr, float*, uint32_t k, uint32_t h)
{
    auto& slot = rec.slots[(reinterpret_cast<uint8_t*>(ptr) - ub) / (S * 2)];
    assert(hasShared && k == K && h == H && slot.live && slot.shared && !slot.reduced);
    slot.reduced = true;
}

#include "kernels/mega_moe/quantized/stage/mega_moe_unpermute.hpp"
using namespace MegaMoeOptimizedImpl;

void run(uint32_t features, uint32_t ready, uint32_t late = 0, int buffers = 6, int batch = rows,
         bool sharedReady = true, bool early = true)
{
    rec = {};
    rec.ready = ready;
    rec.late = late;
    rec.ubLimit = (buffers + 1) * H * 6;
#ifdef DEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE
    rec.fused = true;
#endif
    counter = sharedReady ? H / 256 : 0;
    MegaMoeOptimizedTilingData plan;
    plan.hybridFeatures = features;
    plan.earlyReduce = early;
    Params params{&plan};
    TokenUnpermuteConfig context{};
    context.fullTokenChunkJobCount = 64;
    context.fullTokenChunkConfig.inputBufferCount = buffers;
    context.fullTokenChunkConfig.tokensPerBatch = batch;
    MoeStageCommonConfig common;
    const auto done = ReduceReadyPrefix(context, common, params);
    uint32_t expected = 0, firstPass = 0, retry = 0;
    if (early && sharedReady) {
        if (features & HYBRID_WINDOW) {
            // First adjacent pair of missing bits limits the inspected prefix.
            const uint32_t all = (1U << rows) - 1U;
            const uint32_t missing = all ^ ready;
            const uint32_t pairs = missing & (missing >> 1U);
            firstPass = pairs ? ((pairs & -pairs) << 2U) - 1U : all;
            expected = ready & firstPass;
            if (!pairs && __builtin_popcount(missing) <= 4) {
                bool lastMiss = false;
                for (uint32_t left = missing; left; left &= left - 1U) {
                    const uint32_t bit = left & -left;
                    retry |= bit;
                    if (lastMiss && !(late & bit)) break;
                    lastMiss = !(late & bit);
                }
                expected |= retry & late;
            }
        } else {
            for (uint32_t i = 0; i < rows && (ready & (1U << i)); ++i) expected |= 1U << i;
        }
    }
    assert(done.mask == ((features & HYBRID_WINDOW) ? expected : 0U));
    assert(done.count == static_cast<uint32_t>(__builtin_popcount(expected)));
    for (uint32_t i = 0; i < rows; ++i) {
        assert(rec.writes[i] == ((expected >> i) & 1U));
        if (!early || !sharedReady) assert(rec.probes[i] == 0);
        else if (features & HYBRID_WINDOW) {
            assert(rec.probes[i] == ((firstPass >> i) & 1U) + ((retry >> i) & 1U));
        } else {
            assert(rec.probes[i] == (i <= done.count));
        }
    }

    auto finish = [&](EarlyReduction completed, uint32_t mask) {
        rec.after = true;
        counter = H / 256;
        TokenUnpermuteScratch scratch;
        const auto cfg = CreateTokenUnpermuteBuffers<float, COMBINE_NO_QUANT>(context, H, scratch);
        UnpermuteTokens<COMBINE_NO_QUANT, float, false, 256>(context, common, params, scratch, cfg, completed);
        for (uint32_t i = 0; i < rows; ++i) {
            const bool pending = !(mask & (1U << i));
            assert(rec.writes[i] == 1 && rec.routed[i] == pending * K && rec.sharedReads[i] == pending);
        }
        const bool triple = rec.fused && (features & HYBRID_TRIPLE) && buffers == 6 && batch == rows &&
                            rows - completed.count >= 3;
        assert(rec.peak == (completed.count == rows ? 0U : triple ? 3U : 1U));
        for (const auto& slot : rec.slots) assert(!slot.live);
        for (const auto& pipe : rec.flags) for (bool pending : pipe) assert(!pending);
    };
    finish(done, expected);
    // Keep exhaustive post-handshake coverage even for completion masks
    // which the new early stop makes unreachable during a real probe.
    if ((features & HYBRID_WINDOW) && expected != ready) {
        rec.peak = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            rec.writes[i] = (ready >> i) & 1U;
            rec.routed[i] = rec.sharedReads[i] = 0;
        }
        finish({static_cast<uint32_t>(__builtin_popcount(ready)), ready}, ready);
    }
}

int main()
{
    constexpr auto both = HYBRID_WINDOW | HYBRID_TRIPLE;
    for (uint32_t mask = 0; mask < (1U << rows); ++mask) run(both, mask);
    run(both, 0x0000, 0xffff);                 // only two probes, no retry
    run(both, 0xfff3, 0x000c);                 // stop after the first two misses
    run(both, 0xffaa, 0x0044);                 // retry misses reset after a late success
    run(both, 0xffaa, 0x0050);                 // stop after two failed retries
    run(both, 0xfeaa, 0x0155);                 // no retry if five tokens are missing
    run(both, 0xaaaa, 0, 5);                   // insufficient UB for three full slots
    run(both, 0x5555, 0, 6, 5);                // short weight batches, including the tail
    run(both, 0xffff, 0, 6, rows, false);      // shared output not yet published
    run(both | HYBRID_PREWEIGHTED, 0xabab);
    run(HYBRID_PREWEIGHTED, 0xffff, 0, 6, rows, true, false);
    run(HYBRID_WINDOW, 0xabab);
    run(HYBRID_TRIPLE, 0xffff, 0, 6, rows, true, false);
    run(HYBRID_TRIPLE, 0xf0ff);                // prefix shifted before issuing three loads
    run(0U, 0xafff);
    run(0U, 0xffff);
}
