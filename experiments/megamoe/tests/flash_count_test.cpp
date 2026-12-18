// Host regression tests for MegaMoE input readiness and SymmBuffer reuse.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_peermem.hpp"

namespace opt = MegaMoeOptimizedImpl;
namespace legacy = MegaMoeImpl;

template <typename T>
T Shape(uint32_t experts, uint32_t bs)
{
    T t{};
    t.moeExpertPerRank = experts;
    t.bs = bs;
    t.numMaxTokensPerRank = 1025;
    t.epWorldSize = 64;
    t.aicNum = 32;
    t.blockAivNum = 64;
    t.h = 5120;
    t.hiddenDim = 2 * 2304;
    t.topK = 6;
    t.sharedExpertNum = 1;
    t.topkWeightsPrefetch = 1;
    t.groupedMatmulMode = opt::GROUPED_MATMUL_MODE_A8W4;
    t.topoType = opt::TOPO_TYPE_MTE;
    return t;
}

void CheckFlashPolicy(uint32_t experts)
{
    for (uint32_t bs : {1U, 256U, 257U, 512U, 1024U, 1025U}) {
        auto t = Shape<MegaMoeOptimizedTilingData>(experts, bs);
        assert(opt::FlashDenseCounts(&t) == (bs > 256 && bs <= 1024));
        assert(opt::UsePrefillCountEpoch(&t) == opt::FlashDenseCounts(&t));
        assert(opt::FlashCompactPair(&t) == (bs <= 256));
        auto fallback = [](auto other) {
            assert(!opt::FlashDenseCounts(&other) && !opt::FlashCompactPair(&other));
            assert(!opt::UsePrefillCountEpoch(&other));
        };
        auto other = t;
        other.sharedExpertNum = 0;
        fallback(other);
        assert(opt::UseDecodeRailRouting(&other) == (bs <= 256));
        assert(opt::SelectInputPreparationMode(true, 0, bs) ==
               (bs <= 256 ? opt::InputPreparationMode::CountEpoch : opt::InputPreparationMode::AllAivRankBarrier));
        other = t;
        other.hiddenDim = 2 * 2048;
        fallback(other);
        other = t;
        other.blockAivNum = 48;
        fallback(other);
        other = t;
        other.variableTokenCounts = 1;
        fallback(other);
        other = t;
        other.groupedMatmulMode = opt::GROUPED_MATMUL_MODE_A4W4;
        fallback(other);
        other.sharedExpertNum = 0;
        fallback(other);
    }
}

void CheckCompatibleRanks(uint32_t n)
{
    static_assert(sizeof(MegaMoeTilingData) == 224 && sizeof(MegaMoeOptimizedTilingData) == 224);
    for (uint32_t bs : {1U, 256U, 257U, 512U, 1024U, 1025U}) {
        auto optRank = Shape<MegaMoeOptimizedTilingData>(n, bs);
        auto legacyRank = Shape<MegaMoeTilingData>(n, bs);
        optRank.topkWeightsPrefetch = legacyRank.topkWeightsPrefetch = 0;
        assert(!opt::FlashCompactPair(&optRank) && !opt::FlashDenseCounts(&optRank));
        assert(opt::UseDecodeRailRouting(&optRank) == legacy::UseDecodeRailRouting(&legacyRank));
        assert(opt::UsePrefillCountEpoch(&optRank) == legacy::UsePrefillCountEpoch(&legacyRank));
        assert(opt::CalcQuantTokenScaleBytes(5120, 1, false) ==
               legacy::CalcQuantTokenScaleBytes(5120, 1, 6, false));
        // Shared BF16 may be evaluated in Torch on one rank and in-kernel on another.
        auto external = optRank;
        external.externalSharedExperts = 1;
        external.sharedExpertNum = 0;
        for (uint32_t world : {8U, 16U, 32U, 64U}) {
            optRank.epWorldSize = external.epWorldSize = legacyRank.epWorldSize = world;
            optRank.moeExpertPerRank = external.moeExpertPerRank = legacyRank.moeExpertPerRank = 64U * n / world;
            optRank.topkWeightsPrefetch = external.topkWeightsPrefetch = 0;
            assert(opt::UsePrefillCountEpoch(&external) == legacy::UsePrefillCountEpoch(&legacyRank));
            optRank.topkWeightsPrefetch = external.topkWeightsPrefetch = 1;
            assert(opt::UsePrefillCountEpoch(&external) == opt::UsePrefillCountEpoch(&optRank));
            assert(opt::FlashCompactPair(&external) == opt::FlashCompactPair(&optRank));
            assert(opt::FlashDenseCounts(&external) == opt::FlashDenseCounts(&optRank));
        }
    }
}

void CheckDirectPrefill()
{
    for (uint32_t world : {4U, 8U, 16U, 24U, 32U, 64U, 128U}) {
        for (uint32_t bs : {1U, 256U, 257U, 512U, 1024U, 1025U}) {
            auto t = Shape<MegaMoeOptimizedTilingData>(12, bs);
            auto old = Shape<MegaMoeTilingData>(12, bs);
            t.epWorldSize = old.epWorldSize = world;
            t.h = old.h = 7168;
            t.hiddenDim = old.hiddenDim = 6144;
            t.topK = old.topK = 8;
            const bool eligible = (world == 8 || world == 16 || world == 32) && bs > 256 && bs <= 1024;
            for (uint32_t shared : {0U, 1U, 2U}) {
                t.sharedExpertNum = old.sharedExpertNum = shared;
                assert(opt::UsePrefillCountEpoch(&t) == (eligible && shared != 0));
                assert(legacy::UsePrefillCountEpoch(&old) == opt::UsePrefillCountEpoch(&t));
                assert(!opt::FlashDenseCounts(&t) && !opt::FlashCompactPair(&t));
                if (opt::UsePrefillCountEpoch(&t)) {
                    assert(!opt::UseDecodeRailRouting(&t) && !legacy::UseDecodeRailRouting(&old));
                    assert(opt::SelectInputPreparationMode(true, shared, bs) ==
                           opt::InputPreparationMode::Aiv1RouteOverlap);
                }
            }
            t.variableTokenCounts = 1;
            assert(!opt::UsePrefillCountEpoch(&t));
            t.variableTokenCounts = 0;
            t.topoType = old.topoType = legacy::TOPO_TYPE_URMA;
            assert(!opt::UsePrefillCountEpoch(&t) && !legacy::UsePrefillCountEpoch(&old));
            t.topoType = old.topoType = opt::TOPO_TYPE_MTE;
            for (auto mode : {opt::GROUPED_MATMUL_MODE_GENERAL, opt::GROUPED_MATMUL_MODE_A4W4}) {
                t.groupedMatmulMode = old.groupedMatmulMode = mode;
                assert(!opt::UsePrefillCountEpoch(&t) && !legacy::UsePrefillCountEpoch(&old));
            }
        }
    }
}

void CheckEpochWrap()
{
    using namespace MegaMoeCountEpoch;
    for (uint32_t counter : {0U, 1U, 126U, 127U, 128U, 255U}) {
        assert(ArrivalEpoch(counter, false) == ArrivalEpoch(counter + 1, true));
        assert(ArrivalEpoch(counter, false) != ArrivalEpoch(counter, true));
    }
    // Leave one source late after 63 intervening launches in the other layout.
    const auto first = ArrivalEpoch(1, true);
    assert(first == ArrivalEpoch(129, true));
    assert(RailMarker(0) != 0 && RailMarker(0) != RailMarker(128));
    assert(RailMarker(126) != RailMarker(254));
    for (uint32_t world : {4U, 8U, 16U, 24U, 32U, 64U, 128U}) {
        for (uint32_t n : {1U, 6U, 7U, 8U, 12U, 14U, 28U, 48U}) {
            const uint32_t stride = opt::CalcMteExpertCountRankStride(n);
            assert(NeedsCountPaddingClear(world, 1U, n, stride) == (n != stride));
            assert(NeedsCountPaddingClear(world, 0U, n, stride) == (n != stride));
            for (bool rail : {false, true}) {
                std::vector<uint32_t> slots(world * stride, first);
                for (uint32_t src = 0; src < world; ++src) {
                    for (uint32_t e = 0; e < n; ++e) {
                        slots[rail ? src * stride + e : e * world + src] = ArrivalEpoch(127, true);
                    }
                }
                for (uint32_t src = 0; src < world; ++src) {
                    const auto start = InactiveCountStart(src, world, n, stride, rail);
                    for (uint32_t j = 0; j < stride - n; ++j) {
                        assert(slots.at(start + j) == first);
                        slots[start + j] = 0;
                    }
                }
                assert(std::find(slots.begin(), slots.end(), first) == slots.end());
            }
        }
    }
}

void CheckLateSource(uint32_t world, uint32_t n, uint32_t shared)
{
    using namespace MegaMoeCountEpoch;
    auto t = Shape<MegaMoeOptimizedTilingData>(n, 1);
    auto old = Shape<MegaMoeTilingData>(n, 1);
    t.epWorldSize = old.epWorldSize = world;
    t.sharedExpertNum = old.sharedExpertNum = shared;
    const uint32_t stride = opt::CalcMteExpertCountRankStride(n);
    assert(stride == legacy::CalcMteExpertCountRankStride(n));
    const uint32_t late = world - 1U;  // rank zero does not relay this source
    for (bool optimized : {false, true}) {
        std::vector<uint32_t> slots(world * stride, 0);
        for (uint32_t round = 0; round <= 64; ++round) {
            // Reuse the same count window for BS1, 63 x BS257, BS1.
            t.bs = old.bs = round == 0 || round == 64 ? 1 : 257;
            const bool rail = optimized ? opt::UseDecodeRailRouting(&t) : legacy::UseDecodeRailRouting(&old);
            const bool dense = optimized && opt::FlashDenseCounts(&t);
            const uint32_t epoch = ArrivalEpoch(2 * round, false);
            if (NeedsCountPaddingClear(world, t.sharedExpertNum, n, stride)) {
                for (uint32_t src = 0; src < world; ++src) {
                    const auto start = InactiveCountStart(src, world, n, stride, rail);
                    std::fill_n(slots.begin() + start, stride - n, 0U);
                }
            }
            for (uint32_t src = 0; src < world; ++src) {
                if (round == 64 && src == late) continue;
                for (uint32_t e = 0; e < n; ++e) {
                    const auto slot = rail ? src * stride + e : (dense ? src * n + e : e * world + src);
                    slots.at(slot) = epoch;
                }
            }
            if (round == 64) {
                for (uint32_t e = 0; e < n; ++e) {
                    // No count may pass the epoch test before the late source publishes.
                    assert(slots.at(late * stride + e) != epoch);
                }
            }
        }
    }
}

void CheckReuse(uint32_t experts)
{
    auto t = Shape<MegaMoeOptimizedTilingData>(experts, 257);
    auto old = Shape<MegaMoeTilingData>(experts, 257);
    t.topkWeightsPrefetch = old.topkWeightsPrefetch = 0;
    const auto capacity = t.numMaxTokensPerRank;
    const auto bytes = opt::CalcPeermemLeastSize({capacity, 6, 5120, experts, 64, 2, 1});
    const auto legacyBytes = legacy::CalcPeermemLeastSize(
        {capacity, 6, 5120, experts, 64, 2, 1, false, false, legacy::TOPO_TYPE_MTE});
    std::vector<uint8_t> buffer(std::max(bytes, legacyBytes));
    const opt::PeermemInfo prefill(buffer.data(), &t);
    const legacy::PeermemInfo oldPrefill(buffer.data(), &old);
    assert(!prefill.railTopkIdsRecvPtr && !oldPrefill.railTopkIdsRecvPtr);
    assert(prefill.quantTokenScalePtr == oldPrefill.quantTokenScalePtr);
    const auto combineBytes = capacity * 6U * 5120U * 2U;
    assert(prefill.combineSendPtr == oldPrefill.combineSendPtr);
    auto weighted = t;
    weighted.topkWeightsPrefetch = 1;
    const opt::PeermemInfo flash(buffer.data(), &weighted);
    assert(flash.combineSendPtr + combineBytes == buffer.data() + bytes);
    assert(oldPrefill.combineSendPtr + combineBytes == buffer.data() + legacyBytes);

    // A valid FP8 payload can look like six current-epoch zero counts for
    // source 48 in the old E384 layout. Leave that source unpublished.
    for (uint32_t i = 3; i < 5120; i += 4) prefill.quantTokenScalePtr[i] = 0x83;
    for (uint32_t bs : {1U, 256U, 257U, 256U, 1024U, 1025U, 1U}) {
        t.bs = old.bs = bs;
        const opt::PeermemInfo current(buffer.data(), &t);
        const legacy::PeermemInfo other(buffer.data(), &old);
        assert(current.expertCountRecvPtr == prefill.expertCountRecvPtr);
        assert(current.expertCountRecvPtr == other.expertCountRecvPtr);
        assert(current.quantTokenScalePtr == prefill.quantTokenScalePtr);
        assert(current.quantTokenScalePtr == other.quantTokenScalePtr);
        assert(current.combineSendPtr == prefill.combineSendPtr);
        assert(other.combineSendPtr == oldPrefill.combineSendPtr);
        assert(current.railTopkIdsRecvPtr == other.railTopkIdsRecvPtr);
        if (bs <= 256) {
            assert(current.railTopkIdsRecvPtr == current.expertCountRecvPtr + 64 * 32);
            assert(current.railTopkIdsRecvPtr + opt::CalcRailTopkIdsRecvSize(&t) == current.quantTokenScalePtr);
            for (uint32_t e = 0; e < experts; ++e) {
                assert(current.expertCountRecvPtr[48 * 32 + e * 4 + 3] != 0x83);
            }
        } else {
            assert(!current.railTopkIdsRecvPtr);
        }
    }
}

int main()
{
    CheckDirectPrefill();
    CheckEpochWrap();
    for (uint32_t world : {8U, 16U, 32U, 64U}) {
        for (uint32_t experts : {384U, 448U}) {
            for (uint32_t shared : {0U, 1U}) {
                CheckLateSource(world, experts / world, shared);
            }
        }
    }
    for (uint32_t experts : {6U, 7U}) {
        CheckFlashPolicy(experts);
        CheckCompatibleRanks(experts);
        CheckReuse(experts);
    }
}
