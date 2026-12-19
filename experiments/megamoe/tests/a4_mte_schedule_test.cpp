// Exercise the device wave cursor and host/device workspace layout. No DMA is emulated.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/mega_moe/quantized/common/mega_moe_wave_schedule.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_workspace.hpp"

namespace opt = MegaMoeOptimizedImpl;

static MegaMoeOptimizedTilingData Shape(uint32_t world, uint32_t experts, uint32_t shared)
{
    MegaMoeOptimizedTilingData t{};
    t.groupedMatmulMode = opt::GROUPED_MATMUL_MODE_A4W4;
    t.bs = 512;
    t.numMaxTokensPerRank = 1024;
    t.epWorldSize = world;
    t.moeExpertPerRank = experts / world;
    t.sharedExpertNum = shared;
    t.aicNum = 32;
    t.blockAivNum = 64;
    t.topK = 6;
    t.h = 5120;
    t.hiddenDim = 4608;
    t.maxOutputSize = 769;
    t.topkWeightsPrefetch = 1;
    return t;
}

static void CheckLayout(uint8_t* base, MegaMoeOptimizedTilingData t)
{
    assert(opt::SelectA4MteSchedule(t) == 0U);
    const opt::WorkspaceInfo original(base, &t);
    for (uint8_t mask = 0; mask < 8; ++mask) {
        t.a4MteSchedule = mask;
        const auto flags = opt::SelectA4MteSchedule(t);
        assert(flags == (t.sharedExpertNum ? mask : (mask & 3U)));
        const opt::WorkspaceInfo w(base, &t);
        const bool overlap = t.sharedExpertNum && (mask & 4U);
        const auto line = opt::INT_CACHELINE * sizeof(int32_t);
        const auto delta = overlap ? t.aicNum * line : 0U;
        assert(w.workspaceSize == original.workspaceSize + static_cast<int64_t>(delta));
        assert(w.flagResetElementCount == original.flagResetElementCount + delta / sizeof(int32_t));
        assert((w.flagSharedActivationDonePtr != nullptr) == overlap);
        assert(w.gmm2ReadyPtr && w.gmm2ReadyPtr == original.gmm2ReadyPtr);
        auto* end = w.flagActivationToGmm2Ptr + w.flagResetElementCount * sizeof(int32_t);
        assert(end <= w.gmm2MmadResPtr);
        // Distinct cache lines for four possible M256 starts per local expert.
        const auto groups = (t.maxOutputSize + 255U) / 256U;
        assert(w.gmm2ReadyPtr + groups * t.moeExpertPerRank * line <= end - delta);
        if (overlap) {
            assert(w.flagSharedActivationDonePtr + delta == end);
            assert(w.flagSharedActivationDonePtr >= w.sharedExpertGmm2TileCounterPtr + 2 * line);
        }
        // Model repeated launches using the actual reset start and length.
        std::fill(w.gmm2ReadyPtr, end, 0x5a);
        std::fill(w.flagActivationToGmm2Ptr, end, 0);
        assert(std::all_of(w.gmm2ReadyPtr, end, [](uint8_t x) { return x == 0; }));
    }
}

static void CheckWaves(const std::vector<uint32_t>& counts, uint32_t groups)
{
    opt::ExpertTokenPosition reference{}, split{};
    bool first = true;
    while (reference.expertIdx < counts.size()) {
        const auto start = reference.globalTokenIndex;
        uint32_t normalUsed = 0, splitUsed = 0;
        auto advance = [&](opt::ExpertTokenPosition& position, uint32_t limit, uint32_t& used) {
            while (opt::HasWaveCapacity(position, counts.size(), used, limit)) {
                opt::AdvanceExpertTokenPositionInWave<256>(counts[position.expertIdx], limit, used, position);
            }
        };
        advance(reference, groups, normalUsed);
        if (opt::IssueA4LeadingGroup(2, start, groups)) {
            assert(first && groups > 1);
            advance(split, 1, splitUsed);
            const auto it = std::find_if(counts.begin(), counts.end(), [](auto n) { return n != 0; });
            const auto rows = it == counts.end() ? 0U : std::min(*it, 256U);
            assert(split.globalTokenIndex == rows);
            assert(splitUsed == (rows > 0 ? 1U : 0U));
        }
        advance(split, groups, splitUsed);
        assert(splitUsed == normalUsed);
        assert(split.expertIdx == reference.expertIdx);
        assert(split.tokenIndexInExpert == reference.tokenIndexInExpert);
        assert(split.globalTokenIndex == reference.globalTokenIndex);
        first = false;
    }
}

static void CheckHybridFeatures(MegaMoeOptimizedTilingData t)
{
    const bool seven = t.moeExpertPerRank == 7U;
    for (bool early : {false, true}) {
        t.earlyReduce = early;
        for (uint32_t bs : {32U, 64U, 128U, 256U, 512U, 1024U}) {
            t.bs = bs;
            const unsigned a4 = bs == 32 ? 2048U : bs > 256 ? 8192U + (early ? 4096U : 0U) : 0U;
            const unsigned a8 = bs <= 256 ? 384U : bs == 512 ? (seven ? 9312U : 8288U) :
                                 8312U + (early ? 4U : 0U) + (seven ? 512U : 0U);
            for (unsigned mask = 0; mask <= opt::HYBRID_ALL; ++mask) {
                t.hybridSchedule = mask & 3U;
                t.hybridFeatures = opt::SelectHybridFeatures(t, false, mask);
                assert(t.hybridFeatures == (mask & a8));
                assert(opt::HybridLeading(t) == (bs <= 256 && (mask & 129U)));
                assert(opt::SecondDispatchGroup(t, 0, 1) == (bs <= 256 && (mask & 128U)));
                assert(!opt::SecondDispatchGroup(t, 0, 2) && !opt::SecondDispatchGroup(t, 1, 1));
                assert(opt::HybridProgress(t) == (bs > 256 && (mask & 2U)));
                assert(opt::SelectHybridFeatures(t, true, mask) == (mask & a4));
            }
            // Replay the AIC slice list and the AIV cursor, including a hot
            // expert spanning multiple waves, partial rows and empty tails.
            if (bs <= 256) continue;
            for (unsigned expert = 0; expert < t.moeExpertPerRank; ++expert) {
                const bool tail = expert + 2 >= t.moeExpertPerRank;
                const auto policy = opt::SelectDownPolicy(t);
                auto baseline = t;
                baseline.hybridFeatures = 0;
                assert(opt::ProjectionRows(opt::SelectDownPolicy(baseline), expert, t.moeExpertPerRank, 1024) ==
                       ((bs == 512 ? !seven : tail) ? 256U : 1024U));
                const unsigned cap = bs == 512 || tail ? 256 : 512;
                for (unsigned n : {0U, 1U, 255U, 256U, 438U, 439U, 512U, 877U, 878U, 1024U, 2701U}) {
                    for (unsigned used = 0; used < 4; ++used) {
                        const auto planned = std::min(n, (4U - used) * 256U);
                        opt::ExpertTokenPosition pos{expert, 0U, 0U};
                        uint32_t groups = used;
                        for (unsigned done = 0; done < planned;) {
                            const auto fromAic = opt::ProjectionRows(policy, expert, t.moeExpertPerRank, planned - done);
                            assert(fromAic == std::min(cap, planned - done));
                            auto prior = groups;
                            auto cursor = pos;
                            auto rows = opt::AdvanceExpertTokenPositionInWave<256>(n, 4U, groups, cursor);
                            auto fromAiv = opt::ProjectionRows(policy, expert, t.moeExpertPerRank, rows);
                            assert(fromAiv == fromAic);
                            if (fromAiv < rows) {
                                groups = prior + fromAiv / 256U;
                                pos.globalTokenIndex += fromAiv;
                                pos.tokenIndexInExpert += fromAiv;
                            } else pos = cursor;
                            done += fromAic;
                        }
                        assert(pos.globalTokenIndex == planned);
                        assert(groups == used + (planned + 255U) / 256U);
                    }
                }
            }
        }
    }
    for (unsigned world : {8U, 16U, 32U}) {
        t.epWorldSize = world;
        assert(!opt::SelectHybridFeatures(t, false, opt::HYBRID_ALL));
        assert(!opt::SelectHybridFeatures(t, true, opt::HYBRID_ALL));
    }
}

int main()
{
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 224);
    static_assert(offsetof(MegaMoeOptimizedTilingData, hybridFeatures) == 54);
    static_assert(offsetof(MegaMoeOptimizedTilingData, topoType) == 56);
    std::vector<uint8_t> storage(48U << 20U);
    for (auto experts : {384U, 448U}) {
        auto hybrid = Shape(64, experts, 1);
        hybrid.dispatchRanksPerNode = 8;
        hybrid.mGroupsPerWave = 8;
        hybrid.peerPutMode = 1;
        CheckHybridFeatures(hybrid);
        const opt::WorkspaceInfo base(storage.data(), &hybrid);
        hybrid.hybridSchedule = opt::HYBRID_LEADING;
        assert(opt::ValidHybridSchedule(hybrid));
        const opt::WorkspaceInfo overlap(storage.data(), &hybrid);
        assert(overlap.flagSharedActivationDonePtr != nullptr);
        assert(overlap.flagResetElementCount == base.flagResetElementCount + 32 * opt::INT_CACHELINE);
        assert(overlap.gmm2ReadyPtr == base.gmm2ReadyPtr);
        for (auto bs : {1U, 32U, 64U, 128U, 256U, 257U, 512U, 1024U}) {
            hybrid.bs = bs;
            for (uint8_t mask = 0; mask < 4; ++mask) {
                hybrid.hybridSchedule = mask;
                assert(opt::HybridLeading(hybrid) == (bs <= 256U && (mask & 1)));
                assert(opt::HybridProgress(hybrid) == (bs > 256U && (mask & 2)));
            }
        }
        // Exhaust ready/stalled choices at each wave. An unprepared input
        // is pulled on demand. No lookahead may send the same wave twice.
        const unsigned total = experts / 64;
        for (unsigned ready = 0; ready < (1U << total); ++ready) {
            bool prepared = false;
            unsigned next = 0;
            for (unsigned wave = 0; wave < total; ++wave) {
                if (!prepared) ++next;
                prepared = false;
                assert(next == wave + 1);
                if (opt::CanPrefetchWave(prepared, next, total) && !(ready & (1U << wave))) {
                    ++next;
                    prepared = true;
                    assert(!opt::CanPrefetchWave(prepared, next, total));
                }
                assert(next <= total);
            }
            assert(!prepared && next == total);
        }
        hybrid.peerPutMode = 0;
        assert(!opt::ValidHybridSchedule(hybrid));
        for (auto groups : {2U, 4U, 8U}) {
            CheckWaves(std::vector<uint32_t>(experts / 64, 256U), groups);
            CheckWaves({0, 0, 769, 0, 1, 255, 513}, groups);
            CheckWaves({0, 0, 0, 0, 0, 0}, groups);
        }
    }
    for (auto world : {8U, 16U, 32U}) {
        for (auto experts : {384U, 448U}) {
            for (auto shared : {0U, 1U}) {
                CheckLayout(storage.data(), Shape(world, experts, shared));
            }
        }
    }
    auto t = Shape(32, 384, 1);
    t.a4MteSchedule = 7;
    for (auto world : {1U, 4U, 24U, 64U, 128U}) {
        auto other = Shape(world, 384, 1);
        other.a4MteSchedule = 7;
        assert(opt::SelectA4MteSchedule(other) == 0U);
    }
    for (auto mode : {opt::GROUPED_MATMUL_MODE_A8W4, opt::GROUPED_MATMUL_MODE_GENERAL}) {
        auto other = t;
        other.groupedMatmulMode = mode;
        assert(opt::SelectA4MteSchedule(other) == 0U);
    }
    t.peerPutMode = 1;
    assert(opt::SelectA4MteSchedule(t) == 0U);
    t.peerPutMode = 0;
    t.variableTokenCounts = 1;
    assert(opt::SelectA4MteSchedule(t) == 0U);
    assert(!opt::IssueA4LeadingGroup(1U, 0, 8));
    assert(!opt::IssueA4LeadingGroup(7U, 1, 8));
    for (uint32_t groups = 1; groups <= 16; ++groups) {
        CheckWaves(std::vector<uint32_t>(12, 256), groups);
        CheckWaves({0, 0, 0}, groups);
        CheckWaves({0, 1, 256, 257, 255, 0, 513}, groups);
        CheckWaves({0, 4097, 128, 1, 0}, groups);
        CheckWaves({0, 256, 0, 0}, groups);
    }
}
