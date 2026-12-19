// Exercise the device wave cursor and host/device workspace layout. No DMA is emulated.
#include <algorithm>
#include <cassert>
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

int main()
{
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 224);
    std::vector<uint8_t> storage(48U << 20U);
    for (auto experts : {384U, 448U}) {
        auto hybrid = Shape(64, experts, 1);
        hybrid.dispatchRanksPerNode = 8;
        hybrid.mGroupsPerWave = 8;
        hybrid.peerPutMode = 1;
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
