// Host/device policy shared by the two MTE implementations.
#pragma once

#include <cstdint>

namespace MegaMoeCountEpoch {

constexpr uint32_t PREFILL_MAX_BS = 1024U;

#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
constexpr inline bool DirectPrefillWorld(uint32_t world)
{
    return world == 8U || world == 16U || world == 32U;
}

// Routes published after a local epoch advance use the current counter.
// Earlier publications predict the next input epoch.
#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
constexpr inline uint32_t ArrivalEpoch(uint32_t counter, bool advanced)
{
    return ((counter + (advanced ? 0U : 1U)) & 0x7FU) | 0x80U;
}

// Rail is only enabled for uniform decode. The receiver already knows the
// length, so every packet can carry the full launch counter. The input
// generation is odd and never aliases the zero-initialized window.
#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
constexpr inline uint32_t RailMarker(uint32_t counter)
{
    return counter + 1U;
}

// Decode leaves holes in each padded source row. Direct prefill leaves an
// equally sized tail. A stale word there can match after 64 launches.
#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
constexpr inline bool NeedsCountPaddingClear(uint32_t world, uint32_t shared, uint32_t experts, uint32_t stride)
{
    // EP64 can return to padded decode after either Flash dense or regular
    // prefill. Both reuse the same window, regardless of the input barrier.
    return experts != stride && (world == 64U || (DirectPrefillWorld(world) && shared != 0U));
}

#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
constexpr inline uint32_t InactiveCountStart(uint32_t source, uint32_t world, uint32_t experts, uint32_t stride,
                                             bool rail)
{
    return rail ? source * stride + experts : world * experts + source * (stride - experts);
}

#if defined(__NPU_DEVICE__)
template <typename Job, typename Params>
__aicore__ inline void InvalidateInactiveCounts(const Job& job, const Params& params, uint32_t stride)
{
    const auto* t = params.tilingData;
    const uint32_t n = t->moeExpertPerRank;
    if (!NeedsCountPaddingClear(t->epWorldSize, t->sharedExpertNum, n, stride)) return;
    const bool rail = params.peermemInfo.railTopkIdsRecvPtr != nullptr;
    auto* counts = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
    for (uint32_t src = job.jobIndex; src < t->epWorldSize; src += job.totalJobs) {
        const uint32_t first = InactiveCountStart(src, t->epWorldSize, n, stride, rail);
        for (uint32_t j = 0; j < stride - n; ++j) {
            AscendC::WriteGmByPassDCache(counts + first + j, int32_t{0});
        }
    }
}
#endif

}  // namespace MegaMoeCountEpoch
