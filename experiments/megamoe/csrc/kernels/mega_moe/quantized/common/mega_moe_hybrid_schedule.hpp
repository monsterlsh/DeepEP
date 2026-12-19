// Runtime choices for the dedicated EP64 transport. Queue ownership is unchanged.
#pragma once
#include "mega_moe_peer_policy.hpp"

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_HYBRID_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_HYBRID_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl {
constexpr uint8_t HYBRID_LEADING = 1U;
constexpr uint8_t HYBRID_PROGRESS = 2U;

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool ValidHybridSchedule(const Tiling& t)
{
    return UseFlashPeerRows(t, t.aicNum) && t.sharedExpertNum == 1U && t.dispatchRanksPerNode == 8U &&
           t.topkWeightsPrefetch == 1 && t.numMaxTokensPerRank <= 1024U && t.mGroupsPerWave > 1U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridLeading(const Tiling& t)
{
    return (t.hybridSchedule & HYBRID_LEADING) != 0U && t.bs <= 256U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridProgress(const Tiling& t)
{
    return (t.hybridSchedule & HYBRID_PROGRESS) != 0U && t.bs > 256U;
}

// Prefetch at most one FP4 wave. A ready slice gets its turn before
// speculative dispatch, and a stalled slice can never starve dispatch.
MEGAMOE_HYBRID_INLINE bool CanPrefetchWave(bool prepared, uint32_t nextExpert, uint32_t localExperts)
{
    return !prepared && nextExpert < localExperts;
}
}  // namespace MegaMoeOptimizedImpl

#undef MEGAMOE_HYBRID_INLINE
