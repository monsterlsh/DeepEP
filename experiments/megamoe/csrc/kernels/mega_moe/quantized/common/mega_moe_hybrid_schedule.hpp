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
}  // namespace MegaMoeOptimizedImpl

#undef MEGAMOE_HYBRID_INLINE
