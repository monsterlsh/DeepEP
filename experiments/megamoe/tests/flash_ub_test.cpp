#include "../csrc/kernels/mega_moe/quantized/common/aiv1_async_events.hpp"
#include "../csrc/kernels/mega_moe/quantized/common/mega_moe_aiv1_ub_layout.hpp"

using namespace MegaMoeOptimizedImpl;

struct Tiling {
    uint32_t h, epWorldSize, moeExpertPerRank, numMaxTokensPerRank;
    struct {
        int32_t routeItemsPerBatch, routeBatchCount, bufferCount;
        uint32_t copyBufferBytes;
    } dispatchBufferConfig;
};

constexpr bool fits(Tiling t, uint32_t budget, bool unchanged)
{
    const auto before = t.dispatchBufferConfig;
    FitAiv1Dispatch(t, budget, 2, Aiv1AsyncEvents::CombineSlots);
    const auto c = t.dispatchBufferConfig;
    const auto layout = MakeAiv1ResidentUbLayout(t.h, t.epWorldSize, t.moeExpertPerRank, c.routeItemsPerBatch,
                                                 c.bufferCount, c.copyBufferBytes, Aiv1AsyncEvents::CombineSlots);
    return layout.valid && layout.end <= budget && layout.end <= 256U * 1024U && c.bufferCount >= 2 &&
           c.routeItemsPerBatch > 0 && c.routeItemsPerBatch % 256 == 0 &&
           static_cast<uint32_t>(c.routeBatchCount) == (t.numMaxTokensPerRank + c.routeItemsPerBatch - 1U) /
                                                          c.routeItemsPerBatch &&
           unchanged == (c.bufferCount == before.bufferCount && c.routeItemsPerBatch == before.routeItemsPerBatch);
}

static_assert(fits({5120, 64, 6, 1024, {1024, 1, 6, 5312}}, 256 * 1024, true));
static_assert(fits({5120, 64, 7, 4096, {4096, 1, 6, 5312}}, 256 * 1024, true));
static_assert(fits({8192, 2, 4, 8192, {8192, 1, 6, 8480}}, 256 * 1024, false));
static_assert(fits({8192, 4, 4, 8192, {8192, 1, 6, 8480}}, 240 * 1024, false));
static_assert(fits({8192, 4, 4, 8192, {8192, 1, 6, 8480}}, 208 * 1024, false));
static_assert(fits({8192, 4, 4, 8192, {8192, 1, 6, 8480}}, 512 * 1024, false));
