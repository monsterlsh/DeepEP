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

constexpr bool fits(Tiling t, uint32_t budget, bool unchanged, uint32_t elemsPerByte = 1U)
{
    const auto before = t.dispatchBufferConfig;
    FitAiv1Dispatch(t, budget, 2, Aiv1AsyncEvents::CombineSlots, elemsPerByte);
    const auto c = t.dispatchBufferConfig;
    const auto layout = MakeAiv1ResidentUbLayout(t.h, t.epWorldSize, t.moeExpertPerRank, c.routeItemsPerBatch,
                                                 c.bufferCount, c.copyBufferBytes, Aiv1AsyncEvents::CombineSlots,
                                                 elemsPerByte);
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

// H=5120. The scale and weight areas stay full-sized for packed FP4.
static_assert(MakeMxDispatchRecord(5120, 1, false).quantTokenScaleAlignBytes == 5280);
static_assert(MakeAiv1ResidentUbLayout(5120, 64, 6, 1024, 6, 5280, 6, 1, false).valid);
static_assert(!MakeAiv1ResidentUbLayout(5120, 64, 6, 1024, 6, 5312, 6, 1, false).valid);
constexpr auto fp8 = MakeMxDispatchRecord(5120, 1);
constexpr auto fp4 = MakeMxDispatchRecord(5120, 2);
static_assert(fp4.payloadBytes == 2560 && fp8.payloadBytes == 5120);
static_assert(MakeMxDispatchRecord(5184, 2).payloadBytes == 2592);
static_assert(fp4.quantScaleNumAlignPerToken == 160 && fp8.quantScaleNumAlignPerToken == 160);
static_assert(fp8.quantTokenAlignBytes == 5120 && fp4.quantTokenAlignBytes == 2560);
static_assert(fp8.quantScaleAlignBytes == 160 && fp4.quantScaleAlignBytes == 160);
static_assert(fp8.quantTokenScaleAlignBytes == 5312 && fp4.quantTokenScaleAlignBytes == 2752);
static_assert(MakeMxDispatchRecord(5184, 2).quantTokenAlignBytes == 2816);
static_assert(MakeMxDispatchRecord(5184, 2).quantScaleNumAlignPerToken == 162);
static_assert(MakeMxDispatchRecord(5184, 2).quantScaleAlignBytes == 192);
static_assert(MakeMxDispatchRecord(5120, 0).quantTokenScaleAlignBytes == 0);
static_assert(MakeMxDispatchRecord(5120, 3).quantTokenScaleAlignBytes == 0);
static_assert(MakeMxDispatchRecord(5121, 2).quantTokenScaleAlignBytes == 0);

constexpr auto flashLayout(uint32_t recordBytes, uint32_t elemsPerByte)
{
    return MakeAiv1ResidentUbLayout(5120, 64, 6, 1024, 6, recordBytes, Aiv1AsyncEvents::CombineSlots, elemsPerByte);
}

constexpr auto a8 = flashLayout(5312, 1);
constexpr auto a4 = flashLayout(2752, 2);
static_assert(a8.valid && a4.valid && a8.end - a4.end == 6 * (5312 - 2752));
static_assert(a4.combineMetaBase - a4.combineRowsBase == Aiv1AsyncEvents::CombineSlots * 10240U);
static_assert(!flashLayout(2752, 1).valid && !flashLayout(5312, 2).valid);
static_assert(!flashLayout(2720, 2).valid && !flashLayout(0, 0).valid);
static_assert(fits({5120, 64, 6, 1024, {1024, 1, 6, 2752}}, 256 * 1024, true, 2));
static_assert(fits({5120, 64, 7, 4096, {4096, 1, 6, 2752}}, 256 * 1024, true, 2));
// At 240 KiB the packed record preserves all slots and rows, unlike FP8.
static_assert(fits({8192, 4, 4, 8192, {8192, 1, 6, 4384}}, 240 * 1024, true, 2));
static_assert(fits({8192, 4, 4, 8192, {8192, 1, 6, 4384}}, 224 * 1024, false, 2));
