// Execute the kernel's actual ring on CPU. Copy descriptors and event credits
// are checked here. Cross-device visibility and overlap require NPU tests.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

#define __aicore__
#define __gm__
#define DEEPEP_OPTIMIZED_MEGA_MOE_UTILS_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_PEER_ROWS_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_TOKEN_QUANT_H
#include "kernels/mega_moe/quantized/common/mega_moe_dispatch_record.hpp"

using GM_ADDR = uint8_t*;
constexpr uint32_t META_INFO_SIZE = 8, INT32_PER_256B = 8, RANK_ID = 0, TOKEN_ID = 1, TOPK_INDEX = 2, WEIGHT_INDEX = 7;
constexpr uint32_t GROUPED_MATMUL_MODE_A4W4 = 3, GROUPED_MATMUL_MODE_A8W4 = 2;
struct PeerRowLimitsCache {};
struct MegaMoeDispatchBufferConfig { int32_t bufferCount, routeItemsPerBatch; uint32_t copyBufferBytes; };
struct Tiling {
    MegaMoeDispatchBufferConfig dispatchBufferConfig;
    uint32_t h = 5120, hiddenDim = 4608, topK = 6, epWorldSize = 64, moeExpertPerRank = 6, sharedExpertNum = 1;
    uint32_t bs = 256, dispatchRanksPerNode = 8, maxOutputSize = 600, variableTokenCounts = 0;
    uint32_t topkWeightsPrefetch = 1, groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
};
struct Params {
    Tiling* tilingData;
    struct { GM_ADDR quantTokenScalePtr, rankSyncInWorldPtr, maskRecvPtr, expertCountRecvPtr; } peermemInfo;
    struct { GM_ADDR metaInfoPtr, dispatchRevDataPtr, dispatchRevScalePtr; } workspaceInfo;
};
uint64_t CalcDispatchRouteIndexAlignSize(Tiling*) { return 4096U; }
bool FlashCompactPair(const Tiling* t)
{
    return t->epWorldSize == 64 && t->bs <= 256 && t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 &&
           t->sharedExpertNum == 1 && t->topkWeightsPrefetch;
}
namespace AscendC {
using TEventID = uint32_t;
enum class TPosition { VECCALC };
enum class HardEvent { MTE3_MTE2, MTE2_MTE3, MTE2_S };
std::array<std::array<bool, 6>, 3> events{};
template <HardEvent E> void SetFlag(TEventID id)
{
    auto& bit = events.at(static_cast<size_t>(E)).at(id);
    assert(!bit);
    bit = true;
}
template <HardEvent E> void WaitFlag(TEventID id)
{
    auto& bit = events.at(static_cast<size_t>(E)).at(id);
    assert(bit);
    bit = false;
}
int32_t ReadGmByPassDCache(int32_t* p) { return *p; }
void WriteGmByPassDCache(int32_t* p, int32_t value) { *p = value; }

alignas(32) uint8_t ub[65536];
template <class T> struct LocalTensor {
    uint32_t start = 0, bytes = 0;
    LocalTensor() = default;
    LocalTensor(TPosition, uint32_t offset, uint32_t n) : start(offset), bytes(n * sizeof(T))
    {
        assert(start + bytes <= sizeof(ub));
    }
    LocalTensor operator[](uint32_t i) const
    {
        assert(i * sizeof(T) < bytes);
        return {TPosition::VECCALC, start + i * uint32_t(sizeof(T)), bytes / uint32_t(sizeof(T)) - i};
    }
    template <class U> LocalTensor<U> ReinterpretCast() const
    {
        return {TPosition::VECCALC, start, bytes / uint32_t(sizeof(U))};
    }
    T GetValue(uint32_t i) const { return *reinterpret_cast<T*>(ub + (*this)[i].start); }
    void SetValue(uint32_t i, T x) { *reinterpret_cast<T*>(ub + (*this)[i].start) = x; }
};
template <class T> struct GlobalTensor {
    T* data = nullptr;
    void SetGlobalBuffer(T* value) { data = value; }
    GlobalTensor operator[](uint64_t i) const { return {data + i}; }
};
struct Copy { uint16_t count; uint32_t len, srcGap, dstGap, reserved; };
struct Pad { bool on; int left, right, value; };
uint32_t pairsIn, pairsOut;
template <class T> void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t len)
{
    assert(dst.bytes == len);
    std::memcpy(ub + dst.start, src.data, len);
}
template <class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, Copy d, Pad)
{
    assert(d.count == 2 && d.dstGap == 0 && dst.bytes == 2 * d.len);
    ++pairsIn;
    for (uint32_t i = 0; i < d.count; ++i)
        std::memcpy(ub + dst.start + i * d.len, src.data + i * (d.len + d.srcGap), d.len);
}
template <class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, Copy d)
{
    assert(d.dstGap == 0 && d.count >= 1 && d.count <= 2);
    pairsOut += d.count == 2;
    for (uint32_t i = 0; i < d.count; ++i) {
        const uint32_t offset = i * (d.len + 32U * d.srcGap);
        assert(offset + d.len <= src.bytes);
        std::memcpy(reinterpret_cast<uint8_t*>(dst.data) + i * d.len, ub + src.start + offset, d.len);
    }
}
}  // namespace AscendC

#include "kernels/mega_moe/quantized/stage/mega_moe_dispatch_dma.hpp"
using namespace MegaMoeOptimizedImpl;

void Check(bool fp4, bool shared, bool weights, int slots, uint32_t bs, uint32_t world)
{
    Tiling t{};
    t.bs = bs;
    t.epWorldSize = world;
    t.moeExpertPerRank = (slots % 2 ? 448U : 384U) / world;
    t.sharedExpertNum = shared;
    t.topkWeightsPrefetch = weights;
    t.groupedMatmulMode = fp4 ? GROUPED_MATMUL_MODE_A4W4 : GROUPED_MATMUL_MODE_A8W4;
    const auto record = MakeMxDispatchRecord(5120, fp4 ? 2 : 1, weights);
    const uint32_t stride = record.quantTokenScaleAlignBytes;
    t.dispatchBufferConfig = {slots, slots % 2 ? 256 : 512, stride};
    const uint32_t payload = record.payloadBytes;
    std::vector<int32_t> routes(128 * 1024, -1), counts(512), meta(600 * 8, -1);
    std::vector<uint8_t> data(600 * payload, 0xcd), scales(600 * 160, 0xcd);
    std::vector<uint8_t> src(2 * bs * stride);
    std::vector<GM_ADDR> windows(world);
    const uint32_t other = world - 1;
    windows[3] = src.data();
    windows[other] = src.data() + bs * stride;
    Params p{&t, {src.data(), src.data(), reinterpret_cast<GM_ADDR>(routes.data()), reinterpret_cast<GM_ADDR>(counts.data())},
             {reinterpret_cast<GM_ADDR>(meta.data()), data.data(), scales.data()}};
    const auto config = CreateTokenDispatchConfig(p, record);
    assert(config.pairEligible == (slots >= 2));
    t.variableTokenCounts = 1;
    assert(!CreateTokenDispatchConfig(p, record).pairEligible);
    t.variableTokenCounts = 0;
    TokenDispatchScratch<uint8_t> scratch{};
    scratch.revTokenElemCnt = payload;
    scratch.revScaleElemCnt = 160;
    scratch.cumsumInfoTensor = {TPosition::VECCALC, 0, 512};
    scratch.validTopkIndexTensor = {TPosition::VECCALC, 2048, 512};
    scratch.copyTmpBaseAddr = 4096;
    const uint32_t fence = 4096 + slots * stride;
    std::memset(ub + fence, 0x5a, 32);
    scratch.metaInfoTensor = {TPosition::VECCALC, fence + 32, uint32_t(slots * 8)};
    scratch.cumsumInfoTensor.SetValue(world - 1, 3);  // Expert 1 begins at global row 3.
    DispatchCopyProgress progress{};
    std::vector<std::pair<uint32_t, uint32_t>> expected;
    pairsIn = pairsOut = 0;
    auto issue = [&](uint32_t peer, std::vector<uint32_t> ids, uint32_t dst, bool encode = false) {
        const uint32_t offset = (world + peer) * 1024;
        uint32_t word = 0;
        if (encode && FlashCompactPair(&t)) word = 0xc00000U | ids[0] | (ids[1] << 11U);
        counts[peer * 8 + 1] = word;
        scratch.validTopkIndexTensor.SetValue(peer * 8 + 1, word);
        for (uint32_t i = 0; i < ids.size(); ++i) {
            const uint32_t id = ids[i], token = id / 6;
            assert(token < bs);
            auto row = windows[peer] + token * stride;
            std::memset(row, (peer + token) & 255, payload);
            std::memset(row + payload, (token * 7 + peer) & 255, 160);
            if (weights) {
                for (int k = 0; k < 6; ++k) reinterpret_cast<int32_t*>(row + payload + 160)[k] = token * 10 + k;
            }
            routes[offset + i] = word ? -1 : id;
            expected.emplace_back(peer, id);
        }
        IssuePeerTokenCopies<uint8_t, uint8_t, false>(config, p, windows.data(), scratch, dst, peer, offset * 4,
                                                     static_cast<int32_t>(ids.size()), progress);
    };
    issue(3, {5, 64 * 6 + 1}, 3, true);
    assert(pairsIn == (slots >= 2));
    issue(other, {17, 7, 8, 130 * 6}, 5);  // Reversed, same-token and 129-token gap use singles.
    assert(pairsIn == (slots >= 2));
    // Async finish flushes stores but leaves reuse credits for the following task.
    FlushDispatchRows<uint8_t, uint8_t, false>(config, p, scratch, progress, 0);
    for (uint32_t i = 0; i < 249; ++i) issue(i % 2 ? 3 : other, {i * 6 + 4}, 9 + i);
    const auto before = pairsIn;
    issue(3, {0, 10}, 258);  // Expert-relative 255 -> 256 crosses an M-group.
    assert(pairsIn == before);
    for (uint32_t j = 0; j < 24; ++j) {
        issue(j % 2 ? other : 3, {0, 7, 12, 23, 28, 36, 86, 129, 232}, 260 + 9 * j);
    }
    DrainDispatchCopyBuffers<uint8_t, uint8_t, false>(config, p, scratch, progress);
    assert(progress.storedRows == expected.size() && progress.issuedRows == expected.size() && !progress.pairHeads);
    assert(pairsOut == 2 * pairsIn && (slots == 1 ? pairsIn == 0 : pairsIn > 40));
    for (const auto& domain : events) for (bool flag : domain) assert(!flag);
    for (uint32_t i = 0; i < 32; ++i) assert(ub[fence + i] == 0x5a);
    for (uint32_t i = 0; i < expected.size(); ++i) {
        const auto [peer, id] = expected[i];
        const auto row = 3 + i;
        const auto source = windows[peer] + (id / 6) * stride;
        assert(std::memcmp(data.data() + row * payload, source, payload) == 0);
        assert(std::memcmp(scales.data() + row * 160, source + payload, 160) == 0);
        const auto* m = meta.data() + row * 8;
        if (UsePackedDispatchRoute(p)) assert(uint32_t(m[0]) == (0x80000000U | (peer << 16U) | id));
        else assert(uint32_t(m[0]) == peer && uint32_t(m[1]) == id / 6 && uint32_t(m[2]) == id % 6);
        assert(m[7] == (weights ? int(id / 6 * 10 + id % 6) : -1));
    }
}

int main()
{
    for (uint32_t world : {8U, 16U, 32U, 64U}) {
        for (int slots = 1; slots <= 6; ++slots) {
            Check(false, true, true, slots, 256, world);
            Check(false, false, true, slots, 1024, world);
            Check(false, true, false, slots, 1024, world);
            Check(false, true, false, slots, 256, world);
            Check(true, true, true, slots, 1024, world);
            Check(true, false, true, slots, 256, world);
        }
    }
}
