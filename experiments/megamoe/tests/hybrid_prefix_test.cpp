// Exercise both production count VFs with a host model of their vector intrinsics.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <vector>

#include "kernels/mega_moe/quantized/common/mega_moe_hybrid_prefix.hpp"

#define __ubuf__
#define __simd_vf__
#define __simd_callee__
namespace AscendC {
constexpr uint32_t GetVecLen() { return 256; }
enum class CMPMODE { NE };
namespace Reg {
enum class MaskPattern { ALL };
enum class MaskMergeMode { MERGING };
enum class PostLiteral { POST_MODE_UPDATE };
enum class ReduceType { SUM };
struct UnalignRegForStore {};
template<class T> using RegTensor = std::array<T, GetVecLen() / sizeof(uint32_t)>;
using MaskReg = RegTensor<bool>;
using Vec = RegTensor<uint32_t>;

template<class T, MaskPattern> MaskReg CreateMask()
{
    MaskReg mask;
    mask.fill(true);
    return mask;
}
template<class T> MaskReg UpdateMask(uint32_t& count)
{
    MaskReg mask{};
    std::fill_n(mask.begin(), count, true);
    count = 0;
    return mask;
}
void Arange(RegTensor<int32_t>& x, int32_t first) { std::iota(x.begin(), x.end(), first); }
void Duplicate(Vec& x, uint32_t value, MaskReg) { x.fill(value); }
template<class T> void Muls(RegTensor<T>& dst, const RegTensor<T>& src, T c, MaskReg)
{
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = src[i] * c;
}
template<class T> void Adds(RegTensor<T>& dst, const RegTensor<T>& src, T c, MaskReg)
{
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = src[i] + c;
}
void Gather(Vec& dst, uint32_t* src, const Vec& indices, MaskReg mask)
{
    for (size_t i = 0; i < dst.size(); ++i) if (mask[i]) dst[i] = src[indices[i]];
}
void ShiftRights(Vec& dst, const Vec& src, int16_t bits, MaskReg mask)
{
    for (size_t i = 0; i < dst.size(); ++i) if (mask[i]) dst[i] = src[i] >> bits;
}
template<class T, CMPMODE> void Compares(MaskReg& stale, const Vec& epochs, T current, MaskReg mask)
{
    for (size_t i = 0; i < stale.size(); ++i) stale[i] = mask[i] && epochs[i] != current;
}
void Select(Vec& dst, const Vec& a, const Vec& b, MaskReg mask)
{
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = mask[i] ? a[i] : b[i];
}
template<class T, MaskMergeMode> void Add(Vec& dst, const Vec& a, const Vec& b, MaskReg mask)
{
    for (size_t i = 0; i < dst.size(); ++i) if (mask[i]) dst[i] = a[i] + b[i];
}
void And(Vec& dst, const Vec& a, const Vec& b, MaskReg mask)
{
    for (size_t i = 0; i < dst.size(); ++i) if (mask[i]) dst[i] = a[i] & b[i];
}
template<ReduceType> void Reduce(Vec& dst, const Vec& src, MaskReg)
{
    dst[0] = std::accumulate(src.begin(), src.end(), 0U);
}
template<class T, PostLiteral> void StoreUnAlign(T*& dst, const Vec& src, UnalignRegForStore&, uint32_t count)
{
    std::copy_n(src.begin(), count, dst);
    dst += count;
}
void StoreUnAlignPost(uint32_t*, UnalignRegForStore&, int) {}
} // namespace Reg
} // namespace AscendC

#include "kernels/mega_moe/stage/mega_moe_count_arrival.hpp"

using namespace MegaMoeOptimizedImpl::hybrid_prefix;
using Words = std::array<uint32_t, Ranks * Stride>;

static uint32_t Check(Words& snapshot, uint32_t experts, uint32_t epoch, uint32_t sourceCount)
{
    Words result{};
    uint32_t status = 0;
    MegaMoeImpl::CheckTransposeFlashSourcesVF(snapshot.data(), result.data(), &status, experts, epoch);
    assert((status & 255U) == sourceCount);
    for (uint32_t e = 0; e < experts; ++e)
        for (uint32_t s = 0; s < Ranks; ++s)
            assert(result[e * Ranks + s] == (snapshot[s * Stride + e] & 0x00ffffffU));
    return status;
}

static void TestSource(uint32_t experts, uint32_t epoch)
{
    Words wire{};
    const uint32_t old = (0x80U | ((epoch - 2U) & 0x7fU)) << 24U;
    wire.fill(old);  // Stale padding must never trigger a retry.
    for (uint32_t s = 0; s < Ranks; ++s)
        for (uint32_t e = 0; e < experts; ++e)
            wire[s * Stride + e] = (epoch << 24U) | 0xc00000U | (e << 11U) | s;
    Words snapshot{};
    assert(Check(snapshot, experts, epoch, Ranks) != 0U);
    assert(Check(wire, experts, epoch, 0) == 0U);
    assert(NextRead(0).offset == 0 && NextRead(0).words == wire.size());
    for (uint32_t s = 0; s < Ranks; ++s) {
        for (uint32_t mask = 1; mask < (1U << experts); ++mask) {
            snapshot = wire;
            for (uint32_t e = 0; e < experts; ++e)
                if ((mask >> e) & 1) snapshot[s * Stride + e] = old;
            const auto stale = Check(snapshot, experts, epoch, 1);
            assert(stale == 256U * s + 1U);
            const auto span = NextRead(stale);
            assert(span.offset == s * Stride && span.words * sizeof(uint32_t) == 32);
            // A partially arrived source must be checked again even after a retry.
            std::copy_n(wire.begin()+span.offset, span.words, snapshot.begin()+span.offset);
            snapshot[span.offset + experts-1] = old;
            assert(Check(snapshot, experts, epoch, 1) == stale);
            std::copy_n(wire.begin()+span.offset, span.words, snapshot.begin()+span.offset);
            assert(Check(snapshot, experts, epoch, 0) == 0 && snapshot == wire);
        }
        snapshot = wire;
        snapshot[s * Stride] = old;
        snapshot[((s + 1) % Ranks) * Stride + experts - 1] = old;
        const auto full = NextRead(Check(snapshot, experts, epoch, 2));
        assert(full.offset == 0 && full.words == wire.size());
    }
}

static void TestOrdinary()
{
    for (const uint32_t world : {8U, 16U, 32U, 64U, 96U, 128U}) {
        std::vector<uint32_t> wire(world * 8), raw(world * 6);
        for (uint32_t i = 0; i < wire.size(); ++i) wire[i] = 0x81000000U | i;
        wire[0] = wire[3] = wire[(world - 1) * 8 + 5] = 0U;
        uint32_t stale = 0U;
        MegaMoeImpl::CheckTransposeExpertCountsVF(wire.data(), raw.data(), &stale, world, 6, 8, 0x81);
        assert(stale == 3U);  // Generic VF counts stale words, including two in the same source.
        for (uint32_t e = 0; e < 6; ++e)
            for (uint32_t s = 0; s < world; ++s)
                assert(raw[e * world + s] == (wire[s * 8 + e] & 0x00ffffffU));
    }
}

int main()
{
    TestOrdinary();
    for (const auto experts : {6U, 7U})
        for (const auto epoch : {0x80U, 0x81U, 0xffU}) TestSource(experts, epoch);
}
