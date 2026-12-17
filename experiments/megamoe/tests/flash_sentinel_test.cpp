// Execute the same VF loops on a CPU. The shim below models only the integer
// intrinsics used by this header. It does not model MTE visibility or NPU timing.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define __DAV_C310__ 1
#define __simd_vf__
#define __ubuf__
using bfloat16_t = uint16_t;
using vector_uint16_t = std::array<uint16_t, 128>;
using vector_uint32_t = std::array<uint32_t, 64>;
constexpr int PAT_ALL = 0;
constexpr int asc_create_mask_b16(int) { return 128; }
constexpr int asc_create_mask_b32(int) { return 64; }
template <typename Vector, typename T>
void asc_duplicate_scalar(Vector& dst, T value) { dst.fill(value); }
void asc_storealign_postupdate(uint32_t*& dst, const vector_uint32_t& src, uint32_t stride, int count)
{
    std::copy_n(src.begin(), count, dst);
    dst += stride;
}
void asc_loadalign_postupdate(vector_uint16_t& dst, uint16_t*& src, uint32_t stride)
{
    std::copy_n(src, dst.size(), dst.begin());
    src += stride;
}
void asc_max(vector_uint16_t& dst, const vector_uint16_t& a, const vector_uint16_t& b, int count)
{
    for (int i = 0; i < count; ++i) dst[i] = std::max(a[i], b[i]);
}
void asc_reduce_max(vector_uint16_t& dst, const vector_uint16_t& a, int count)
{
    const auto peak = *std::max_element(a.begin(), a.begin() + count);
    dst.fill(0xffffU);  // Deliberately poison the unused upper half of the first word.
    dst[0] = peak;
}
void asc_and(vector_uint32_t& dst, const vector_uint32_t& a, const vector_uint32_t& b, int count)
{
    vector_uint32_t words;
    std::memcpy(words.data(), &a, sizeof(words));
    for (int i = 0; i < count; ++i) dst[i] = words[i] & b[i];
}
void asc_add_scalar(vector_uint32_t& dst, const vector_uint32_t& a, uint32_t bias, int count)
{
    for (int i = 0; i < count; ++i) dst[i] = a[i] + bias;
}
void asc_shiftright_scalar(vector_uint32_t& dst, const vector_uint32_t& a, int shift, int count)
{
    for (int i = 0; i < count; ++i) dst[i] = a[i] >> shift;
}
void asc_storealign_1st(uint32_t* dst, const vector_uint32_t& src) { *dst = src[0]; }

#include "kernels/mega_moe/quantized/stage/mega_moe_sentinel.hpp"
using namespace MegaMoeOptimizedImpl;

constexpr uint16_t boundary[] = {0U, 0x7fc0U, 0xfffeU, kCombineSentinelBf16};
static_assert(!CombineTilePending(boundary, 3));
static_assert(CombineTilePending(boundary, 4));

void Check(uint16_t* tile, uint32_t elements, bool expected)
{
    uint32_t result[2] = {0xffffffffU, 0x12345678U};
    assert(CombineTilePending(tile, elements) == expected);
    CheckCombineTile(tile, elements, result);
    assert(result[0] == static_cast<uint32_t>(expected));
    assert(result[1] == 0x12345678U);
}

void CheckAllLanes()
{
    for (uint32_t n : {128U, 256U, 384U, 5120U, 6U * 5120U}) {
        std::vector<uint32_t> words(n / 2 + 2, 0U);
        FillCombineSentinel(words.data() + 1, n / 2);
        assert(words.front() == 0 && words.back() == 0);
        for (uint32_t i = 1; i <= n / 2; ++i) assert(words[i] == kCombineSentinelU32);
        std::vector<uint16_t> tile(n + 128, kCombineSentinelBf16);
        std::fill_n(tile.begin(), n, 0xfffeU);
        Check(tile.data(), n, false); // Sentinel immediately after the requested length.
        for (uint32_t i = 0; i < n; i += n <= 384 ? 1U : 127U) {
            tile[i] = kCombineSentinelBf16;
            Check(tile.data(), n, true);
            tile[i] = 0xfffeU;
        }
        tile[n - 1] = kCombineSentinelBf16;
        Check(tile.data(), n, true);
    }
}

// Simulate a retired bank being rearmed for a different number of tokens. Packets
// arrive in global random order. A token can be consumed exactly once and only
// after all six expert rows have arrived, irrespective of other tokens' progress.
void CheckAlternatingBanks(uint32_t width, const std::vector<uint32_t>& lengths)
{
    constexpr uint32_t topk = 6U;
    const uint32_t row = topk * width;
    const uint32_t capacity = *std::max_element(lengths.begin(), lengths.end()) * row;
    const uint32_t packet = width == 5120U ? 256U : 64U;
    std::array<std::vector<uint16_t>, 2> banks;
    for (auto& bank : banks) bank.resize(capacity, 0x3f80U);
    std::mt19937 rng(1729U);
    for (uint32_t epoch = 0; epoch < lengths.size(); ++epoch) {
        auto& active = banks[epoch % 2];
        auto& other = banks[1 - epoch % 2];
        const auto prior = other;
        const uint32_t tokens = lengths[epoch];
        std::vector<uint32_t> fill(tokens * row / 2);
        FillCombineSentinel(fill.data(), fill.size());
        std::memcpy(active.data(), fill.data(), fill.size() * sizeof(uint32_t));
        std::vector<uint32_t> remaining(tokens, row / packet);
        for (uint32_t i = 0; i < tokens; ++i) Check(active.data() + i * row, row, true);
        std::vector<uint32_t> order(tokens * row / packet);
        std::iota(order.begin(), order.end(), 0U);
        std::shuffle(order.begin(), order.end(), rng);
        uint32_t consumed = 0;
        const uint16_t payload = static_cast<uint16_t>(0x3f00U + epoch);
        for (const auto id : order) {
            const uint32_t token = id * packet / row;
            auto* tile = active.data() + token * row;
            if (remaining[token] == 1U) Check(tile, row, true);  // One delayed packet.
            std::fill_n(active.data() + id * packet, packet, payload);
            const bool pending = --remaining[token] != 0;
            Check(tile, row, pending);
            if (!pending) {
                ++consumed;
                assert(std::all_of(tile, tile + row, [payload](uint16_t value) { return value == payload; }));
            }
        }
        assert(consumed == tokens);
        assert(other == prior);
    }
}

int main()
{
    CheckAllLanes();
    CheckAlternatingBanks(5120, {3, 1, 1, 2, 3, 1});
    CheckAlternatingBanks(128, {257, 256, 1, 129, 1024, 127, 255, 1, 128});
}
