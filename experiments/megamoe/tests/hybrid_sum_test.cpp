// C310 SIMD operations used by the fused BF16 output loop.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#define __DAV_C310__ 1
#define __simd_vf__
#define __ubuf__
using bfloat16_t = uint16_t;
using vector_bfloat16_t = std::array<uint16_t, 128>;
using vector_float = std::array<float, 64>;
using vector_uint32_t = std::array<uint32_t, 64>;
constexpr int PAT_ALL = 0, ASC_POSITION_EVEN = 0;
constexpr int asc_create_mask_b16(int) { return 128; }
constexpr int asc_create_mask_b32(int) { return 64; }
unsigned reads, multiplies, flips;

uint16_t bf16(float x)
{
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template <class V, class T> void asc_duplicate_scalar(V& v, T x) { v.fill(x); }
void asc_loadalign(vector_bfloat16_t& v, const uint16_t* p) { std::copy_n(p, v.size(), v.begin()); }
void asc_loadalign_postupdate(vector_bfloat16_t& v, uint16_t*& p, int step) { asc_loadalign(v, p); p += step; }
void asc_loadalign_brc_postupdate(vector_float& v, float*& p, int step)
{
    ++reads;
    assert(p);
    v.fill(*p);
    p += step;
}
void asc_intlv(vector_bfloat16_t& lo, vector_bfloat16_t& hi, const vector_bfloat16_t& a, const vector_bfloat16_t& b)
{
    for (int i = 0; i < 128; ++i) {
        auto& dst = i < 64 ? lo : hi;
        dst[2 * (i % 64)] = a[i];
        dst[2 * (i % 64) + 1] = b[i];
    }
}
void asc_deintlv(vector_bfloat16_t& out, vector_bfloat16_t&, const vector_bfloat16_t& lo, const vector_bfloat16_t& hi)
{
    for (int i = 0; i < 128; ++i) out[i] = (i < 64 ? lo : hi)[2 * (i % 64)];
}
void asc_storealign_postupdate(uint16_t*& p, const vector_bfloat16_t& v, int step, int n)
{
    std::copy_n(v.begin(), n, p);
    p += step;
}
void asc_float2bfloat16_rn(vector_bfloat16_t& v, const vector_float& src, int n, int)
{
    for (int i = 0; i < n; ++i) v[2 * i] = bf16(src[i]);
}
void asc_mul(vector_float& v, const vector_float& a, const vector_float& b, int n)
{
    ++multiplies;
    for (int i = 0; i < n; ++i) v[i] = a[i] * b[i];
}
void asc_xor(vector_uint32_t& v, const vector_uint32_t& a, const vector_uint32_t& b, int n)
{
    ++flips;
    for (int i = 0; i < n; ++i) v[i] = a[i] ^ b[i];
}
void asc_add(vector_float& v, const vector_float& a, const vector_float& b, int n)
{
    for (int i = 0; i < n; ++i) v[i] = a[i] + b[i];
}
void asc_sub(vector_float& v, const vector_float& a, const vector_float& b, int n)
{
    for (int i = 0; i < n; ++i) v[i] = a[i] - b[i];
}

#include "kernels/mega_moe/quantized/stage/mega_moe_unpermute_fused.hpp"

int main()
{
    using MegaMoeOptimizedImpl::WeightedUnpermuteVf;
    std::mt19937 rng(1234);
    float ones[6] = {1, 1, 1, 1, 1, 1};
    for (auto channels : {128U, 256U, 5120U}) {
        std::vector<uint16_t> data(7U * channels);
        for (auto& v : data) v = bf16(std::uniform_real_distribution<float>(-8.f, 8.f)(rng));
        // Cancellation exposes reassociation, including adding the shared row too soon.
        const float ordered[] = {0x1p26f, 1.f, -0x1p26f, 1.f, 0.f, 0.f, 0.5f};
        for (unsigned i = 0; i < 7; ++i) data[i * channels] = bf16(ordered[i]);
        auto reference = data;
        reads = multiplies = flips = 0;
        WeightedUnpermuteVf<true>(reference.data(), ones, 6, channels);
        assert(reads == 6 * channels / 128 && multiplies == 2 * reads && flips == 10 * channels / 128);
        assert(reference.front() == bf16(1.5f));
        reads = multiplies = flips = 0;
        WeightedUnpermuteVf<true, true>(data.data(), nullptr, 6, channels);
        assert(data == reference);
        assert(!reads && !multiplies && !flips);
    }
}
