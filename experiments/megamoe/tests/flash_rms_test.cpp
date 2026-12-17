// Run the two C310 vector functions with small host equivalents of the SIMD
// operations. This checks the kernel loops and the BF16 rounding contract.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define __DAV_C310__ 1
#define __simd_vf__
#define __ubuf__
using bfloat16_t = uint16_t;
using vector_bfloat16_t = std::array<uint16_t, 128>;
using vector_float = std::array<float, 64>;
constexpr int PAT_ALL = 0, ASC_POSITION_EVEN = 0;
constexpr int asc_create_mask_b16(int) { return 128; }
constexpr int asc_create_mask_b32(int) { return 64; }

uint16_t BF16(float x)
{
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(x));
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
float FP32(uint16_t x)
{
    uint32_t bits = uint32_t{x} << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

template <class V, typename T>
void asc_duplicate_scalar(V& dst, T scalar) { dst.fill(scalar); }
void asc_duplicate(vector_float& dst, const vector_float& src, int) { dst.fill(src.front()); }
template <class V, typename T>
void asc_loadalign(V& dst, const T* ptr) { std::copy_n(ptr, dst.size(), dst.begin()); }
void asc_loadalign_postupdate(vector_bfloat16_t& dst, uint16_t*& ptr, uint32_t step)
{
    asc_loadalign(dst, ptr);
    ptr += step;
}
template <class V, typename T>
void asc_storealign(T* ptr, const V& src, int n) { std::copy_n(src.begin(), n, ptr); }
void asc_storealign_postupdate(uint16_t*& ptr, const vector_bfloat16_t& src, uint32_t step, int n)
{
    asc_storealign(ptr, src, n);
    ptr += step;
}
void asc_intlv(vector_bfloat16_t& lo, vector_bfloat16_t& hi, const vector_bfloat16_t& a, const vector_bfloat16_t& b)
{
    for (int i = 0; i < 128; ++i) {
        auto& dst = i < 64 ? lo : hi;
        dst[2 * (i % 64)] = a[i];
        dst[2 * (i % 64) + 1] = b[i];
    }
}
void asc_deintlv(vector_bfloat16_t& even, vector_bfloat16_t&, const vector_bfloat16_t& lo, const vector_bfloat16_t& hi)
{
    for (int i = 0; i < 128; ++i) even[i] = (i < 64 ? lo : hi)[2 * (i % 64)];
}
void asc_float2bfloat16_rn(vector_bfloat16_t& dst, const vector_float& src, int n, int)
{
    for (int i = 0; i < n; ++i) dst[i * 2] = BF16(src[i]);
}
void asc_bfloat162float(vector_float& dst, const vector_bfloat16_t& src, int n, int)
{
    for (int i = 0; i < n / 2; ++i) dst[i] = FP32(src[i * 2]);
}
void asc_add(vector_float& dst, const vector_float& a, const vector_float& b, int n)
{
    for (int i = 0; i < n; ++i) dst[i] = a[i] + b[i];
}
void asc_mul(vector_float& dst, const vector_float& a, const vector_float& b, int n)
{
    for (int i = 0; i < n; ++i) dst[i] = a[i] * b[i];
}
void asc_div(vector_float& dst, const vector_float& a, const vector_float& b, int n)
{
    for (int i = 0; i < n; ++i) dst[i] = a[i] / b[i];
}
void asc_mul_scalar(vector_float& dst, const vector_float& a, float b, int n)
{
    for (int i = 0; i < n; ++i) dst[i] = a[i] * b;
}
void asc_add_scalar(vector_float& dst, const vector_float& a, float b, int n)
{
    for (int i = 0; i < n; ++i) dst[i] = a[i] + b;
}
void asc_sqrt(vector_float& dst, const vector_float& a, int n)
{
    for (int i = 0; i < n; ++i) dst[i] = std::sqrt(a[i]);
}
void asc_reduce_sum(vector_float& dst, const vector_float& a, int n)
{
    dst[0] = std::accumulate(a.begin(), a.begin() + n, 0.0f);
}

#include "kernels/mega_moe/quantized/stage/mega_moe_combine_rms.hpp"
using namespace MegaMoeOptimizedImpl;

int main()
{
    constexpr uint32_t H = 5120;
    std::mt19937 rng(2026U);
    std::uniform_real_distribution<float> values(-2.f, 2.f);
    std::vector<uint16_t> gamma(H);
    for (auto& g : gamma) g = BF16(values(rng));
    const auto originalGamma = gamma;
    for (uint32_t rows : {6U, 7U}) {
        for (float gain : {0.f, 1.e-5f, 0.25f, 256.f}) {
            for (float eps : {1.e-6f, 0.125f}) {
                std::vector<uint16_t> data(rows * H);
                for (auto& item : data) item = BF16(values(rng) * gain);
                const auto original = data;
                vector_float reference{}, squares;
                squares.fill(-1.0f);
                FlashRmsCombineVf<H>(data.data(), rows, squares.data());
                for (uint32_t c = 0; c < H; ++c) {
                    float value = 0.0f;
                    for (uint32_t row = 0; row < rows; ++row) value += FP32(original[row * H + c]);
                    assert(data[c] == BF16(value));
                    const float rounded = FP32(BF16(value));
                    reference[c % 64] += rounded * rounded;
                }
                assert(reference == squares);
                const float sum = std::accumulate(reference.begin(), reference.end(), 0.0f);
                const float inv = 1.f / std::sqrt(sum * (1.f / H) + eps);
                auto expected = data;
                for (uint32_t c = 0; c < H; ++c) expected[c] = BF16(FP32(data[c]) * inv * FP32(gamma[c]));
                FlashRmsNormVf<H>(data.data(), gamma.data(), eps, squares.data());
                assert(data == expected);
                assert(gamma == originalGamma);
                assert(std::equal(data.begin() + H, data.end(), original.begin() + H));
            }
        }
    }
}
