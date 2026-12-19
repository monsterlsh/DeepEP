#pragma once
#include <cstdint>

struct HtA4Args {
    uint64_t output, counts;
    uint64_t w1, sf1, w2, sf2, sw1, ssf1, sw2, ssf2;
    uint64_t base, offsets, timer;
    uint32_t rank, bs;
    float clamp;
};

extern "C" void deepep_launch_ht_a4(void* stream, const HtA4Args& a);
