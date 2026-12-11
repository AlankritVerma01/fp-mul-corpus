#include <stdint.h>
#include "softfloat.h"

/* Result-bit oracle only. Flags are reset and excluded from this contract. */
uint32_t fp16_fp32_softfloat(uint16_t a_bits, uint32_t b_bits) {
    float16_t a = { .v = a_bits };
    float32_t b = { .v = b_bits };
    softfloat_roundingMode = softfloat_round_near_even;
    softfloat_detectTininess = softfloat_tininess_afterRounding;
    softfloat_exceptionFlags = 0;
    uint32_t out = f32_mul(f16_to_f32(a), b).v;
    if ((out & 0x7fffffffU) > 0x7f800000U) return 0x7fc00000U;
    return out;
}
