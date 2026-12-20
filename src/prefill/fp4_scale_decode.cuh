// src/prefill/fp4_scale_decode.cuh - the sm_86 branchless UE4M3 scale decode shared by the dense and MoE FP4 Ada
// fallbacks, plus the hardware (sm_89+) conversion and the exact sm_80/86 reference decode they replace.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>

namespace basalt::prefill {

// UE4M3 scale byte -> two identical FP16 lanes (sign dropped, 0x7F/0xFF NaN as 0).  On sm_86 with the experimental
// define the exact 4-instruction branchless decode: the 7-bit code shifted into a half exponent is scale / 256 for
// normals and subnormals alike (a half normal or subnormal), and one packed half multiply by 256 restores it exactly.
__device__ __forceinline__ uint32_t fp4_scale_f16x2(uint32_t sb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860 && defined(BASALT_SCALE_FAST) && BASALT_SCALE_FAST
    unsigned a = sb & 127u;
    a = (a == 127u) ? 0u : a;
    unsigned h = a << 7;
    unsigned pair = h | (h << 16);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(0x5c005c00u));
    return pair;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(sb));
    return d;
#else
    // sm_86 (and sm_80) reference: decode E4M3 (bias 7, subnormals at 2^-6) to f16 in software, sign dropped,
    // 0x7F's NaN as 0 - the same values the hardware path above yields.
    const uint32_t a = sb & 0x7Fu;
    uint32_t h = 0u;
    if (a != 0u && a != 0x7Fu) {
        const uint32_t e = a >> 3;
        const uint32_t m = a & 7u;
        if (e == 0u) {
            const uint32_t p = 31u - __clz(m);
            h = ((6u + p) << 10) | (((m << (3u - p)) & 7u) << 7);
        } else {
            h = ((e + 8u) << 10) | (m << 7);
        }
    }
    return h | (h << 16);
#endif
}

// E2M1 4-bit code -> FP16 bits (sign bit 3 dropped to half's sign, magnitude 0..6 = 0, 0.5, 1, 1.5, 2, 3, 4, 6;
// code 8 is -0.0).  Same value table as the dense Ada decoder's kE2M1.
__device__ __forceinline__ uint32_t fp4_e2m1_f16_bits(uint32_t q) {
    const uint32_t s = (q & 8u) << 12;
    const uint32_t m = q & 7u;
    const uint32_t mag = (m == 0u) ? 0u : (m == 1u ? 0x3800u : (0x3800u + (m << 9)));
    return s | mag;
}

// Packed half2 multiply (no FTZ: signed zeros preserved): the MoE pre-MMA weight scaling step.
__device__ __forceinline__ uint32_t fp4_hmul2_f16x2(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// One packed MoE weight word (four E2M1 nibbles: n0 bits 0-3, n1 bits 4-7, n2 bits 8-11, n3 bits 12-15) decoded
// and scaled by the sub-block's packed FP16x2 scale into the two pre-MMA operand registers
// b0 = half2(n0, n2) * scale and b1 = half2(n1, n3) * scale.  Shared by ada_gemm_kernel and its direct test probe.
__device__ __forceinline__ void fp4_moe_packed_b0_b1(uint16_t raw16, uint32_t scale_f16x2, uint32_t& b0,
                                                    uint32_t& b1) {
    const uint32_t w_lo = fp4_e2m1_f16_bits(raw16 & 0xFu) | (fp4_e2m1_f16_bits((raw16 >> 8) & 0xFu) << 16);
    const uint32_t w_hi = fp4_e2m1_f16_bits((raw16 >> 4) & 0xFu) | (fp4_e2m1_f16_bits((raw16 >> 12) & 0xFu) << 16);
    b0 = fp4_hmul2_f16x2(w_lo, scale_f16x2);
    b1 = fp4_hmul2_f16x2(w_hi, scale_f16x2);
}

}  // namespace basalt::prefill
