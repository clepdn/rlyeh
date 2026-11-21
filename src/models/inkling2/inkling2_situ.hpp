#pragma once

// SiTU activation of the Inkling 2 Mini routed experts, written so the CUDA
// projections and the CPU expert workers produce the same bits for the same
// gate/up dots. The device library's expf/tanhf use hardware approximations
// a CPU cannot reproduce, so both sides use these portable versions built
// from correctly rounded IEEE add/multiply/divide and fused multiply-add.
// Host translation units that use this header must be compiled with
// -ffp-contract=off (a contracted multiply-add would change the rounding);
// device code uses the non-contractible __fmul_rn/__fadd_rn intrinsics.
// Accuracy is a few float ulp, like the library functions they replace.

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define INKLING2_PORTABLE __host__ __device__ __forceinline__
#else
#define INKLING2_PORTABLE inline
#endif

namespace strata::inkling2::portable {

INKLING2_PORTABLE float mul(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
INKLING2_PORTABLE float add(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
INKLING2_PORTABLE float div(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
INKLING2_PORTABLE float fma(float a, float b, float c) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
INKLING2_PORTABLE float bits_to_float(std::uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
#endif
}
INKLING2_PORTABLE float round_even(float x) {
#ifdef __CUDA_ARCH__
    return rintf(x);
#else
    return std::nearbyint(x);  // default rounding mode: ties to even
#endif
}

// e^x for finite x; +inf above 88.72, 0 below -87.33 (no subnormal results).
INKLING2_PORTABLE float exp(float x) {
    if (!(x == x)) return x;
    if (x > 88.7228393F) return bits_to_float(0x7F800000U);
    if (x < -87.3365479F) return 0.0F;
    const float n = round_even(mul(x, 1.44269502F));
    // Cody-Waite reduction with ln 2 split into an exact high part.
    float r = fma(-n, 0.693145752F, x);
    r = fma(-n, 1.42860677e-6F, r);
    // Taylor series to r^8 on |r| <= 0.35 (truncation < 3e-9 relative).
    float p = 2.48015873e-5F;
    p = fma(p, r, 1.98412698e-4F);
    p = fma(p, r, 1.38888889e-3F);
    p = fma(p, r, 8.33333333e-3F);
    p = fma(p, r, 4.16666667e-2F);
    p = fma(p, r, 1.66666667e-1F);
    p = fma(p, r, 0.5F);
    p = fma(p, r, 1.0F);
    p = fma(p, r, 1.0F);
    // 2^n in two exact factors so n = 128 does not overflow the exponent.
    const int k = static_cast<int>(n);
    const int half = k / 2;
    const float a = bits_to_float(static_cast<std::uint32_t>(half + 127) << 23);
    const float b = bits_to_float(static_cast<std::uint32_t>(k - half + 127) << 23);
    return mul(mul(p, a), b);
}

INKLING2_PORTABLE float tanh(float x) {
    if (!(x == x)) return x;
    const float ax = x < 0.0F ? -x : x;
    float t;
    if (ax < 0.5F) {
        // Odd Taylor series to x^17 (truncation < 1e-9 relative at 0.5):
        // tanh x = x + x z P(z), z = x^2.
        const float z = mul(ax, ax);
        float p = 5.90027440e-4F;        //  6404582/10854718875
        p = fma(p, z, -1.45583438e-3F);  // -929569/638512875
        p = fma(p, z, 3.59212803e-3F);   //  21844/6081075
        p = fma(p, z, -8.86323552e-3F);  // -1382/155925
        p = fma(p, z, 2.18694885e-2F);   //  62/2835
        p = fma(p, z, -5.39682540e-2F);  // -17/315
        p = fma(p, z, 1.33333333e-1F);   //  2/15
        p = fma(p, z, -3.33333333e-1F);  // -1/3
        t = fma(mul(p, z), ax, ax);
    } else if (ax > 9.01091290F) {
        t = 1.0F;
    } else {
        const float e = exp(add(ax, ax));
        t = add(1.0F, div(-2.0F, add(e, 1.0F)));
    }
    return x < 0.0F ? -t : t;
}

INKLING2_PORTABLE float sigmoid(float x) { return div(1.0F, add(1.0F, exp(-x))); }

// beta * tanh(gate / beta) * sigmoid(gate) * linear_beta * tanh(up / linear_beta)
INKLING2_PORTABLE float situ(float gate, float up, float beta, float linear_beta) {
    const float gate_cap = mul(beta, tanh(div(gate, beta)));
    const float up_cap = mul(linear_beta, tanh(div(up, linear_beta)));
    return mul(mul(gate_cap, sigmoid(gate)), up_cap);
}

}  // namespace strata::inkling2::portable
