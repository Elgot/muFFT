/* Copyright (C) 2015 Hans-Kristian Arntzen <maister@archlinux.us>
 *
 * Permission is hereby granted, free of charge,
 * to any person obtaining a copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef KERNEL_H_ARM
#define KERNEL_H_ARM
#include "../fft_internal.h"

/* Supported targets: AArch64, where Advanced SIMD (NEON) is a mandatory part
 * of the architecture, and 32-bit ARMv7, where this translation unit must be
 * compiled with NEON enabled (GCC/Clang: -mfpu=neon). On ARMv7, NEON is an
 * optional CPU feature, so the dispatcher only selects these kernels when
 * runtime detection reports it (see cpu.c). A few primitives differ between
 * the two: AArch64 has single-instruction forms (vtrn1q/vtrn2q, vzip1q_f64,
 * fused vfmaq) where ARMv7 uses the classic NEON equivalents. */
#if defined(__aarch64__) || defined(_M_ARM64)
#define MUFFT_NEON_AARCH64 1
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM)
#define MUFFT_NEON_AARCH64 0
#else
#error "This file must be built for AArch64, or for ARMv7 with NEON enabled (-mfpu=neon)."
#endif

#include <arm_neon.h>

#undef MANGLE
#define MANGLE(x) x ## _neon

#define MM float32x4_t
#define VSIZE 2 // Complex numbers per vector

/* The shared kernels express shuffles with the x86 selector encoding. */
#ifndef _MM_SHUFFLE
#define _MM_SHUFFLE(fp3, fp2, fp1, fp0) \
    (((fp3) << 6) | ((fp2) << 4) | ((fp1) << 2) | (fp0))
#endif

#define add_ps(a, b) vaddq_f32(a, b)
#define sub_ps(a, b) vsubq_f32(a, b)
#define mul_ps(a, b) vmulq_f32(a, b)
#define xor_ps(a, b) \
    (vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))))
/* NEON loads and stores carry no alignment requirement, so the aligned and
 * unaligned forms coincide. */
#define load_ps(addr) vld1q_f32((const float*)(addr))
#define loadu_ps(addr) vld1q_f32((const float*)(addr))
#define store_ps(addr, x) vst1q_f32((float*)(addr), x)
#define storeu_ps(addr, x) vst1q_f32((float*)(addr), x)
#if MUFFT_NEON_AARCH64
#define moveldup_ps(x) vtrn1q_f32(x, x)
#define movehdup_ps(x) vtrn2q_f32(x, x)
#else
/* ARMv7 NEON has no single-result TRN; vtrnq_f32 returns both interleaves. */
#define moveldup_ps(x) (vtrnq_f32(x, x).val[0])
#define movehdup_ps(x) (vtrnq_f32(x, x).val[1])
#endif
#if MUFFT_NEON_AARCH64
#define unpacklo_pd(a, b) \
    (vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b))))
#define unpackhi_pd(a, b) \
    (vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b))))
#else
/* ARMv7 has no 64-bit NEON zips (and no f64 vectors); combining the d-register
 * halves expresses the same 64-bit lane interleave with plain f32 forms. */
#define unpacklo_pd(a, b) (vcombine_f32(vget_low_f32(a), vget_low_f32(b)))
#define unpackhi_pd(a, b) (vcombine_f32(vget_high_f32(a), vget_high_f32(b)))
#endif

/* Lane construction goes through vdup/vset_lane rather than vector literals,
 * which not all toolchains (notably MSVC ARM64) accept. These are loop
 * invariants in every kernel, so construction cost does not matter. */
static inline float32x4_t mufft_neon_splat_const_complex(float real, float imag)
{
    float32x2_t t = vset_lane_f32(imag, vdup_n_f32(real), 1);
    return vcombine_f32(t, t);
}
#define splat_const_complex(real, imag) mufft_neon_splat_const_complex(real, imag)

static inline float32x4_t mufft_neon_splat_const_dual_complex(float a, float b,
        float real, float imag)
{
    float32x2_t lo = vset_lane_f32(b, vdup_n_f32(a), 1);
    float32x2_t hi = vset_lane_f32(imag, vdup_n_f32(real), 1);
    return vcombine_f32(lo, hi);
}
#define splat_const_dual_complex(a, b, real, imag) \
    mufft_neon_splat_const_dual_complex(a, b, real, imag)

static inline float32x4_t mufft_neon_splat_complex(const void *ptr)
{
    float32x2_t t = vld1_f32((const float*)ptr);
    return vcombine_f32(t, t);
}
#define splat_complex(addr) mufft_neon_splat_complex(addr)

/* addsub(a, b): even lanes a - b, odd lanes a + b (x86 _mm_addsub_ps
 * semantics). NEON has no such instruction; flipping the sign of the even
 * lanes of b turns it into a plain add. This is the unfused complex-multiply
 * path, used on ARM targets without fused multiply-add. */
static inline float32x4_t mufft_neon_addsub(float32x4_t a, float32x4_t b)
{
    const uint32x4_t flip = vreinterpretq_u32_u64(vdupq_n_u64(0x0000000080000000ull));
    float32x4_t bs = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(b), flip));
    return vaddq_f32(a, bs);
}
#define addsub_ps(a, b) mufft_neon_addsub(a, b)

/* fmaddsub(a, b, c): even lanes a*b - c, odd lanes a*b + c. Flipping the sign
 * of the even lanes of c turns it into a fused multiply-accumulate. The
 * 64-bit constant encodes the per-lane sign mask {0x80000000, 0}
 * (little-endian, which both supported ARM ABIs are).
 *
 * This is only defined when the target has fused multiply-add
 * (__ARM_FEATURE_FMA: always on AArch64; on ARMv7 only with VFPv4, e.g.
 * -mfpu=neon-vfpv4). Defining fmaddsub_ps selects the fused accumulate-form
 * complex multiply in the shared kernels. On VFPv3 cores (no FMA) that form
 * would decay to a serialized vmla chain that is measurably slower than the
 * unfused mul+addsub path, so there we leave fmaddsub_ps undefined and the
 * shared cmul falls back to addsub_ps above. */
#if defined(__ARM_FEATURE_FMA)
static inline float32x4_t mufft_neon_fmaddsub(float32x4_t a, float32x4_t b,
        float32x4_t c)
{
    const uint32x4_t flip = vreinterpretq_u32_u64(vdupq_n_u64(0x0000000080000000ull));
    float32x4_t cs = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c), flip));
    return vfmaq_f32(cs, a, b);
}
#define fmaddsub_ps(a, b, c) mufft_neon_fmaddsub(a, b, c)
#endif


/* The shared kernels use exactly three shuffle selectors; each maps to one
 * or two NEON instructions. The switch folds away at compile time since the
 * selector is always a literal constant; an unlisted selector traps. */
static inline float32x4_t mufft_neon_permute(float32x4_t v, int imm)
{
    switch (imm)
    {
        case _MM_SHUFFLE(2, 3, 0, 1): /* swap re/im within each complex */
            return vrev64q_f32(v);
        case _MM_SHUFFLE(1, 0, 3, 2): /* swap the two complex numbers */
            return vextq_f32(v, v, 2);
        case _MM_SHUFFLE(2, 3, 1, 0): /* keep low complex, swap re/im of high */
            return vcombine_f32(vget_low_f32(v), vrev64_f32(vget_high_f32(v)));
        default:
#if defined(_MSC_VER) && !defined(__clang__)
            __debugbreak();
            return v;
#else
            __builtin_trap();
#endif
    }
}
#define permute_ps(a, x) mufft_neon_permute(a, x)

#include "../simd_kernel_impl.h"
#endif
