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

#ifndef KERNEL_H_X86
#define KERNEL_H_X86
#include "../fft_internal.h"

#undef MANGLE
#if __AVX512F__
#include <immintrin.h>
#define MANGLE(x) x ## _avx512
#elif __AVX2__ && __FMA__
#include <immintrin.h>
#define MANGLE(x) x ## _avx2
#elif __AVX__
#include <immintrin.h>
#define MANGLE(x) x ## _avx
#elif __SSE3__
#include <pmmintrin.h>
#define MANGLE(x) x ## _sse3
#elif __SSE__
#include <xmmintrin.h>
#define MANGLE(x) x ## _sse
#else
#error "This file must be built with x86 SSE/AVX support."
#endif

#if __AVX512F__
#define MM __m512
#define VSIZE 8 // Complex numbers per vector
#define permute_ps(a, x) _mm512_permute_ps(a, x)
#define moveldup_ps(x) _mm512_moveldup_ps(x)
#define movehdup_ps(x) _mm512_movehdup_ps(x)
// vxorps on zmm registers requires AVX512DQ. The integer form is plain AVX512F and costs the same.
#define xor_ps(a, b) (_mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(a), _mm512_castps_si512(b))))
#define add_ps(a, b) _mm512_add_ps(a, b)
#define sub_ps(a, b) _mm512_sub_ps(a, b)
#define mul_ps(a, b) _mm512_mul_ps(a, b)
// There is no vaddsubps at 512-bit width. cmul_ps uses the fmaddsub form instead, see below.
#define fmaddsub_ps(a, b, c) _mm512_fmaddsub_ps(a, b, c)
#define load_ps(addr) _mm512_load_ps((const float*)(addr))
#define loadu_ps(addr) _mm512_loadu_ps((const float*)(addr))
#define store_ps(addr, x) _mm512_store_ps((float*)(addr), x)
#define storeu_ps(addr, x) _mm512_storeu_ps((float*)(addr), x)
#define splat_const_complex(real, imag) _mm512_set4_ps(imag, real, imag, real)
#define splat_const_dual_complex(a, b, real, imag) _mm512_set4_ps(imag, real, b, a)
#define splat_complex(addr) (_mm512_castpd_ps(_mm512_broadcastsd_pd(_mm_load_sd((const double*)(addr)))))
#define unpacklo_pd(a, b) (_mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(a), _mm512_castps_pd(b))))
#define unpackhi_pd(a, b) (_mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(a), _mm512_castps_pd(b))))

/// \brief Interleaves the lower 128-bit chunks (complex pairs) of two vectors.
/// Returns [a.chunk0, b.chunk0, a.chunk1, b.chunk1].
/// This generalizes _mm256_permute2f128_ps(a, b, (2 << 4) | (0 << 0)) to 512-bit width.
static inline __m512 mufft_interleave_lo_512(__m512 a, __m512 b)
{
    const __m512i idx = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    return _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(a), idx, _mm512_castps_pd(b)));
}

/// \brief Interleaves the upper 128-bit chunks (complex pairs) of two vectors.
/// Returns [a.chunk2, b.chunk2, a.chunk3, b.chunk3].
/// This generalizes _mm256_permute2f128_ps(a, b, (3 << 4) | (1 << 0)) to 512-bit width.
static inline __m512 mufft_interleave_hi_512(__m512 a, __m512 b)
{
    const __m512i idx = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    return _mm512_castpd_ps(_mm512_permutex2var_pd(_mm512_castps_pd(a), idx, _mm512_castps_pd(b)));
}
#elif __AVX__
#define MM __m256
#define VSIZE 4 // Complex numbers per vector
#define permute_ps(a, x) _mm256_permute_ps(a, x)
#define moveldup_ps(x) _mm256_moveldup_ps(x)
#define movehdup_ps(x) _mm256_movehdup_ps(x)
#define xor_ps(a, b) _mm256_xor_ps(a, b)
#define add_ps(a, b) _mm256_add_ps(a, b)
#define sub_ps(a, b) _mm256_sub_ps(a, b)
#define mul_ps(a, b) _mm256_mul_ps(a, b)
#define addsub_ps(a, b) _mm256_addsub_ps(a, b)
#if __AVX2__ && __FMA__
#define fmaddsub_ps(a, b, c) _mm256_fmaddsub_ps(a, b, c)
#endif
#define load_ps(addr) _mm256_load_ps((const float*)(addr))
#define loadu_ps(addr) _mm256_loadu_ps((const float*)(addr))
#define store_ps(addr, x) _mm256_store_ps((float*)(addr), x)
#define storeu_ps(addr, x) _mm256_storeu_ps((float*)(addr), x)
#define splat_const_complex(real, imag) _mm256_set_ps(imag, real, imag, real, imag, real, imag, real)
#define splat_const_dual_complex(a, b, real, imag) _mm256_set_ps(imag, real, b, a, imag, real, b, a)
#define splat_complex(addr) (_mm256_castpd_ps(_mm256_broadcast_sd((const double*)(addr))))
#define unpacklo_pd(a, b) (_mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(a), _mm256_castps_pd(b))))
#define unpackhi_pd(a, b) (_mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(a), _mm256_castps_pd(b))))
#else
#define MM __m128
#define VSIZE 2 // Complex numbers per vector
#define permute_ps(a, x) _mm_shuffle_ps(a, a, x)
#define xor_ps(a, b) _mm_xor_ps(a, b)
#define add_ps(a, b) _mm_add_ps(a, b)
#define sub_ps(a, b) _mm_sub_ps(a, b)
#define mul_ps(a, b) _mm_mul_ps(a, b)
#define load_ps(addr) _mm_load_ps((const float*)(addr))
#define loadu_ps(addr) _mm_loadu_ps((const float*)(addr))
#define store_ps(addr, x) _mm_store_ps((float*)(addr), x)
#define storeu_ps(addr, x) _mm_storeu_ps((float*)(addr), x)
#define splat_const_complex(real, imag) _mm_set_ps(imag, real, imag, real)
#define splat_const_dual_complex(a, b, real, imag) _mm_set_ps(imag, real, b, a)

#if __SSE3__
#define addsub_ps(a, b) _mm_addsub_ps(a, b)
#define moveldup_ps(x) _mm_moveldup_ps(x)
#define movehdup_ps(x) _mm_movehdup_ps(x)
#define unpacklo_pd(a, b) (_mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(a), _mm_castps_pd(b))))
#define unpackhi_pd(a, b) (_mm_castpd_ps(_mm_unpackhi_pd(_mm_castps_pd(a), _mm_castps_pd(b))))
#else
#define moveldup_ps(x) permute_ps(x, _MM_SHUFFLE(2, 2, 0, 0))
#define movehdup_ps(x) permute_ps(x, _MM_SHUFFLE(3, 3, 1, 1))
#define unpacklo_pd(a, b) (_mm_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 1, 0)))
#define unpackhi_pd(a, b) (_mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 2, 3, 2)))

static inline __m128 addsub_ps(__m128 a, __m128 b)
{
    const MM flip_signs = splat_const_complex(-0.0f, 0.0f);
    return add_ps(a, xor_ps(b, flip_signs));
}
#endif

static inline __m128 splat_complex(const void *ptr)
{
#if __SSE3__
    __m128d reg = _mm_load_sd((const double*)ptr);
	return _mm_castpd_ps(_mm_unpacklo_pd(reg, reg));
#else
	__m128 reg = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)ptr);
	return _mm_shuffle_ps(reg, reg, _MM_SHUFFLE(1, 0, 1, 0));
#endif
}
#endif

#include "../simd_kernel_impl.h"
#endif
