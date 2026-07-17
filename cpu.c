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

#include "fft_internal.h"
#include <stdint.h>

#ifdef _MSC_VER
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#endif

#ifdef MUFFT_HAVE_X86

/// \brief Wrapper routine for x86 CPUID
static void mufft_x86_cpuid(int func, int flags[4])
{
    // On 32-bit with PIC we are not allowed to clobber the ebx register.
#ifdef __x86_64__
#define REG_b "rbx"
#define REG_S "rsi"
#else
#define REG_b "ebx"
#define REG_S "esi"
#endif

#if defined(__GNUC__)
    asm volatile (
            "mov %%" REG_b ", %%" REG_S "\n"
            "cpuid\n"
            "xchg %%" REG_b ", %%" REG_S "\n"
            : "=a"(flags[0]), "=S"(flags[1]), "=c"(flags[2]), "=d"(flags[3])
            : "a"(func), "c"(0));
#elif defined(_MSC_VER)
    // Use __cpuidex to pin the subleaf to 0; CPUID leaf 7 requires it.
    __cpuidex(flags, func, 0);
#else
#warning "Unknown compiler. Cannot check CPUID with inline assembly."
    memset(flags, 0, 4 * sizeof(int));
#endif
}

/// \brief Wrapper routine for x86 xgetbv
/// Only runs on i686 and above. Needs to be conditionally run.
static uint64_t mufft_xgetbv_x86(uint32_t idx)
{
#if defined(__GNUC__)
    uint32_t eax, edx;
    asm volatile (
            // Older GCC versions (Apple's GCC for example) do 
            // not understand xgetbv instruction.
            // Stamp out the machine code directly.
            ".byte 0x0f, 0x01, 0xd0\n"
            : "=a"(eax), "=d"(edx) : "c"(idx));
    return ((uint64_t)edx << 32) | eax;
#elif _MSC_VER
    return _xgetbv(idx);
#else
#warning "Unknown compiler. Cannot check xgetbv with inline assembly."
    return 0;
#endif
}

unsigned mufft_get_cpu_flags(void)
{
    int flags[4];
    mufft_x86_cpuid(0, flags);

    unsigned max_flag = flags[0];
    if (max_flag < 1) // Does CPUID not support func = 1? (unlikely ...)
    {
        return 0;
    }

    unsigned cpu = 0;

    mufft_x86_cpuid(1, flags);

    if (flags[3] & (1 << 25))
    {
        cpu |= MUFFT_FLAG_CPU_SSE;
    }

    if (flags[2] & (1 << 0))
    {
        cpu |= MUFFT_FLAG_CPU_SSE3;
    }

    const int avx_flags = (1 << 27) | (1 << 28);

    // Must only perform xgetbv check if we have 
    // AVX CPU support (guaranteed to have at least i686).
    if ((flags[2] & avx_flags) == avx_flags)
    {
        uint64_t xcr0 = mufft_xgetbv_x86(0);
        if ((xcr0 & 0x6) == 0x6)
        {
            cpu |= MUFFT_FLAG_CPU_AVX;

            unsigned has_fma = (flags[2] & (1 << 12)) != 0;
            if (max_flag >= 7)
            {
                int ext_flags[4];
                mufft_x86_cpuid(7, ext_flags);

                if ((ext_flags[1] & (1 << 5)) != 0 && has_fma)
                {
                    cpu |= MUFFT_FLAG_CPU_AVX2;
                }

                // Require the common AVX-512 subset (F, DQ, BW, VL) which every
                // AVX-512 CPU since Skylake-X implements. Compilers targeting
                // AVX-512 (MSVC /arch:AVX512, GCC/Clang -march=x86-64-v4) assume
                // this set, so gating on AVX512F alone would not be safe.
                const unsigned avx512_flags =
                        (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);

                // XCR0 must also report that the OS saves opmask and ZMM state.
                if (((unsigned)ext_flags[1] & avx512_flags) == avx512_flags
                        && (xcr0 & 0xe6) == 0xe6)
                {
                    cpu |= MUFFT_FLAG_CPU_AVX512;
                }
            }
        }
    }

    return cpu;
}

#elif defined(MUFFT_HAVE_NEON)

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM) || \
        defined(__ARM_NEON) || defined(__ARM_NEON__)
unsigned mufft_get_cpu_flags(void)
{
    // NEON is guaranteed here: it is a mandatory part of AArch64 and of
    // Windows on ARM, and if this translation unit itself was compiled with
    // NEON as a baseline target feature, the user has declared it mandatory.
    return MUFFT_FLAG_CPU_NEON;
}
#elif defined(__linux__)
#include <sys/auxv.h>
// From <asm/hwcap.h>; defined here so plain libc headers suffice.
#ifndef HWCAP_NEON
#define HWCAP_NEON (1 << 12)
#endif
unsigned mufft_get_cpu_flags(void)
{
    // 32-bit ARMv7 Linux: NEON is an optional CPU feature (the armhf ABI
    // only guarantees VFPv3-D16), so ask the kernel.
    return (getauxval(AT_HWCAP) & HWCAP_NEON) ? MUFFT_FLAG_CPU_NEON : 0;
}
#else
unsigned mufft_get_cpu_flags(void)
{
    // Unknown OS on 32-bit ARM: no reliable way to detect NEON, stay scalar.
    return 0;
}
#endif

#else
unsigned mufft_get_cpu_flags(void)
{
    return 0;
}
#endif

