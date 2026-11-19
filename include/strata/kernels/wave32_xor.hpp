// XOR lane transport adapted from Gufo's XorLane, commit
// 2599ad645276da0ab27bc4f189b4d929e26b2318. The reduction's arithmetic and order
// remain at the call site. Only use this with a complete, active logical wave32.
//
// MIT License
// Copyright (c) 2026 gufo contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#ifndef STRATA_HIP_DPP_TRANSPORT
#define STRATA_HIP_DPP_TRANSPORT 0
#endif

namespace strata::kernels {

__device__ __forceinline__ int wave32_xor(int value, int offset) {
#if defined(STRATA_USE_HIP) && STRATA_HIP_DPP_TRANSPORT && (defined(__gfx1200__) || defined(__gfx1201__))
    switch (offset) {
    case 1: return __builtin_amdgcn_update_dpp(0, value, 0x161, 0xF, 0xF, false);
    case 2: return __builtin_amdgcn_update_dpp(0, value, 0x162, 0xF, 0xF, false);
    case 4: return __builtin_amdgcn_update_dpp(0, value, 0x164, 0xF, 0xF, false);
    case 8: return __builtin_amdgcn_update_dpp(0, value, 0x168, 0xF, 0xF, false);
    case 16: return __builtin_amdgcn_permlanex16(value, value, 0x76543210, 0xfedcba98, false, false);
    }
#endif
    return __shfl_xor_sync(0xffffffffu, value, offset, 32);
}

__device__ __forceinline__ float wave32_xor(float value, int offset) {
    return __int_as_float(wave32_xor(__float_as_int(value), offset));
}

}  // namespace strata::kernels
