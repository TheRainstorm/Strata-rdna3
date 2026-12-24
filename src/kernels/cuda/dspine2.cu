// src/kernels/cuda/dspine2.cu - HIP/CUDA kernels for Qwen4-35B-A3B-DSpine2-b8 drafter.
// See include/strata/kernels/dspine2.hpp.
#include "strata/kernels/dspine2.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kacq.cuh"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dspine2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dspine2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + r) >> 16);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float tanh_f(float x) {
    return 2.0f * sigmoid_f(2.0f * x) - 1.0f;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Planar Q8_0 activation quantizer matching dflash2.cu's quant_block bit-for-bit.
// Caller's 32 warp lanes must hold consecutive elements [blk * 32 + 0 .. blk * 32 + 31].
__device__ __forceinline__ void dsp2_quant_block(float v, int blk, int col, int K,
                                                 int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

__device__ __forceinline__ uint32_t ld32u_d(const uint8_t* p) {
#if defined(__HIPCC__)
    return *reinterpret_cast<const uint32_t*>(p);
#else
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
#endif
}

// ============================================================================
// GGUF Quantized Row Dequantization (bit-exact with iq_kernels.cu)
// ============================================================================

__device__ __forceinline__ void get_scale_min_k4_d(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// One warp (lane = 0..31) dequantizes superblock `ibs` (256 floats) of a GGUF row into `dst[0..255]`.
__device__ __forceinline__ void dq_superblock_warp(int ty, const uint8_t* row, int ibs, float* dst, int lane) {
    if (ty == 13) {  // Q5_K (vectorized 32-bit scale & 16-bit q loads)
        const uint8_t* b = row + (size_t) ibs * 176;
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        const uint32_t s0 = ld32u_d(b + 4), s1 = ld32u_d(b + 8), s2 = ld32u_d(b + 12);
        auto sb8 = [&](int idx) -> int {
            const uint32_t sw = idx < 4 ? s0 : (idx < 8 ? s1 : s2);
            return (int) ((sw >> (8 * (idx & 3))) & 0xffu);
        };
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tt = lane + pass * 32;
            const int il = tt >> 4, ir = tt & 15, is = 2 * il;
            float* y = dst + 64 * il + 2 * ir;
            const uint16_t ql2 = *reinterpret_cast<const uint16_t*>(b + 48 + 32 * il + 2 * ir);
            const uint16_t qh2 = *reinterpret_cast<const uint16_t*>(b + 16 + 2 * ir);
            const int sc0 = (is < 4) ? (sb8(is) & 63) : ((sb8(is + 4) & 0xF) | ((sb8(is - 4) >> 6) << 4));
            const int m0  = (is < 4) ? (sb8(is + 4) & 63) : ((sb8(is + 4) >> 4) | ((sb8(is) >> 6) << 4));
            const int is1 = is + 1;
            const int sc1 = (is1 < 4) ? (sb8(is1) & 63) : ((sb8(is1 + 4) & 0xF) | ((sb8(is1 - 4) >> 6) << 4));
            const int m1  = (is1 < 4) ? (sb8(is1 + 4) & 63) : ((sb8(is1 + 4) >> 4) | ((sb8(is1) >> 6) << 4));
            const float d1 = dm.x * (float) sc0, mn1 = dm.y * (float) m0;
            const float d2 = dm.x * (float) sc1, mn2 = dm.y * (float) m1;
            const uint32_t hm0 = 1u << (2 * il), hm1 = hm0 << 1;
            const uint32_t q0 = ql2 & 0xFFu, q1 = ql2 >> 8;
            const uint32_t h0 = qh2 & 0xFFu, h1 = qh2 >> 8;
            y[0]  = fmaf(d1, (float) ((q0 & 0xFu) + ((h0 & hm0) ? 16u : 0u)), -mn1);
            y[1]  = fmaf(d1, (float) ((q1 & 0xFu) + ((h1 & hm0) ? 16u : 0u)), -mn1);
            y[32] = fmaf(d2, (float) ((q0 >> 4)   + ((h0 & hm1) ? 16u : 0u)), -mn2);
            y[33] = fmaf(d2, (float) ((q1 >> 4)   + ((h1 & hm1) ? 16u : 0u)), -mn2);
        }
    } else if (ty == 14) {  // Q6_K
        const block_q6_K* x = reinterpret_cast<const block_q6_K*>(row) + ibs;
        const float d = __half2float(x->d);
#pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const int il = lane;
            const int is = 8 * ip + (il >> 4);
            float* y = dst + 128 * ip + il;
            const uint8_t* ql = x->ql + 64 * ip + il;
            const uint8_t qh = x->qh[32 * ip + il];
            const int8_t* sc = x->scales + is;
            y[0]  = d * sc[0] * (float) ((int8_t) ((ql[0]  & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
            y[32] = d * sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
            y[64] = d * sc[4] * (float) ((int8_t) ((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32);
            y[96] = d * sc[6] * (float) ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
        }
    } else if (ty == 12) {  // Q4_K
        const block_q4_K* x = reinterpret_cast<const block_q4_K*>(row) + ibs;
        const int il = lane >> 3, ir = lane & 7, is = 2 * il;
        float* y = dst + 64 * il + 4 * ir;
        const float dall = __half2float(__low2half(x->dm));
        const float dmin = __half2float(__high2half(x->dm));
        const uint8_t* q = x->qs + 32 * il + 4 * ir;
        uint8_t sc, m;
        get_scale_min_k4_d(is + 0, x->scales, sc, m);
        const float d1 = dall * sc, m1 = dmin * m;
        get_scale_min_k4_d(is + 1, x->scales, sc, m);
        const float d2 = dall * sc, m2 = dmin * m;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            y[l] = d1 * (float) (q[l] & 0xF) - m1;
            y[l + 32] = d2 * (float) (q[l] >> 4) - m2;
        }
    } else if (ty == 8) {  // Q8_0 (8 blocks of 32 per 256)
        const block_q8_0* x = reinterpret_cast<const block_q8_0*>(row) + ibs * 8;
        const int ib = lane & 7, il = lane >> 3;
        const float d = __half2float(x[ib].d);
        float* y = dst + 32 * ib + 8 * il;
#pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = (float) x[ib].qs[8 * il + j] * d;
    } else if (ty == 30) {  // BF16
        const uint16_t* x = reinterpret_cast<const uint16_t*>(row) + ibs * 256 + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = bf16_to_f32(x[j]);
    } else if (ty == 0) {  // F32
        const float* x = reinterpret_cast<const float*>(row) + ibs * 256 + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = x[j];
    }
}

// Register-direct superblock dequantize-accumulate: acc[0..7] += pv * dq(row, ibs) for this lane's 8 fixed dims.
// Zero shared memory, zero barriers — matches dq_superblock_warp's exact element assignment per lane!
__device__ __forceinline__ void dq_superblock_acc_warp(int ty, const uint8_t* row, int ibs, float pv,
                                                       float acc[8], int lane) {
    if (ty == 13) {  // Q5_K (vectorized 32-bit scale & bit loads)
        const uint8_t* b = row + (size_t) ibs * 176;
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        const uint32_t s0 = ld32u_d(b + 4), s1 = ld32u_d(b + 8), s2 = ld32u_d(b + 12);
        auto sb8 = [&](int idx) -> int {
            const uint32_t sw = idx < 4 ? s0 : (idx < 8 ? s1 : s2);
            return (int) ((sw >> (8 * (idx & 3))) & 0xffu);
        };
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tt = lane + pass * 32;
            const int il = tt >> 4, ir = tt & 15, is = 2 * il;
            const uint16_t ql2 = *reinterpret_cast<const uint16_t*>(b + 48 + 32 * il + 2 * ir);
            const uint16_t qh2 = *reinterpret_cast<const uint16_t*>(b + 16 + 2 * ir);
            const int sc0 = (is < 4) ? (sb8(is) & 63) : ((sb8(is + 4) & 0xF) | ((sb8(is - 4) >> 6) << 4));
            const int m0  = (is < 4) ? (sb8(is + 4) & 63) : ((sb8(is + 4) >> 4) | ((sb8(is) >> 6) << 4));
            const int is1 = is + 1;
            const int sc1 = (is1 < 4) ? (sb8(is1) & 63) : ((sb8(is1 + 4) & 0xF) | ((sb8(is1 - 4) >> 6) << 4));
            const int m1  = (is1 < 4) ? (sb8(is1 + 4) & 63) : ((sb8(is1 + 4) >> 4) | ((sb8(is1) >> 6) << 4));
            const float d1 = dm.x * (float) sc0, mn1 = dm.y * (float) m0;
            const float d2 = dm.x * (float) sc1, mn2 = dm.y * (float) m1;
            const uint32_t hm0 = 1u << (2 * il);
            const uint32_t hm1 = hm0 << 1;
            const uint32_t q0 = ql2 & 0xFFu, q1 = ql2 >> 8;
            const uint32_t h0 = qh2 & 0xFFu, h1 = qh2 >> 8;
            const int bo = pass * 4;
            acc[bo + 0] = fmaf(pv, fmaf(d1, (float) ((q0 & 0xFu) + ((h0 & hm0) ? 16u : 0u)), -mn1), acc[bo + 0]);
            acc[bo + 1] = fmaf(pv, fmaf(d1, (float) ((q1 & 0xFu) + ((h1 & hm0) ? 16u : 0u)), -mn1), acc[bo + 1]);
            acc[bo + 2] = fmaf(pv, fmaf(d2, (float) ((q0 >> 4)   + ((h0 & hm1) ? 16u : 0u)), -mn2), acc[bo + 2]);
            acc[bo + 3] = fmaf(pv, fmaf(d2, (float) ((q1 >> 4)   + ((h1 & hm1) ? 16u : 0u)), -mn2), acc[bo + 3]);
        }
    } else if (ty == 14) {  // Q6_K
        const block_q6_K* x = reinterpret_cast<const block_q6_K*>(row) + ibs;
        const float d = __half2float(x->d);
#pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const int il = lane;
            const int is = 8 * ip + (il >> 4);
            const uint8_t* ql = x->ql + 64 * ip + il;
            const uint8_t qh = x->qh[32 * ip + il];
            const int8_t* sc = x->scales + is;
            const int b = ip * 4;
            acc[b + 0] = fmaf(pv, d * sc[0] * (float) ((int8_t) ((ql[0]  & 0xF) | (((qh >> 0) & 3) << 4)) - 32), acc[b + 0]);
            acc[b + 1] = fmaf(pv, d * sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32), acc[b + 1]);
            acc[b + 2] = fmaf(pv, d * sc[4] * (float) ((int8_t) ((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32), acc[b + 2]);
            acc[b + 3] = fmaf(pv, d * sc[6] * (float) ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32), acc[b + 3]);
        }
    } else if (ty == 12) {  // Q4_K
        const block_q4_K* x = reinterpret_cast<const block_q4_K*>(row) + ibs;
        const int il = lane >> 3, ir = lane & 7, is = 2 * il;
        const float dall = __half2float(__low2half(x->dm));
        const float dmin = __half2float(__high2half(x->dm));
        const uint8_t* q = x->qs + 32 * il + 4 * ir;
        uint8_t sc, m;
        get_scale_min_k4_d(is + 0, x->scales, sc, m);
        const float d1 = dall * sc, m1 = dmin * m;
        get_scale_min_k4_d(is + 1, x->scales, sc, m);
        const float d2 = dall * sc, m2 = dmin * m;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            acc[l]     = fmaf(pv, d1 * (float) (q[l] & 0xF) - m1, acc[l]);
            acc[l + 4] = fmaf(pv, d2 * (float) (q[l] >> 4)  - m2, acc[l + 4]);
        }
    } else if (ty == 8) {  // Q8_0
        const block_q8_0* x = reinterpret_cast<const block_q8_0*>(row) + ibs * 8;
        const int ib = lane & 7, il = lane >> 3;
        const float d = __half2float(x[ib].d) * pv;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf((float) x[ib].qs[8 * il + j], d, acc[j]);
    } else if (ty == 30) {  // BF16
        const uint16_t* x = reinterpret_cast<const uint16_t*>(row) + ibs * 256 + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(pv, bf16_to_f32(x[j]), acc[j]);
    } else if (ty == 0) {  // F32
        const float* x = reinterpret_cast<const float*>(row) + ibs * 256 + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(pv, x[j], acc[j]);
    }
}

__device__ __forceinline__ void dq_superblock_store_acc_warp(int ty, const float acc[8], float* dst, int lane) {
    if (ty == 13) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tt = lane + pass * 32;
            const int il = tt >> 4, ir = tt & 15;
            float* y = dst + 64 * il + 2 * ir;
            const int b = pass * 4;
            y[0] = acc[b + 0]; y[1] = acc[b + 1]; y[32] = acc[b + 2]; y[33] = acc[b + 3];
        }
    } else if (ty == 14) {
#pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            float* y = dst + 128 * ip + lane;
            const int b = ip * 4;
            y[0] = acc[b + 0]; y[32] = acc[b + 1]; y[64] = acc[b + 2]; y[96] = acc[b + 3];
        }
    } else if (ty == 12) {
        const int il = lane >> 3, ir = lane & 7;
        float* y = dst + 64 * il + 4 * ir;
#pragma unroll
        for (int l = 0; l < 4; ++l) { y[l] = acc[l]; y[l + 32] = acc[l + 4]; }
    } else if (ty == 8) {
        const int ib = lane & 7, il = lane >> 3;
        float* y = dst + 32 * ib + 8 * il;
#pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = acc[j];
    } else {
        float* y = dst + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = acc[j];
    }
}

// One warp computes dot(dequant(row[0..H-1]), x[0..H-1]) directly in registers without LDS!
__device__ __forceinline__ float dot_gguf_row_warp(int ty, const uint8_t* row, const float* __restrict__ x, int H, int lane) {
    float acc = 0.0f;
    const int n_sb = H / 256;
    if (ty == 13) {  // Q5_K
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row);
        for (int ibs = 0; ibs < n_sb; ++ibs) {
            const float dall = __half2float(__low2half(blk[ibs].dm));
            const float dmin = __half2float(__high2half(blk[ibs].dm));
            const float* xb = x + ibs * 256;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int tt = lane + pass * 32;
                const int il = tt >> 4, ir = tt & 15, is = 2 * il;
                const int o0 = 64 * il + 2 * ir;
                const uint8_t* ql = blk[ibs].qs + 32 * il + 2 * ir;
                const uint8_t* qh = blk[ibs].qh + 2 * ir;
                uint8_t sc, m;
                get_scale_min_k4_d(is + 0, blk[ibs].scales, sc, m);
                const float d1 = dall * sc, m1 = dmin * m;
                get_scale_min_k4_d(is + 1, blk[ibs].scales, sc, m);
                const float d2 = dall * sc, m2 = dmin * m;
                uint8_t hm = (uint8_t) (1u << (2 * il));
                acc = fmaf(d1 * (float) ((ql[0] & 0xF) + ((qh[0] & hm) ? 16 : 0)) - m1, xb[o0 + 0], acc);
                acc = fmaf(d1 * (float) ((ql[1] & 0xF) + ((qh[1] & hm) ? 16 : 0)) - m1, xb[o0 + 1], acc);
                hm <<= 1;
                acc = fmaf(d2 * (float) ((ql[0] >> 4) + ((qh[0] & hm) ? 16 : 0)) - m2, xb[o0 + 32], acc);
                acc = fmaf(d2 * (float) ((ql[1] >> 4) + ((qh[1] & hm) ? 16 : 0)) - m2, xb[o0 + 33], acc);
            }
        }
    } else if (ty == 14) {  // Q6_K
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row);
        for (int ibs = 0; ibs < n_sb; ++ibs) {
            const float d = __half2float(blk[ibs].d);
            const float* xb = x + ibs * 256;
#pragma unroll
            for (int ip = 0; ip < 2; ++ip) {
                const int il = lane;
                const int is = 8 * ip + (il >> 4);
                const int o0 = 128 * ip + il;
                const uint8_t* ql = blk[ibs].ql + 64 * ip + il;
                const uint8_t qh = blk[ibs].qh[32 * ip + il];
                const int8_t* sc = blk[ibs].scales + is;
                acc = fmaf(d * sc[0] * (float) ((int8_t) ((ql[0]  & 0xF) | (((qh >> 0) & 3) << 4)) - 32), xb[o0 + 0],  acc);
                acc = fmaf(d * sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32), xb[o0 + 32], acc);
                acc = fmaf(d * sc[4] * (float) ((int8_t) ((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32), xb[o0 + 64], acc);
                acc = fmaf(d * sc[6] * (float) ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32), xb[o0 + 96], acc);
            }
        }
    } else if (ty == 8) {  // Q8_0
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row);
        const int n_b = H / 32;
        for (int b = 0; b < n_b; ++b) {
            const float d = __half2float(blk[b].d);
            acc = fmaf((float) blk[b].qs[lane] * d, x[b * 32 + lane], acc);
        }
    } else if (ty == 30) {  // BF16
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
        for (int i = lane * 4; i < H; i += 128) {
            const uint2 w4 = *reinterpret_cast<const uint2*>(w + i);
            const float4 xv = *reinterpret_cast<const float4*>(x + i);
            acc = fmaf(bf16_to_f32((uint16_t) (w4.x & 0xFFFFu)), xv.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t) (w4.x >> 16)),    xv.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t) (w4.y & 0xFFFFu)), xv.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t) (w4.y >> 16)),    xv.w, acc);
        }
    } else if (ty == 0) {  // F32
        const float* w = reinterpret_cast<const float*>(row);
        for (int i = lane * 4; i < H; i += 128) {
            const float4 wv = *reinterpret_cast<const float4*>(w + i);
            const float4 xv = *reinterpret_cast<const float4*>(x + i);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    }
    return warp_sum(acc);
}

// ============================================================================
// Small-K BF16 GEMM (n_in <= 384, n_in % 128 == 0, specialized on NC = 1, 6, 7)
// Pre-stages activated X in LDS once per block (avoids 2048x redundant silu/swiglu
// recomputation) and uses 128-bit uint4 BF16 loads (8 BF16/lane).
// ============================================================================

template <int ACT_MODE, bool ADD_Y, int NC>
__global__ void __launch_bounds__(256) bf16_gemm_kernel(const uint16_t* __restrict__ w,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y,
                                                        int n_in, int n_out,
                                                        const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    __shared__ float xs[NC][384];
    const int x_stride = (ACT_MODE == 2) ? (2 * n_in) : n_in;
    const int tot_x = NC * n_in;
    for (int idx = tid; idx < tot_x; idx += 256) {
        const int c = idx / n_in;
        const int k = idx - c * n_in;
        float v = x[(size_t) c * x_stride + k];
        if constexpr (ACT_MODE == 1) {
            v = silu_f(v);
        } else if constexpr (ACT_MODE == 2) {
            v = silu_f(v) * x[(size_t) c * x_stride + n_in + k];
        }
        xs[c][k] = v;
    }
    __syncthreads();
    if (row >= n_out) return;

    const uint16_t* wr = w + (size_t) row * n_in;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if (n_in == 128) {
        const int k = lane * 4;
        const uint2 wv = *reinterpret_cast<const uint2*>(wr + k);
        const float w0 = bf16_to_f32((uint16_t) (wv.x & 0xFFFFu));
        const float w1 = bf16_to_f32((uint16_t) (wv.x >> 16));
        const float w2 = bf16_to_f32((uint16_t) (wv.y & 0xFFFFu));
        const float w3 = bf16_to_f32((uint16_t) (wv.y >> 16));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 xv = *reinterpret_cast<const float4*>(&xs[c][k]);
            acc[c] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[c]))));
        }
    } else {
        for (int k = lane * 8; k < n_in; k += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const float w0 = bf16_to_f32((uint16_t) (wv.x & 0xFFFFu));
            const float w1 = bf16_to_f32((uint16_t) (wv.x >> 16));
            const float w2 = bf16_to_f32((uint16_t) (wv.y & 0xFFFFu));
            const float w3 = bf16_to_f32((uint16_t) (wv.y >> 16));
            const float w4 = bf16_to_f32((uint16_t) (wv.z & 0xFFFFu));
            const float w5 = bf16_to_f32((uint16_t) (wv.z >> 16));
            const float w6 = bf16_to_f32((uint16_t) (wv.w & 0xFFFFu));
            const float w7 = bf16_to_f32((uint16_t) (wv.w >> 16));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 xa = *reinterpret_cast<const float4*>(&xs[c][k]);
                const float4 xb = *reinterpret_cast<const float4*>(&xs[c][k + 4]);
                float a = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, fmaf(w3, xa.w, acc[c]))));
                acc[c] = fmaf(w4, xb.x, fmaf(w5, xb.y, fmaf(w6, xb.z, fmaf(w7, xb.w, a))));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0) {
            const size_t idx = (size_t) c * n_out + row;
            y[idx] = ADD_Y ? (y[idx] + v) : v;
        }
    }
}

// ============================================================================
// Elementwise helpers
// ============================================================================

__global__ void silu_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int n) { STRATA_KACQ();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = silu_f(x[i]);
}

__global__ void __launch_bounds__(256) silu_quant_kernel(const float* __restrict__ x, int K,
                                                         int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    const float v = silu_f(x[(size_t) col * K + blk * 32 + lane]);
    dsp2_quant_block(v, blk, col, K, xq, xd);
}

struct Dsp2BatchMats {
    const int8_t* q[6];
    const __half* d[6];
    float* y[6];
};

// Batched independent NC=1 Q8 GEMV (matches df2_gemm<4,1,STEPS,PF,1> bit-for-bit across B matrices in 1 launch).
template <int STEPS, int PF>
__global__ void __launch_bounds__(128) gemv_batched_q8_kernel(Dsp2BatchMats bm, const int8_t* __restrict__ xq,
                                                              const float* __restrict__ xd, int n_out) { STRATA_KACQ();
    static_assert(STEPS % PF == 0, "whole prefetch groups");
    constexpr int n_in = STEPS * 512, nb = n_in / 32;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * 4 + warp;
    const int row0 = (wg >> 3) * 8, sub = wg & 7;
    if (row0 + sub >= n_out) return;
    const int4* wq = reinterpret_cast<const int4*>(bm.q[b] + (size_t) row0 * n_in) + lane + sub * 32;
    const __half* wd = bm.d[b] + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq + (size_t) b * n_in) + lane;
    const float* xdb = xd + (size_t) b * nb + (lane >> 1);
    float acc = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < STEPS; s0 += PF) {
        int4 w[PF];
        float dw[PF];
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            w[p] = wq[(size_t) (s0 + p) * 256];
            dw[p] = __half2float(wd[(size_t) (s0 + p) * 128]);
        }
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int st = s0 + p;
            const float xs = xdb[st * 16];
            const int4 x = xv[st * 32];
            int isum = STRATA_DP4A(w[p].x, x.x, 0);
            isum = STRATA_DP4A(w[p].y, x.y, isum);
            isum = STRATA_DP4A(w[p].z, x.z, isum);
            isum = STRATA_DP4A(w[p].w, x.w, isum);
            acc = fmaf(dw[p] * xs, (float) isum, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) bm.y[b][row0 + sub] = acc;
}

__global__ void add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) { STRATA_KACQ();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) { STRATA_KACQ();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f32_to_bf16(x[i]);
}

__global__ void __launch_bounds__(256) rmsnorm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                          float* __restrict__ y, int D, float eps) { STRATA_KACQ();
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    const float* xr = x + (size_t) r * D;
    float* yr = y + (size_t) r * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { const float v = xr[i]; ss = fmaf(v, v, ss); }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) D + eps);
    for (int i = tid; i < D; i += 256) yr[i] = xr[i] * inv * w[i];
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gu, float* __restrict__ y, int rows, int d_ff) { STRATA_KACQ();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * d_ff) return;
    const int r = i / d_ff, c = i % d_ff;
    const float g = gu[(size_t) r * (2 * d_ff) + c];
    const float u = gu[(size_t) r * (2 * d_ff) + d_ff + c];
    y[i] = silu_f(g) * u;
}

// ============================================================================
// Stage 1: Entry & 5-Layer Target Context Conditioning
// ============================================================================

__global__ void __launch_bounds__(256) aux5_rmsnorm_kernel(const float* __restrict__ aux_prev,
                                                           const int32_t* __restrict__ valid_prev,
                                                           const float* __restrict__ aux_norms5,
                                                           float* __restrict__ aux_cat, float eps,
                                                           int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int t = blockIdx.x;  // 0..4
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    float* out = aux_cat ? (aux_cat + (size_t) t * D) : nullptr;
    if (*valid_prev == 0) {
        for (int blk = warp; blk < 64; blk += 8) {
            const int i = blk * 32 + lane;
            if (out) out[i] = 0.0f;
            if (xq) dsp2_quant_block(0.0f, t * 64 + blk, 0, 5 * D, xq, xd);
        }
        return;
    }
    const float* in = aux_prev + (size_t) t * D;
    const float* nw = aux_norms5 + (size_t) t * D;
    __shared__ float red[8];
    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float v = in[i];
        xv[j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float ov = xv[j] * inv * nw[i];
        if (out) out[i] = ov;
        if (xq) dsp2_quant_block(ov, t * 64 + blk, 0, 5 * D, xq, xd);
    }
}

__global__ void __launch_bounds__(256) entry_dual_eh_norm_kernel(const float* __restrict__ raw_e_a,
                                                                 const float* __restrict__ h_fused,
                                                                 const int32_t* __restrict__ valid_prev,
                                                                 const float* __restrict__ mtp_ew,
                                                                 const float* __restrict__ mtp_hw,
                                                                 const float* __restrict__ si_ew,
                                                                 const float* __restrict__ si_hw,
                                                                 float* __restrict__ mtp_cat,
                                                                 float* __restrict__ si_cat,
                                                                 float* __restrict__ anc_rms_out,
                                                                 float eps,
                                                                 int8_t* __restrict__ xq_mtp, float* __restrict__ xd_mtp,
                                                                 int8_t* __restrict__ xq_si,  float* __restrict__ xd_si) { STRATA_KACQ();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    __shared__ float red_e[8], red_h[8];
    const bool vp = (*valid_prev != 0);
    float ev[8], hv[8];
    float se = 0.0f, sh = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float e = raw_e_a[i];
        ev[j] = e;
        se = fmaf(e, e, se);
        if (vp) {
            const float h = h_fused[i];
            hv[j] = h;
            sh = fmaf(h, h, sh);
        } else {
            hv[j] = 0.0f;
        }
    }
    se = warp_sum(se);
    sh = warp_sum(sh);
    if (lane == 0) { red_e[warp] = se; red_h[warp] = sh; }
    __syncthreads();
    float tot_e = 0.0f, tot_h = 0.0f;
    for (int k = 0; k < 8; ++k) { tot_e += red_e[k]; tot_h += red_h[k]; }
    const float e_ms = tot_e / (float) D;
    if (tid == 0) *anc_rms_out = sqrtf(fmaxf(e_ms, 1.0e-6f));
    const float e_inv = rsqrtf(e_ms + eps);
    const float h_inv = vp ? rsqrtf(tot_h / (float) D + eps) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float e = ev[j] * e_inv;
        const float me = e * mtp_ew[i];
        const float sie = e * si_ew[i];
        const float mh = vp ? (hv[j] * h_inv * mtp_hw[i]) : 0.0f;
        const float sih = vp ? (hv[j] * h_inv * si_hw[i]) : 0.0f;
        if (mtp_cat) { mtp_cat[i] = me; mtp_cat[D + i] = mh; }
        if (si_cat)  { si_cat[i] = sie; si_cat[D + i] = sih; }
        if (xq_mtp) {
            dsp2_quant_block(me, blk, 0, 2 * D, xq_mtp, xd_mtp);
            dsp2_quant_block(mh, 64 + blk, 0, 2 * D, xq_mtp, xd_mtp);
        }
        if (xq_si) {
            dsp2_quant_block(sie, blk, 0, 2 * D, xq_si, xd_si);
            dsp2_quant_block(sih, 64 + blk, 0, 2 * D, xq_si, xd_si);
        }
    }
}

__global__ void __launch_bounds__(256) ctx_prepare_kernel(const float* __restrict__ aux_prev,
                                                          const float* __restrict__ h_prev,
                                                          const int32_t* __restrict__ valid_prev,
                                                          const float* __restrict__ probs_5x6,
                                                          float* __restrict__ taps6_flat,
                                                          float* __restrict__ res_ctx5,
                                                          int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int d = blk * 32 + lane;
    constexpr int D = 2048;
    if (d >= D) return;
    const bool vp = (*valid_prev != 0);
    float t[6];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        t[j] = vp ? aux_prev[j * D + d] : 0.0f;
        if (taps6_flat) taps6_flat[j * D + d] = t[j];
        if (xq) dsp2_quant_block(t[j], j * 64 + blk, 0, 6 * D, xq, xd);
    }
    t[5] = vp ? h_prev[d] : 0.0f;
    if (taps6_flat) taps6_flat[5 * D + d] = t[5];
    if (xq) dsp2_quant_block(t[5], 5 * 64 + blk, 0, 6 * D, xq, xd);
#pragma unroll
    for (int l = 0; l < 5; ++l) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 6; ++j) acc = fmaf(probs_5x6[l * 6 + j], t[j], acc);
        res_ctx5[l * D + d] = acc;
    }
}

__global__ void __launch_bounds__(256) ctx5_add_rmsnorm_kernel(const float* __restrict__ base_ctx,
                                                               const float* __restrict__ res_ctx5,
                                                               const float* __restrict__ ctx_norm_w,
                                                               float* __restrict__ ctx5_n, float eps,
                                                               int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int l = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    __shared__ float red[8];
    const float* rc = res_ctx5 + (size_t) l * D;
    float* out = ctx5_n ? (ctx5_n + (size_t) l * D) : nullptr;
    float sv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float v = base_ctx[i] + rc[i];
        sv[j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float ov = sv[j] * inv * ctx_norm_w[i];
        if (out) out[i] = ov;
        if (xq) dsp2_quant_block(ov, blk, l, D, xq, xd);
    }
}

__global__ void __launch_bounds__(256) slot_init_assemble_kernel(const float* __restrict__ raw_e_a,
                                                                 const float* __restrict__ mtp_delta,
                                                                 const float* __restrict__ mtp_gate,
                                                                 const float* __restrict__ tail_delta,
                                                                 const float* __restrict__ slot_embed,
                                                                 const float* __restrict__ anc_rms,
                                                                 const int32_t* __restrict__ valid_prev,
                                                                 const float* __restrict__ ctx0,
                                                                 const float* __restrict__ ctx0_gate,
                                                                 const float* __restrict__ in_ln0,
                                                                 float* __restrict__ h_out,
                                                                 float* __restrict__ hn0_out, float eps,
                                                                 int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int s = blockIdx.x;  // 0..6
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    const bool vp = (*valid_prev != 0);
    const float arms = *anc_rms;
    __shared__ float red[8];
    float hreg[8];
    float ss = 0.0f;
    float* hs = h_out + (size_t) s * D;
    float* hns = hn0_out + (size_t) s * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        float hv;
        if (s == 0) {
            hv = raw_e_a[i] + (vp ? (mtp_delta[i] * mtp_gate[i]) : 0.0f);
        } else {
            const float se = slot_embed[(s - 1) * D + i];
            const float td = vp ? tail_delta[(s - 1) * D + i] : 0.0f;
            hv = arms * (se + td);
        }
        if (vp) hv = fmaf(ctx0[i], ctx0_gate[i], hv);
        hs[i] = hv;
        hreg[j] = hv;
        ss = fmaf(hv, hv, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float hnv = hreg[j] * inv * in_ln0[i];
        hns[i] = hnv;
        if (xq) dsp2_quant_block(hnv, blk, s, D, xq, xd);
    }
}

// ============================================================================
// Dynamic 2-Tap Sublayer Conv + Optional Q-Steer
// ============================================================================

__global__ void __launch_bounds__(256) conv2_prep_steer_kernel(const float* __restrict__ hn,
                                                               const float* __restrict__ c_dyn,
                                                               const float* __restrict__ base4,
                                                               const float* __restrict__ q_steer,
                                                               float steer_scale,
                                                               float* __restrict__ hn_conv,
                                                               float* __restrict__ hq_out,
                                                               float* __restrict__ hkv_out,
                                                               int8_t* __restrict__ xq0, float* __restrict__ xd0,
                                                               int8_t* __restrict__ xq1, float* __restrict__ xd1) { STRATA_KACQ();
    const int b = blockIdx.y;  // 0..6
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int d = blk * 32 + lane;
    constexpr int D = 2048;
    if (d >= D) return;
    const int g = d >> 4;  // d / 16
    const int cb = b * 512;
    float acc = (base4[d] + c_dyn[cb + g]) * hn[b * D + d];
    if (b > 0) {
        acc = fmaf(base4[D + d] + c_dyn[cb + 128 + g], hn[(b - 1) * D + d], acc);
    }
    const size_t idx = (size_t) b * D + d;
    if (hn_conv) hn_conv[idx] = acc;
    if (q_steer != nullptr) {
        const float st = q_steer[idx] * steer_scale;
        const float hqv = acc + st;
        const float hkvv = fmaf(0.5f, st, acc);
        if (hq_out != nullptr) hq_out[idx] = hqv;
        if (hkv_out != nullptr) hkv_out[idx] = hkvv;
        if (xq0 != nullptr) dsp2_quant_block(hqv, blk, b, D, xq0, xd0);
        if (xq1 != nullptr) dsp2_quant_block(hkvv, blk, b, D, xq1, xd1);
    } else {
        if (xq0 != nullptr) dsp2_quant_block(acc, blk, b, D, xq0, xd0);
    }
}

__global__ void __launch_bounds__(256) conv2_finish_add_rmsnorm_kernel(const float* __restrict__ sub,
                                                                       const float* __restrict__ c_dyn,
                                                                       const float* __restrict__ base4,
                                                                       const float* __restrict__ res,
                                                                       const float* __restrict__ norm_w,
                                                                       float* __restrict__ h_out,
                                                                       float* __restrict__ hn_out,
                                                                       float eps,
                                                                       int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int b = blockIdx.x;  // 0..6
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    __shared__ float red[8];
    const int cb = b * 512 + 256;
    float hreg[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = (warp + j * 8) * 32 + lane;
        const int g = d >> 4;
        float acc = (base4[2 * D + d] + c_dyn[cb + g]) * sub[b * D + d];
        if (b > 0) {
            acc = fmaf(base4[3 * D + d] + c_dyn[cb + 128 + g], sub[(b - 1) * D + d], acc);
        }
        const float hv = res[b * D + d] + acc;
        h_out[b * D + d] = hv;
        hreg[j] = hv;
        if (norm_w != nullptr) ss = fmaf(hv, hv, ss);
    }
    if (norm_w == nullptr || (hn_out == nullptr && xq == nullptr)) return;
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int d = blk * 32 + lane;
        const float hnv = hreg[j] * inv * norm_w[d];
        if (hn_out) hn_out[b * D + d] = hnv;
        if (xq) dsp2_quant_block(hnv, blk, b, D, xq, xd);
    }
}

// ============================================================================
// Stage 2A: QSA Reader
// ============================================================================

__global__ void __launch_bounds__(256) qsa_qkv_prep_kernel(const float* __restrict__ q_in,
                                                           const float* __restrict__ k_in,
                                                           const float* __restrict__ v_in,
                                                           const int32_t* __restrict__ anc_pos,
                                                           float theta,
                                                           const float* __restrict__ q_norm_1p,
                                                           const float* __restrict__ q_scale_1p,
                                                           const float* __restrict__ k_norm_1p,
                                                           float* __restrict__ q_rot,
                                                           float* __restrict__ k_blk,
                                                           float* __restrict__ v_blk,
                                                           float eps) { STRATA_KACQ();
    const int s = blockIdx.x;    // 0..6
    const int hid = blockIdx.y;  // 0..15 = Q heads, 16..17 = KV heads
    const int d = threadIdx.x;   // 0..255
    const int warp = d >> 5, lane = d & 31;
    __shared__ float red[8];
    __shared__ float tmp[64];

    const double pos = (double) (*anc_pos + s);
    float c_val = 1.0f, s_val = 0.0f;
    if (d < 64) {
        const int r = d & 31;
        const double inv = exp2(-(double) (2 * r) * (1.0 / 64.0) * log2((double) theta));
        double ang = pos * inv;
        const double two_pi = 6.283185307179586476925286766559;
        ang -= two_pi * rint(ang / two_pi);
        sincosf((float) ang, &s_val, &c_val);
    }

    if (hid < 16) {
        const float* src = q_in + (size_t) s * 8192 + hid * 512;
        const float x = src[d];
        float ss = warp_sum(x * x);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        const float v = x * rsqrtf(tot / 256.0f + eps) * q_norm_1p[d];
        if (d < 64) tmp[d] = v;
        __syncthreads();
        float res = v;
        if (d < 32) res = v * c_val - tmp[d + 32] * s_val;
        else if (d < 64) res = v * c_val + tmp[d - 32] * s_val;
        q_rot[((size_t) s * 16 + hid) * 256 + d] = res * q_scale_1p[hid * 256 + d];
    } else {
        const int kvh = hid - 16;
        const float x = k_in[(size_t) s * 512 + kvh * 256 + d];
        float ss = warp_sum(x * x);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        const float v = x * rsqrtf(tot / 256.0f + eps) * k_norm_1p[d];
        if (d < 64) tmp[d] = v;
        __syncthreads();
        float res = v;
        if (d < 32) res = v * c_val - tmp[d + 32] * s_val;
        else if (d < 64) res = v * c_val + tmp[d - 32] * s_val;
        k_blk[((size_t) s * 2 + kvh) * 256 + d] = res;
        v_blk[((size_t) s * 2 + kvh) * 256 + d] = v_in[(size_t) s * 512 + kvh * 256 + d];
    }
}

__device__ __forceinline__ void load4_kv_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * 256 + d0;
    const uint2 raw = *reinterpret_cast<const uint2*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ void load4_kv_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * 256 + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (256 / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
    out[0] = (float) c[0] * sc; out[1] = (float) c[1] * sc;
    out[2] = (float) c[2] * sc; out[3] = (float) c[3] * sc;
}

__device__ __forceinline__ void load4_kv_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bph = (256 / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0, rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bph) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem < 16) ? rem : (rem - 16);
    const uint8_t* qs = blk->qs + j;
    if (rem < 16) {
        for (int k = 0; k < 4; ++k) out[k] = (float) ((int) (qs[k] & 0x0F) - 8) * d;
    } else {
        for (int k = 0; k < 4; ++k) out[k] = (float) ((int) (qs[k] >> 4) - 8) * d;
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(256) qsa_splitk_attn_kernel(const float* __restrict__ q_rot,
                                                              QsaAttnPools p, int page_size,
                                                              const int32_t* __restrict__ sel_slots,
                                                              const int32_t* __restrict__ sel_cnt,
                                                              float* __restrict__ o_part,
                                                              float* __restrict__ lse_part,
                                                              int split_k) { STRATA_KACQ();
    const int sk = blockIdx.x;
    const int kvh = blockIdx.y;  // 0..1
    const int qg = blockIdx.z;   // 0 (queries 0..31), 1 (queries 32..55)
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    const int n_sel = *sel_cnt;
    const int per = (n_sel + split_k - 1) / split_k;
    const int c0 = sk * per;
    const int c1 = min(n_sel, c0 + per);
    const size_t part_base = ((size_t) kvh * split_k + sk) * 56;

    if (c0 >= c1 || n_sel <= 0) {
        for (int i = 0; i < 4; ++i) {
            const int qi = qg * 32 + warp * 4 + i;
            if (qi < 56) {
                if (lane == 0) lse_part[part_base + qi] = -1.0e30f;
                float* op = o_part + (part_base + qi) * 256 + lane * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) op[j] = 0.0f;
            }
        }
        return;
    }

    // Load 4 queries x 8 dims into registers
    float qr[4][8];
    float oreg[4][8];
    float mv[4], lv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = qg * 32 + warp * 4 + i;
        mv[i] = -1.0e30f;
        lv[i] = 0.0f;
        if (qi < 56) {
            const int s = qi >> 3;
            const int gh = qi & 7;
            const float* qp = q_rot + ((size_t) s * 16 + kvh * 8 + gh) * 256 + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qp);
            const float4 qb = *reinterpret_cast<const float4*>(qp + 4);
            qr[i][0] = qa.x; qr[i][1] = qa.y; qr[i][2] = qa.z; qr[i][3] = qa.w;
            qr[i][4] = qb.x; qr[i][5] = qb.y; qr[i][6] = qb.z; qr[i][7] = qb.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[i][j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) oreg[i][j] = 0.0f;
    }

    __shared__ __align__(16) float Ks[4][256];
    __shared__ __align__(16) float Vs[4][256];
    __shared__ int8_t vflag[4];

    const int u_ld = tid >> 6;        // 0..3
    const int d0_ld = (tid & 63) * 4; // 0, 4, ..., 252

    for (int cb = c0; cb < c1; cb += 4) {
        const int c = cb + u_ld;
        bool ok = false;
        long long row = -1;
        if (c < c1) {
            const int cell = sel_slots[c];
            if (cell >= 0) {
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) {
                    row = (page * 2 + kvh) * page_size + (cell % page_size);
                    ok = true;
                }
            }
        }
        if ((tid & 63) == 0) vflag[u_ld] = ok ? 1 : 0;
        if (ok) {
            float kv4[4], vv4[4];
            if constexpr (KV_MODE == 0) {
                load4_kv_f16(p, false, row, d0_ld, kv4);
                load4_kv_f16(p, true,  row, d0_ld, vv4);
            } else if constexpr (KV_MODE == 1) {
                load4_kv_q8(p, false, row, d0_ld, kv4);
                load4_kv_q8(p, true,  row, d0_ld, vv4);
            } else if constexpr (KV_MODE == 3) {
                load4_kv_q8(p, false, row, d0_ld, kv4);
                load4_kv_q4(p, true,  row, d0_ld, vv4);
            } else {
                load4_kv_q4(p, false, row, d0_ld, kv4);
                load4_kv_q4(p, true,  row, d0_ld, vv4);
            }
            *reinterpret_cast<float4*>(&Ks[u_ld][d0_ld]) = make_float4(kv4[0], kv4[1], kv4[2], kv4[3]);
            *reinterpret_cast<float4*>(&Vs[u_ld][d0_ld]) = make_float4(vv4[0], vv4[1], vv4[2], vv4[3]);
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (!vflag[u]) continue;
            const float4 ka = *reinterpret_cast<const float4*>(&Ks[u][lane * 8]);
            const float4 kb = *reinterpret_cast<const float4*>(&Ks[u][lane * 8 + 4]);
            const float4 va = *reinterpret_cast<const float4*>(&Vs[u][lane * 8]);
            const float4 vb = *reinterpret_cast<const float4*>(&Vs[u][lane * 8 + 4]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float dot = qr[i][0] * ka.x + qr[i][1] * ka.y + qr[i][2] * ka.z + qr[i][3] * ka.w
                          + qr[i][4] * kb.x + qr[i][5] * kb.y + qr[i][6] * kb.z + qr[i][7] * kb.w;
                dot = warp_sum(dot) * 0.0625f;
                const float mn = fmaxf(mv[i], dot);
                const float a0 = __expf(mv[i] - mn);
                const float pj = __expf(dot - mn);
                lv[i] = lv[i] * a0 + pj;
                mv[i] = mn;
                oreg[i][0] = fmaf(pj, va.x, oreg[i][0] * a0);
                oreg[i][1] = fmaf(pj, va.y, oreg[i][1] * a0);
                oreg[i][2] = fmaf(pj, va.z, oreg[i][2] * a0);
                oreg[i][3] = fmaf(pj, va.w, oreg[i][3] * a0);
                oreg[i][4] = fmaf(pj, vb.x, oreg[i][4] * a0);
                oreg[i][5] = fmaf(pj, vb.y, oreg[i][5] * a0);
                oreg[i][6] = fmaf(pj, vb.z, oreg[i][6] * a0);
                oreg[i][7] = fmaf(pj, vb.w, oreg[i][7] * a0);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = qg * 32 + warp * 4 + i;
        if (qi >= 56) continue;
        const bool has = lv[i] > 0.0f;
        const float inv_l = has ? (1.0f / lv[i]) : 0.0f;
        if (lane == 0) lse_part[part_base + qi] = has ? (mv[i] + logf(lv[i])) : -1.0e30f;
        float* op = o_part + (part_base + qi) * 256 + lane * 8;
        *reinterpret_cast<float4*>(op)     = make_float4(oreg[i][0] * inv_l, oreg[i][1] * inv_l, oreg[i][2] * inv_l, oreg[i][3] * inv_l);
        *reinterpret_cast<float4*>(op + 4) = make_float4(oreg[i][4] * inv_l, oreg[i][5] * inv_l, oreg[i][6] * inv_l, oreg[i][7] * inv_l);
    }
}

__global__ void __launch_bounds__(256) qsa_combine_blk7_sink_gate_kernel(const float* __restrict__ q_rot,
                                                                         const float* __restrict__ k_blk,
                                                                         const float* __restrict__ v_blk,
                                                                         const float* __restrict__ q_in_raw,
                                                                         const float* __restrict__ o_part,
                                                                         const float* __restrict__ lse_part,
                                                                         const float* __restrict__ sink_logits,
                                                                         float* __restrict__ ao_heads,
                                                                         float* __restrict__ qsa_stats,
                                                                         int split_k,
                                                                         int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int s = blockIdx.x;    // 0..6
    const int h = blockIdx.y;    // 0..15
    const int d = threadIdx.x;   // 0..255
    const int warp = d >> 5, lane = d & 31;
    const int kvh = h >> 3, gsub = h & 7;
    const int m_row = s * 8 + gsub;
    __shared__ float red[8];

    // 1. Combine Split-K prefix
    float m_pre = -1.0e30f, l_pre = 0.0f, o_pre = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const size_t idx = ((size_t) kvh * split_k + sk) * 56 + m_row;
        const float lse_k = lse_part[idx];
        if (lse_k > -1.0e20f) {
            const float ok = o_part[idx * 256 + d];
            const float m_new = fmaxf(m_pre, lse_k);
            const float a0 = __expf(m_pre - m_new);
            const float a1 = __expf(lse_k - m_new);
            o_pre = o_pre * a0 + ok * a1;
            l_pre = l_pre * a0 + a1;
            m_pre = m_new;
        }
    }
    float lse_pre = -1.0e30f;
    if (l_pre > 0.0f) {
        o_pre /= l_pre;
        lse_pre = m_pre + logf(l_pre);
    }

    // 2. Exact 7x7 causal in-block attention (j = 0..s)
    const float qs = q_rot[((size_t) s * 16 + h) * 256 + d];
    float m_blk = -1.0e30f, l_blk = 0.0f, o_blk = 0.0f;
    for (int j = 0; j <= s; ++j) {
        const float kj = k_blk[((size_t) j * 2 + kvh) * 256 + d];
        const float vj = v_blk[((size_t) j * 2 + kvh) * 256 + d];
        float p = warp_sum(qs * kj);
        if (lane == 0) red[warp] = p;
        __syncthreads();
        float sc = 0.0f;
        for (int w = 0; w < 8; ++w) sc += red[w];
        sc *= 0.0625f;
        const float m_new = fmaxf(m_blk, sc);
        const float a0 = __expf(m_blk - m_new);
        const float pj = __expf(sc - m_new);
        o_blk = fmaf(pj, vj, o_blk * a0);
        l_blk = l_blk * a0 + pj;
        m_blk = m_new;
        __syncthreads();
    }
    o_blk /= l_blk;
    const float lse_blk = m_blk + logf(l_blk);

    // 3. Merge prefix + block + sink_logits
    float lse_kv = lse_blk;
    if (lse_pre > -1.0e20f) {
        const float m_kv = fmaxf(lse_pre, lse_blk);
        lse_kv = m_kv + logf(__expf(lse_pre - m_kv) + __expf(lse_blk - m_kv));
    }
    const float s_sink = sink_logits[h];
    const float p_sink = sigmoid_f(s_sink - lse_kv);
    const float m_all = fmaxf(lse_kv, s_sink);
    const float lse_all = m_all + logf(__expf(lse_kv - m_all) + __expf(s_sink - m_all));
    const float w_pre = (lse_pre > -1.0e20f) ? __expf(lse_pre - lse_all) : 0.0f;
    const float w_blk = __expf(lse_blk - lse_all);

    const float gate = q_in_raw[(size_t) s * 8192 + h * 512 + 256 + d];
    const float aov = (w_pre * o_pre + w_blk * o_blk) * sigmoid_f(gate);
    if (ao_heads) ao_heads[((size_t) s * 16 + h) * 256 + d] = aov;
    if (xq) dsp2_quant_block(aov, h * 8 + warp, s, 4096, xq, xd);
    if (d == 0) {
        qsa_stats[s * 32 + h] = p_sink;
        qsa_stats[s * 32 + 16 + h] = tanh_f(0.1f * lse_kv);
    }
}

// ============================================================================
// Stage 2B: CLSM GDN Reader (layers 2, 3, 4)
// ============================================================================

template <bool IS_WY>
__global__ void __launch_bounds__(128) gdn_conv4_prep_kernel(const float* __restrict__ q_draft,
                                                             const float* __restrict__ kv_draft,
                                                             const float* __restrict__ ab_draft,
                                                             const float* __restrict__ q_bnd,
                                                             const float* __restrict__ kv_bnd,
                                                             const uint8_t* __restrict__ bnd_valid,
                                                             const float* __restrict__ conv_w,
                                                             const float* __restrict__ dt_bias,
                                                             const float* __restrict__ a_log,
                                                             float* __restrict__ q_hv_out,
                                                             float* __restrict__ k_hv_out,
                                                             float* __restrict__ v_hv_out,
                                                             float* __restrict__ g_out,
                                                             float* __restrict__ beta_out) { STRATA_KACQ();
    const int hv = blockIdx.x;   // 0..31 (HF head order!)
    const int hk = hv >> 1;      // 0..15 (rep = 2)
    const int d = threadIdx.x;   // 0..127
    const int warp = d >> 5, lane = d & 31;
    __shared__ float red[4];

    const bool bv0 = bnd_valid[0] != 0;
    const bool bv1 = bnd_valid[1] != 0;
    const bool bv2 = bnd_valid[2] != 0;

    const int q_col = hk * 128 + d;
    const float cw_q0 = conv_w[q_col * 4 + 0];
    const float cw_q1 = conv_w[q_col * 4 + 1];
    const float cw_q2 = conv_w[q_col * 4 + 2];
    const float cw_q3 = conv_w[q_col * 4 + 3];

    float qm3 = bv0 ? q_bnd[0 * 2048 + q_col] : 0.0f;
    float qm2 = bv1 ? q_bnd[1 * 2048 + q_col] : 0.0f;
    float qm1 = bv2 ? q_bnd[2 * 2048 + q_col] : 0.0f;

    float cw_k0 = 0, cw_k1 = 0, cw_k2 = 0, cw_k3 = 0;
    float cw_v0 = 0, cw_v1 = 0, cw_v2 = 0, cw_v3 = 0;
    float km3 = 0, km2 = 0, km1 = 0, vm3 = 0, vm2 = 0, vm1 = 0;
    float exp_a = 0, dtb = 0;
    const int k_col_c = 2048 + hk * 128 + d;
    const int v_col_c = 4096 + hv * 128 + d;
    if constexpr (IS_WY) {
        cw_k0 = conv_w[k_col_c * 4 + 0]; cw_k1 = conv_w[k_col_c * 4 + 1];
        cw_k2 = conv_w[k_col_c * 4 + 2]; cw_k3 = conv_w[k_col_c * 4 + 3];
        cw_v0 = conv_w[v_col_c * 4 + 0]; cw_v1 = conv_w[v_col_c * 4 + 1];
        cw_v2 = conv_w[v_col_c * 4 + 2]; cw_v3 = conv_w[v_col_c * 4 + 3];
        const int k_col_kv = hk * 128 + d;
        const int v_col_kv = 2048 + hv * 128 + d;
        km3 = bv0 ? kv_bnd[0 * 6144 + k_col_kv] : 0.0f;
        km2 = bv1 ? kv_bnd[1 * 6144 + k_col_kv] : 0.0f;
        km1 = bv2 ? kv_bnd[2 * 6144 + k_col_kv] : 0.0f;
        vm3 = bv0 ? kv_bnd[0 * 6144 + v_col_kv] : 0.0f;
        vm2 = bv1 ? kv_bnd[1 * 6144 + v_col_kv] : 0.0f;
        vm1 = bv2 ? kv_bnd[2 * 6144 + v_col_kv] : 0.0f;
        exp_a = expf(a_log[hv]);
        dtb = dt_bias[hv];
    }

    for (int s = 0; s < 7; ++s) {
        const float q_cur = q_draft[s * 2048 + q_col];
        const float qc = cw_q3 * q_cur + cw_q2 * qm1 + cw_q1 * qm2 + cw_q0 * qm3;
        const float qs = silu_f(qc);
        float ss = warp_sum(qs * qs);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        const float q_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1.0e-6f);
        q_hv_out[(hv * 7 + s) * 128 + d] = qs * q_inv;
        qm3 = qm2; qm2 = qm1; qm1 = q_cur;
        __syncthreads();

        if constexpr (IS_WY) {
            const float k_cur = kv_draft[s * 6144 + hk * 128 + d];
            const float v_cur = kv_draft[s * 6144 + 2048 + hv * 128 + d];
            const float kc = cw_k3 * k_cur + cw_k2 * km1 + cw_k1 * km2 + cw_k0 * km3;
            const float ks = silu_f(kc);
            float kss = warp_sum(ks * ks);
            if (lane == 0) red[warp] = kss;
            __syncthreads();
            const float k_inv = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1.0e-6f);
            const float vc = cw_v3 * v_cur + cw_v2 * vm1 + cw_v1 * vm2 + cw_v0 * vm3;
            const float vs = silu_f(vc);
            const int dst = (hv * 7 + s) * 128 + d;
            k_hv_out[dst] = ks * k_inv;
            v_hv_out[dst] = vs;
            km3 = km2; km2 = km1; km1 = k_cur;
            vm3 = vm2; vm2 = vm1; vm1 = v_cur;
            __syncthreads();

            if (d == 0) {
                const float a_val = ab_draft[s * 64 + hv];
                const float b_val = ab_draft[s * 64 + 32 + hv];
                const float x_sp = a_val + dtb;
                const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
                g_out[hv * 7 + s] = -exp_a * sp;
                beta_out[hv * 7 + s] = sigmoid_f(b_val);
            }
        }
    }
}

template <bool IS_WY>
__global__ void __launch_bounds__(128) gdn_state_wy7_gated_norm_kernel(const float* __restrict__ q_hv,
                                                                       const float* __restrict__ k_hv,
                                                                       const float* __restrict__ v_hv,
                                                                       const float* __restrict__ g_in,
                                                                       const float* __restrict__ beta_in,
                                                                       const float* __restrict__ z_in,
                                                                       const float* __restrict__ ssm_state_strata,
                                                                       const int32_t* __restrict__ valid_prev,
                                                                       const float* __restrict__ norm_w,
                                                                       float* __restrict__ o_out,
                                                                       float eps,
                                                                       int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int hv = blockIdx.x;        // 0..31 (HF head order)
    const int hv_gguf = (hv & 1) * 16 + (hv >> 1);  // Strata GGUF head order!
    const int v = threadIdx.x;        // 0..127 (V dimension — contiguous in Strata gdn_state!)
    const int warp = v >> 5, lane = v & 31;
    constexpr float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    __shared__ float qs_s[7][128];
    __shared__ float ks_s[7][128];
    __shared__ float red[4];
    __shared__ float kkT[7][7];
    __shared__ float qkT[7][7];
    __shared__ float L_s[7][7];
    __shared__ float L2_s[7][7];
    __shared__ float L4_s[7][7];
    __shared__ float T1_s[7][7];
    __shared__ float inv_ut[7][7];
    __shared__ float qk_mat[7][7];
    __shared__ float cg_s[7];
    __shared__ float exp_cg[7];
    __shared__ float bt_s[7];

    for (int s = 0; s < 7; ++s) {
        qs_s[s][v] = q_hv[(hv * 7 + s) * 128 + v];
        if constexpr (IS_WY) ks_s[s][v] = k_hv[(hv * 7 + s) * 128 + v];
    }
    __syncthreads();

    float r_q[7] = {0, 0, 0, 0, 0, 0, 0};
    float r_k[7] = {0, 0, 0, 0, 0, 0, 0};
    if (*valid_prev != 0 && ssm_state_strata != nullptr) {
        // Single coalesced read pass over S[K=128, HV_gguf=32, V=128]
        const float* s_col = ssm_state_strata + (size_t) hv_gguf * 128 + v;
        for (int k = 0; k < 128; ++k) {
            const float skv = s_col[(size_t) k * (32 * 128)];
#pragma unroll
            for (int s = 0; s < 7; ++s) r_q[s] = fmaf(qs_s[s][k], skv, r_q[s]);
            if constexpr (IS_WY) {
#pragma unroll
                for (int s = 0; s < 7; ++s) r_k[s] = fmaf(ks_s[s][k], skv, r_k[s]);
            }
        }
    }

    float o_val[7];
    if constexpr (!IS_WY) {
#pragma unroll
        for (int s = 0; s < 7; ++s) o_val[s] = r_q[s] * scale;
    } else {
        // 49-thread parallel 7x7 kkT, qkT, and nilpotent WY inverse (I + L)^-1
        if (v == 0) {
            float csum = 0.0f;
            for (int s = 0; s < 7; ++s) {
                csum += g_in[hv * 7 + s];
                cg_s[s] = csum;
                exp_cg[s] = expf(csum);
                bt_s[s] = beta_in[hv * 7 + s];
            }
        }
        if (v < 49) {
            const int i = v / 7, j = v % 7;
            float dk = 0.0f, dq = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float kj = ks_s[j][d];
                dk = fmaf(ks_s[i][d], kj, dk);
                dq = fmaf(qs_s[i][d], kj, dq);
            }
            kkT[i][j] = dk;
            qkT[i][j] = dq * scale;
        }
        __syncthreads();
        if (v < 49) {
            const int i = v / 7, j = v % 7;
            const float pd = (i > j) ? expf(cg_s[i] - cg_s[j]) : 0.0f;
            L_s[i][j] = (i > j) ? (kkT[i][j] * bt_s[i] * pd) : 0.0f;
            qk_mat[i][j] = qkT[i][j] * (pd + ((i == j) ? 1.0f : 0.0f));
        }
        __syncthreads();
        if (v < 49) {
            const int i = v / 7, j = v % 7;
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < 7; ++k) a = fmaf(L_s[i][k], L_s[k][j], a);
            L2_s[i][j] = a;
        }
        __syncthreads();
        if (v < 49) {
            const int i = v / 7, j = v % 7;
            float a4 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                a4 = fmaf(L2_s[i][k], L2_s[k][j], a4);
                const float emL = ((i == k) ? 1.0f : 0.0f) - L_s[i][k];
                const float epL2 = ((k == j) ? 1.0f : 0.0f) + L2_s[k][j];
                t1 = fmaf(emL, epL2, t1);
            }
            L4_s[i][j] = a4;
            T1_s[i][j] = t1;
        }
        __syncthreads();
        if (v < 49) {
            const int i = v / 7, j = v % 7;
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                const float epL4 = ((k == j) ? 1.0f : 0.0f) + L4_s[k][j];
                a = fmaf(T1_s[i][k], epL4, a);
            }
            inv_ut[i][j] = a;
        }
        __syncthreads();

        float rhs[7], delta[7];
#pragma unroll
        for (int s = 0; s < 7; ++s) {
            const float vs = v_hv[(hv * 7 + s) * 128 + v];
            rhs[s] = (vs - r_k[s] * exp_cg[s]) * bt_s[s];
        }
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            float dlt = 0.0f;
#pragma unroll
            for (int j = 0; j < 7; ++j) dlt = fmaf(inv_ut[i][j], rhs[j], dlt);
            delta[i] = dlt;
        }
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            float intra = 0.0f;
#pragma unroll
            for (int j = 0; j < 7; ++j) intra = fmaf(qk_mat[i][j], delta[j], intra);
            o_val[i] = fmaf(r_q[i] * scale, exp_cg[i], intra);
        }
    }

    const float nw = norm_w[v];
    for (int s = 0; s < 7; ++s) {
        const float os = o_val[s];
        float ss = warp_sum(os * os);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
        const float zs = z_in[(size_t) s * 4096 + hv * 128 + v];
        const float ov = os * inv * nw * sigmoid_f(zs);
        if (o_out) o_out[(size_t) s * 4096 + hv * 128 + v] = ov;
        if (xq) dsp2_quant_block(ov, hv * 4 + warp, s, 4096, xq, xd);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128) clsm_gate_lat_kernel(const float* __restrict__ h_down,
                                                            const float* __restrict__ qsa_stats,
                                                            const float* __restrict__ s_down_w,
                                                            const float* __restrict__ s_down_b,
                                                            float* __restrict__ lat_out) { STRATA_KACQ();
    const int s = blockIdx.x;  // 0..6
    const int r = threadIdx.x; // 0..127
    float acc = h_down[s * 128 + r] + s_down_b[r];
    const float* st = qsa_stats + s * 32;
    const float* sw = s_down_w + r * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) acc = fmaf(st[k], sw[k], acc);
    lat_out[s * 128 + r] = silu_f(acc);
}

__global__ void __launch_bounds__(256) clsm_gate_apply_add_kernel(float* __restrict__ ao,
                                                                  const float* __restrict__ go,
                                                                  const float* __restrict__ dyn,
                                                                  const float* __restrict__ base_scale) { STRATA_KACQ();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 7 * 2048) return;
    const int d = i & 2047;
    const float g = base_scale[d] + 0.5f * tanh_f(dyn[i]);
    ao[i] = fmaf(go[i], g, ao[i]);
}

// ============================================================================
// Stage 2D: QSP-Bridge + Universal GGUF Gather-Dot & Extract
// ============================================================================

__global__ void __launch_bounds__(256) qsp_top2_clusters_kernel(const float* __restrict__ c_logits,
                                                                const int32_t* __restrict__ cluster_token_ids,
                                                                const uint8_t* __restrict__ cluster_is_novel,
                                                                int32_t* __restrict__ dyn_ids,
                                                                uint8_t* __restrict__ dyn_nov) { STRATA_KACQ();
    const int r = blockIdx.x;  // 0..5
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int top2[2];

    const float* lg = c_logits + r * 1024;
    float local_v[4];
    int local_i[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        local_i[k] = tid + k * 256;
        local_v[k] = lg[local_i[k]];
    }
    for (int pick = 0; pick < 2; ++pick) {
        float bv = -1.0e30f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (local_v[k] > bv || (local_v[k] == bv && local_i[k] < bi)) {
                bv = local_v[k]; bi = local_i[k];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = wv[0]; int gi = wi[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
            }
            top2[pick] = gi;
        }
        __syncthreads();
        const int chosen = top2[pick];
#pragma unroll
        for (int k = 0; k < 4; ++k) if (local_i[k] == chosen) local_v[k] = -1.0e30f;
    }
    const int c0 = top2[0], c1 = top2[1];
    dyn_ids[r * 512 + tid]       = cluster_token_ids[c0 * 256 + tid];
    dyn_ids[r * 512 + 256 + tid] = cluster_token_ids[c1 * 256 + tid];
    dyn_nov[r * 512 + tid]       = cluster_is_novel[c0 * 256 + tid];
    dyn_nov[r * 512 + 256 + tid] = cluster_is_novel[c1 * 256 + tid];
}

// Fast Q8_1 x dp4a gather-dot kernel for quantized heads (Q6_K=14, Q5_K=13, Q4_K=12, Q8_0=8), H=2048.
// Quantizes x (+ x2) to Q8_1 in LDS (2.3 KB vs 8 KB FP32) once per block, matching native_mmvq arithmetic.
template <int HEAD_TYPE>
__global__ void __launch_bounds__(256) head_gather_dot_q81_kernel(const uint8_t* __restrict__ head_w,
                                                                  size_t row_bytes, const float* __restrict__ x,
                                                                  const float* __restrict__ x2_opt,
                                                                  const int32_t* __restrict__ ids,
                                                                  const uint8_t* __restrict__ mask_opt,
                                                                  float neg_fill, float* __restrict__ out_scores,
                                                                  int K, int V, int H,
                                                            const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = blockIdx.x * 8 + warp;

    __shared__ half2 x_ds[64];
    __shared__ int32_t x_qs[64][8];
    const float* xr = x + (size_t) row * H;
    const float* x2r = x2_opt ? (x2_opt + (size_t) row * H) : nullptr;
    const int nb = H >> 5;  // 64 for H=2048
    for (int b = warp; b < nb; b += 8) {
        const float v = xr[b * 32 + lane] + (x2r ? x2r[b * 32 + lane] : 0.0f);
        const float amax = warp_max(fabsf(v));
        const float sum = warp_sum(v);
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        reinterpret_cast<int8_t*>(x_qs[b])[lane] = (int8_t) q;
        if (lane == 0) x_ds[b] = __floats2half2_rn(d, sum);
    }
    __syncthreads();
    if (k >= K) return;

    if (mask_opt != nullptr && mask_opt[(size_t) row * K + k] == 0) {
        if (lane == 0) out_scores[(size_t) row * K + k] = neg_fill;
        return;
    }
    int tid_tok = ids[(size_t) row * K + k];
    if (tid_tok < 0) tid_tok = 0;
    if (tid_tok >= V) tid_tok = V - 1;
    const uint8_t* wrow = head_w + (size_t) tid_tok * row_bytes;
    float acc = 0.0f;
    const int nsb = H >> 8;  // 8 for H=2048

    if constexpr (HEAD_TYPE == 14) {  // Q6_K (exact rdna_q6k_kernel math!)
        const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
        const int ql_off = n * 64 + (qd & 1) * 32 + l;
        const int qh_off = 128 + n * 32 + l;
        const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
        const int xb = n * 4 + qd, xi = l >> 2;
        const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
#pragma unroll 2
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = wrow + (size_t) sb * 210;
            const uint32_t l0 = ld32u_d(b + ql_off), l1 = ld32u_d(b + ql_off + 4);
            const uint32_t h0 = ld32u_d(b + qh_off), h1 = ld32u_d(b + qh_off + 4);
            const int sc = (int) (int8_t) b[sc_off];
            const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
            const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
            const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
            const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int bi = sb * 8 + xb;
            const int* q = x_qs[bi] + xi;
            int s = STRATA_DP4A(w0, q[0], 0);
            s = STRATA_DP4A(w1, q[1], s);
            acc = fmaf(d * (float) sc * __low2float(x_ds[bi]), (float) s, acc);
        }
    } else if constexpr (HEAD_TYPE == 13 || HEAD_TYPE == 12) {  // Q5_K / Q4_K (exact rdna_kq_kernel math!)
        constexpr int BB = (HEAD_TYPE == 13) ? 176 : 144;
        const int j = lane >> 2, l0 = (lane & 3) * 8;
        const int qo = (HEAD_TYPE == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
#pragma unroll 2
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = wrow + (size_t) sb * BB;
            uint32_t v0 = (ld32u_d(b + qo) >> ns) & 0x0f0f0f0fu;
            uint32_t v1 = (ld32u_d(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (HEAD_TYPE == 13) {
                v0 |= ((ld32u_d(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u_d(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            const uint32_t s0 = ld32u_d(b + 4), s1 = ld32u_d(b + 8), s2 = ld32u_d(b + 12);
            auto sb8 = [&](int idx) -> int {
                const uint32_t sw = idx < 4 ? s0 : (idx < 8 ? s1 : s2);
                return (int) ((sw >> (8 * (idx & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            const int bi = sb * 8 + j;
            const int* q = x_qs[bi] + (l0 >> 2);
            int s = STRATA_DP4A((int) v0, q[0], 0);
            s = STRATA_DP4A((int) v1, q[1], s);
            acc = fmaf(__low2float(x_ds[bi]) * (dm.x * (float) sc), (float) s, acc);
            if ((lane & 3) == 0) acc = fmaf(-(dm.y * (float) m), __high2float(x_ds[bi]), acc);
        }
    } else if constexpr (HEAD_TYPE == 8) {  // Q8_0
        const int bi_off = lane >> 3, qi = lane & 7;
#pragma unroll 4
        for (int b0 = 0; b0 < nb; b0 += 4) {
            const int bi = b0 + bi_off;
            const uint8_t* blk = wrow + (size_t) bi * 34;
            const float dw = __half2float(*reinterpret_cast<const __half*>(blk));
            const int w4 = (int) ld32u_d(blk + 2 + qi * 4);
            const int s = STRATA_DP4A(w4, x_qs[bi][qi], 0);
            acc = fmaf(dw * __low2float(x_ds[bi]), (float) s, acc);
        }
    }
    const float dot = warp_sum(acc);
    if (lane == 0) out_scores[(size_t) row * K + k] = dot;
}

__global__ void __launch_bounds__(256) head_gather_dot_kernel(int head_type, const uint8_t* __restrict__ head_w,
                                                              size_t row_bytes, const float* __restrict__ x,
                                                              const float* __restrict__ x2_opt,
                                                              const int32_t* __restrict__ ids,
                                                              const uint8_t* __restrict__ mask_opt,
                                                              float neg_fill, float* __restrict__ out_scores,
                                                              int K, int V, int H,
                                                            const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = blockIdx.x * 8 + warp;

    // Stage x (+ x2) into shared memory once per block (8 KB for H=2048)
    __shared__ float xs[2048];
    const float* xr = x + (size_t) row * H;
    if (x2_opt != nullptr) {
        const float* x2r = x2_opt + (size_t) row * H;
        for (int i = threadIdx.x; i < H; i += 256) xs[i] = xr[i] + x2r[i];
    } else {
        for (int i = threadIdx.x; i < H; i += 256) xs[i] = xr[i];
    }
    __syncthreads();
    if (k >= K) return;

    if (mask_opt != nullptr && mask_opt[(size_t) row * K + k] == 0) {
        if (lane == 0) out_scores[(size_t) row * K + k] = neg_fill;
        return;
    }
    int tid_tok = ids[(size_t) row * K + k];
    if (tid_tok < 0) tid_tok = 0;
    if (tid_tok >= V) tid_tok = V - 1;
    const uint8_t* wrow = head_w + (size_t) tid_tok * row_bytes;
    const float dot = dot_gguf_row_warp(head_type, wrow, xs, H, lane);
    if (lane == 0) out_scores[(size_t) row * K + k] = dot;
}

__global__ void __launch_bounds__(256) cand_argmax_kernel(const float* __restrict__ scores,
                                                          const int32_t* __restrict__ ids, int K,
                                                          int32_t* __restrict__ cur_tok_out,
                                                          int32_t* __restrict__ out_slot,
                                                          float* __restrict__ out_prob,
                                                          int32_t* __restrict__ exit_meta,
                                                          int32_t* __restrict__ exit_nvalid, int step) { STRATA_KACQ();
    // exit_meta (optional): [3] = early-exit threshold (float bits, <= 0 off), [4] = stop flag, [5] = running chain (float bits)
    if (exit_meta != nullptr && exit_meta[4] != 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ float gmax;
    float bv = -1.0e30f;
    int bi = 0x7fffffff;
    for (int i = tid; i < K; i += 256) {
        const float v = scores[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = wv[0]; int gi = wi[0];
        for (int w = 1; w < 8; ++w) {
            if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
        }
        const int32_t tok = (gi >= 0 && gi < K) ? ids[gi] : 0;
        if (cur_tok_out) *cur_tok_out = tok;
        if (out_slot) *out_slot = tok;
        gmax = gv;
    }
    if (out_prob == nullptr) return;
    // Draft confidence: softmax probability of the argmax over the K tail-rescored candidates
    // (p = 1 / sum_i exp(s_i - max)), the same estimator DFlash2's selector reports.
    __syncthreads();
    const float mx = gmax;
    float acc = 0.0f;
    for (int i = tid; i < K; i += 256) acc += __expf(scores[i] - mx);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __syncthreads();
    if (lane == 0) wv[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum += wv[w];
        const float pr = sum > 0.0f ? 1.0f / sum : 0.0f;
        *out_prob = pr;
        if (exit_meta != nullptr) {
            const float thr = __int_as_float(exit_meta[3]);
            if (thr > 0.0f) {
                const float chain = __int_as_float(exit_meta[5]) * pr;
                exit_meta[5] = __float_as_int(chain);
                if (chain < thr) {   // the host's window ends at this draft: the later Tail steps are skipped
                    exit_meta[4] = 1;
                    if (exit_nvalid != nullptr) *exit_nvalid = step + 1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) gguf_gather_row_kernel(int ty, const uint8_t* __restrict__ table,
                                                              size_t row_bytes, const int32_t* __restrict__ tok_ptr,
                                                              int V, int H, float* __restrict__ out) { STRATA_KACQ();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tok = *tok_ptr;
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;
    const uint8_t* row = table + (size_t) tok * row_bytes;
    const int n_sb = H / 256;
    for (int sb = warp; sb < n_sb; sb += 8) {
        dq_superblock_warp(ty, row, sb, out + sb * 256, lane);
    }
}

__global__ void __launch_bounds__(256) gguf_extract_q8_0_kernel(int ty, const uint8_t* __restrict__ table,
                                                                size_t row_bytes, const int32_t* __restrict__ ids,
                                                                int n_rows, int V, int H, uint8_t* __restrict__ out_q8) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tok = ids[r];
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;
    const uint8_t* src = table + (size_t) tok * row_bytes;
    __shared__ float buf[2048];
    const int n_sb = H / 256;
    for (int sb = warp; sb < n_sb; sb += 8) {
        dq_superblock_warp(ty, src, sb, buf + sb * 256, lane);
    }
    __syncthreads();
    const int nb = H / 32;
    uint8_t* dst_row = out_q8 + (size_t) r * nb * 34;
    for (int b = warp; b < nb; b += 8) {
        const float v = buf[b * 32 + lane];
        float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        uint8_t* dst = dst_row + (size_t) b * 34;
        if (lane == 0) {
            const uint16_t dh = __half_as_ushort(__float2half(d));
            dst[0] = (uint8_t) (dh & 0xFFu);
            dst[1] = (uint8_t) (dh >> 8);
        }
        dst[2 + lane] = (uint8_t) (int8_t) q;
    }
}

__global__ void __launch_bounds__(256) gguf_extract_bf16_kernel(int ty, const uint8_t* __restrict__ table,
                                                                size_t row_bytes, const int32_t* __restrict__ ids,
                                                                int n_rows, int V, int H, uint16_t* __restrict__ out_bf16) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tok = ids[r];
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;
    const uint8_t* src = table + (size_t) tok * row_bytes;
    __shared__ float buf[2048];
    const int n_sb = H / 256;
    for (int sb = warp; sb < n_sb; sb += 8) {
        dq_superblock_warp(ty, src, sb, buf + sb * 256, lane);
    }
    __syncthreads();
    uint16_t* dst = out_bf16 + (size_t) r * H;
    for (int i = threadIdx.x; i < H; i += 256) dst[i] = f32_to_bf16(buf[i]);
}

__global__ void __launch_bounds__(1024) qsp_softmax_kernel(const float* __restrict__ l_core,
                                                           const float* __restrict__ l_dyn, float beta,
                                                           float* __restrict__ p_core,
                                                           float* __restrict__ p_dyn) { STRATA_KACQ();
    const int r = blockIdx.x;  // 0..5
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[32];
    const float* lc = l_core + (size_t) r * 8192;
    const float* ld = l_dyn + (size_t) r * 512;
    float* pc = p_core + (size_t) r * 8192;
    float* pd = p_dyn + (size_t) r * 512;

    float cv[8];
    float m = -1.0e30f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        cv[j] = lc[tid + j * 1024] * beta;
        m = fmaxf(m, cv[j]);
    }
    float dv = -1.0e30f;
    if (tid < 512) {
        dv = ld[tid] * beta;
        m = fmaxf(m, dv);
    }
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    float gmax = red[0];
#pragma unroll
    for (int w = 1; w < 32; ++w) gmax = fmaxf(gmax, red[w]);

    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        cv[j] = __expf(cv[j] - gmax);
        lsum += cv[j];
    }
    if (tid < 512) {
        dv = __expf(dv - gmax);
        lsum += dv;
    }
    lsum = warp_sum(lsum);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    float gsum = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) gsum += red[w];
    const float inv_l = 1.0f / fmaxf(gsum, 1.0e-30f);

#pragma unroll
    for (int j = 0; j < 8; ++j) pc[tid + j * 1024] = cv[j] * inv_l;
    if (tid < 512) pd[tid] = dv * inv_l;
}

// 16-block zero-atomic ballot union compaction (threshold `thr` configurable via STRATA_DSP2_QSP_THR).
// Each block ks in 0..15 scans k in [ks*512 .. ks*512+511], writes its active union indices into
// act_idx[ks*512 ..] and its count into act_idx[8192 + ks].
__global__ void __launch_bounds__(256) qsp_compact_core_16_kernel(const float* __restrict__ p_core,
                                                                  int32_t* __restrict__ act_idx,
                                                                  float thr) { STRATA_KACQ();
    const int ks = blockIdx.x;  // 0..15
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ int wcnt[8];
    __shared__ int woff[8];
    const int k0 = ks * 512 + warp * 64 + lane;
    const int k1 = k0 + 32;
    auto is_act = [&](int k) {
        const float p0 = p_core[0 * 8192 + k], p1 = p_core[1 * 8192 + k];
        const float p2 = p_core[2 * 8192 + k], p3 = p_core[3 * 8192 + k];
        const float p4 = p_core[4 * 8192 + k], p5 = p_core[5 * 8192 + k];
        return fmaxf(fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)), fmaxf(p4, p5)) > thr;
    };
    const bool a0 = is_act(k0), a1 = is_act(k1);
    const unsigned long long m0 = __ballot_sync(0xffffffffu, a0);
    const unsigned long long m1 = __ballot_sync(0xffffffffu, a1);
    const int c0 = __popcll(m0), c1 = __popcll(m1);
    if (lane == 0) wcnt[warp] = c0 + c1;
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int w = 0; w < 8; ++w) { woff[w] = s; s += wcnt[w]; }
        act_idx[8192 + ks] = s;
    }
    __syncthreads();
    const unsigned long long lane_mask = (1ULL << lane) - 1ULL;
    const int wb = woff[warp];
    int32_t* dst = act_idx + ks * 512;
    if (a0) dst[wb + __popcll(m0 & lane_mask)] = k0;
    if (a1) dst[wb + c0 + __popcll(m1 & lane_mask)] = k1;
}

// Deterministic zero-atomic QSP core embedding GEMM: 64 blocks (32 dims = 64B L2-line each) x 256 threads
// (32 sub-warps of 8 lanes, each reading 4 BF16 via uint2 -> 64B coalesced load shared across all 6 rows).
// Eliminates cross-run floating-point nondeterminism from atomicAdd and skips zeroing e_pred.
__global__ void __launch_bounds__(256) qsp_core_emb_det_kernel(const int32_t* __restrict__ act_idx,
                                                               const float* __restrict__ p_core,
                                                               const uint16_t* __restrict__ emb_core_bf16,
                                                               float* __restrict__ e_pred) { STRATA_KACQ();
    const int d_blk = blockIdx.x;  // 0..63 (32 dims each)
    const int tid = threadIdx.x;
    const int sw = tid >> 3;       // 0..31 sub-warp
    const int sl = tid & 7;        // 0..7 lane within sub-warp
    const int d0 = d_blk * 32;
    const int d4 = d0 + sl * 4;

    __shared__ int off[17];
    if (tid == 0) {
        int s = 0;
        off[0] = 0;
        for (int ks = 0; ks < 16; ++ks) {
            s += act_idx[8192 + ks];
            off[ks + 1] = s;
        }
    }
    __syncthreads();
    const int M_tot = off[16];
    if (M_tot == 0) {
        if (tid < 32) {
#pragma unroll
            for (int r = 0; r < 6; ++r) e_pred[(size_t) r * 2048 + d0 + tid] = 0.0f;
        }
        return;
    }

    float acc[6][4];
#pragma unroll
    for (int r = 0; r < 6; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;

    int ks = 0;
    for (int m = sw; m < M_tot; m += 32) {
        while (m >= off[ks + 1]) ++ks;
        const int k = act_idx[ks * 512 + (m - off[ks])];
        const uint2 ev = *reinterpret_cast<const uint2*>(emb_core_bf16 + (size_t) k * 2048 + d4);
        const float e0 = bf16_to_f32((uint16_t) (ev.x & 0xFFFFu));
        const float e1 = bf16_to_f32((uint16_t) (ev.x >> 16));
        const float e2 = bf16_to_f32((uint16_t) (ev.y & 0xFFFFu));
        const float e3 = bf16_to_f32((uint16_t) (ev.y >> 16));
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            const float pr = p_core[(size_t) r * 8192 + k];
            acc[r][0] = fmaf(pr, e0, acc[r][0]);
            acc[r][1] = fmaf(pr, e1, acc[r][1]);
            acc[r][2] = fmaf(pr, e2, acc[r][2]);
            acc[r][3] = fmaf(pr, e3, acc[r][3]);
        }
    }

    // Deterministic reduction across 32 sub-warps per dim (padded to 33 to avoid LDS bank conflicts)
    __shared__ float smem[32][33];
    const int d_red = tid >> 3;   // 0..31 dim
    const int g_red = tid & 7;    // 0..7 group of 4 sub-warps
    for (int r = 0; r < 6; ++r) {
        smem[sw][sl * 4 + 0] = acc[r][0];
        smem[sw][sl * 4 + 1] = acc[r][1];
        smem[sw][sl * 4 + 2] = acc[r][2];
        smem[sw][sl * 4 + 3] = acc[r][3];
        __syncthreads();
        float v = smem[g_red * 4 + 0][d_red] + smem[g_red * 4 + 1][d_red]
                + smem[g_red * 4 + 2][d_red] + smem[g_red * 4 + 3][d_red];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (g_red == 0) e_pred[(size_t) r * 2048 + d0 + d_red] = v;
        __syncthreads();
    }
}

// Block-parallel, register-direct superblock accumulator: grid dim3(8, 6) = 48 blocks x 8 warps = 384 concurrent warps!
// Zero atomics, zero inner-loop barriers, zero inner-loop LDS traffic!
__global__ void __launch_bounds__(256) qsp_dyn_emb_acc_kernel(int emb_type, const uint8_t* __restrict__ emb_table,
                                                              size_t emb_rb, const float* __restrict__ p_dyn,
                                                              const int32_t* __restrict__ dyn_ids,
                                                              float* __restrict__ e_pred, int V, int H, float thr) { STRATA_KACQ();
    const int sb = blockIdx.x;  // 0..7 (superblock of 256 dims)
    const int r = blockIdx.y;   // 0..5
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* pd = p_dyn + (size_t) r * 512;
    const int32_t* ids = dyn_ids + (size_t) r * 512;

    __shared__ int32_t act_tok[512];
    __shared__ float act_p[512];
    __shared__ int wcnt[8];
    __shared__ int woff[8];

    const int k0 = warp * 64 + lane;
    const int k1 = k0 + 32;
    const float p0 = pd[k0], p1 = pd[k1];
    const bool a0 = (p0 > thr), a1 = (p1 > thr);
    const unsigned long long m0 = __ballot_sync(0xffffffffu, a0);
    const unsigned long long m1 = __ballot_sync(0xffffffffu, a1);
    const int c0 = __popcll(m0), c1 = __popcll(m1);
    if (lane == 0) wcnt[warp] = c0 + c1;
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int w = 0; w < 8; ++w) { woff[w] = s; s += wcnt[w]; }
        wcnt[0] = s;
    }
    __syncthreads();
    const int n_act = wcnt[0];
    if (n_act == 0) return;

    const unsigned long long lane_mask = (1ULL << lane) - 1ULL;
    const int wb = woff[warp];
    if (a0) {
        const int pos = wb + __popcll(m0 & lane_mask);
        act_tok[pos] = ids[k0];
        act_p[pos] = p0;
    }
    if (a1) {
        const int pos = wb + c0 + __popcll(m1 & lane_mask);
        act_tok[pos] = ids[k1];
        act_p[pos] = p1;
    }
    __syncthreads();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = warp; i < n_act; i += 8) {
        int tok = act_tok[i];
        if (tok < 0) tok = 0;
        if (tok >= V) tok = V - 1;
        const uint8_t* erow = emb_table + (size_t) tok * emb_rb;
        dq_superblock_acc_warp(emb_type, erow, sb, act_p[i], acc, lane);
    }

    __shared__ float smem[8][256];
    dq_superblock_store_acc_warp(emb_type, acc, smem[warp], lane);
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += smem[w][tid];
    e_pred[(size_t) r * H + sb * 256 + tid] += sum;
}

__global__ void qsp_assemble_e7_kernel(const float* __restrict__ raw_e_a, const float* __restrict__ e_pred,
                                       float* __restrict__ e_in_7) { STRATA_KACQ();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 7 * 2048) return;
    e_in_7[i] = (i < 2048) ? raw_e_a[i] : e_pred[i - 2048];
}

// Parallelized across (head=0..7, slot=0..6) = 56 independent blocks, with fused Q8 quantization of u_mod & steer_in!
__global__ void __launch_bounds__(64) qsp_spine7_kernel(const float* __restrict__ hn_shared,
                                                        const float* __restrict__ ctx_raw,
                                                        const float* __restrict__ en_shared,
                                                        const float* __restrict__ e_lat,
                                                        float* __restrict__ u_spine,
                                                        const float* __restrict__ gate_bias,
                                                        const float* __restrict__ rec_bias,
                                                        float* __restrict__ u_mod,
                                                        float* __restrict__ steer_in,
                                                        int has_uprev,
                                                        int8_t* __restrict__ xq_u,  float* __restrict__ xd_u,
                                                        int8_t* __restrict__ xq_st, float* __restrict__ xd_st) { STRATA_KACQ();
    const int hh = blockIdx.x;        // 0..7
    const int i  = blockIdx.y;        // 0..6 (independent slots!)
    const int lid = threadIdx.x;      // 0..63
    const int sd = hh * 64 + lid;     // 0..511
    const int sub_w = lid >> 5;       // 0 or 1
    __shared__ float h_red[2];

    const float gb = gate_bias[sd];
    const float rg = has_uprev ? sigmoid_f(rec_bias[sd]) : 0.0f;
    const float slope = -0.25f * powf(2.0f, (float) hh / 7.0f);

    const float qi  = hn_shared[i * 1024 + sd];
    const float gqi = hn_shared[i * 1024 + 512 + sd];
    const float cxi = ctx_raw[i * 512 + sd];

    float m_val = -1.0e30f, l_sum = 0.0f, agg_v = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float kj = en_shared[j * 2048 + sd];
        const float vj = en_shared[j * 2048 + 512 + sd];
        float p = warp_sum(qi * kj);
        if ((lid & 31) == 0) h_red[sub_w] = p;
        __syncthreads();
        const float sc = (h_red[0] + h_red[1]) * 0.125f + slope * (float) (i - j);
        const float m_new = fmaxf(m_val, sc);
        const float a0 = __expf(m_val - m_new);
        const float pj = __expf(sc - m_new);
        agg_v = fmaf(pj, vj, agg_v * a0);
        l_sum = l_sum * a0 + pj;
        m_val = m_new;
        __syncthreads();
    }
    agg_v /= l_sum;
    const float adj_i = en_shared[i * 2048 + 1024 + sd];
    const float ge_i  = en_shared[i * 2048 + 1536 + sd];
    const float gate = sigmoid_f(gqi + ge_i + gb);
    const float msg = gate * (agg_v + adj_i);
    const float u_i = has_uprev ? fmaf(rg, u_spine[i * 512 + sd], msg) : msg;
    const float um_v = u_i * (1.0f + tanh_f(cxi));
    const float el_v = e_lat[i * 512 + sd];
    u_spine[i * 512 + sd] = u_i;
    if (u_mod) u_mod[i * 512 + sd] = um_v;
    if (steer_in) {
        steer_in[i * 1024 + sd] = el_v;
        steer_in[i * 1024 + 512 + sd] = u_i;
    }
    if (xq_u) dsp2_quant_block(um_v, hh * 2 + sub_w, i, 512, xq_u, xd_u);
    if (xq_st) {
        dsp2_quant_block(el_v, hh * 2 + sub_w, i, 1024, xq_st, xd_st);
        dsp2_quant_block(u_i, 16 + hh * 2 + sub_w, i, 1024, xq_st, xd_st);
    }
}

__global__ void __launch_bounds__(256) qsp_rms_writeback_kernel(const float* __restrict__ h_in,
                                                                const float* __restrict__ wproj,
                                                                const float* __restrict__ ctx_next,
                                                                const float* __restrict__ ctx_next_gate,
                                                                const int32_t* __restrict__ valid_prev,
                                                                const float* __restrict__ next_in_ln,
                                                                float write_scale, float eps,
                                                                float* __restrict__ h_out,
                                                                float* __restrict__ hn_out,
                                                                int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int b = blockIdx.x;  // 0..6
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    __shared__ float red[8];
    const float* hr = h_in + b * D;
    const float* wr = wproj + b * D;
    const bool vp = (*valid_prev != 0);

    float h0[8];
    float ss0 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = (warp + j * 8) * 32 + lane;
        const float v = hr[d];
        h0[j] = v;
        ss0 = fmaf(v, v, ss0);
    }
    ss0 = warp_sum(ss0);
    if (lane == 0) red[warp] = ss0;
    __syncthreads();
    float tot0 = 0.0f;
    for (int w = 0; w < 8; ++w) tot0 += red[w];
    const float rms_w = sqrtf(fmaxf(tot0 / (float) D, 1.0e-30f)) * write_scale;

    float h1[8];
    float ss1 = 0.0f;
    float* ho = h_out + b * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = (warp + j * 8) * 32 + lane;
        float hv = fmaf(rms_w, wr[d], h0[j]);
        if (vp && ctx_next != nullptr) hv = fmaf(ctx_next[d], ctx_next_gate[d], hv);
        ho[d] = hv;
        h1[j] = hv;
        ss1 = fmaf(hv, hv, ss1);
    }
    ss1 = warp_sum(ss1);
    if (lane == 0) red[warp] = ss1;
    __syncthreads();
    float tot1 = 0.0f;
    for (int w = 0; w < 8; ++w) tot1 += red[w];
    const float inv = rsqrtf(tot1 / (float) D + eps);
    float* hno = hn_out + b * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int d = blk * 32 + lane;
        const float hnv = h1[j] * inv * next_in_ln[d];
        hno[d] = hnv;
        if (xq) dsp2_quant_block(hnv, blk, b, D, xq, xd);
    }
}

// ============================================================================
// Stage 3: Pass-1 Full-Vocab Top-K (2-Stage Exact Top-K up to 1944)
// ============================================================================

__device__ __forceinline__ bool topk_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <int K_TILE, int PER = 4>
__global__ void __launch_bounds__(256) vocab_topk_s1_kernel(const float* __restrict__ logits, int V,
                                                            int n_tiles, float* __restrict__ s1_v,
                                                            int32_t* __restrict__ s1_i) { STRATA_KACQ();
    const int row = blockIdx.x;
    const int tile = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win_id;

    const float* lg = logits + (size_t) row * V;
    float lv[PER];
    int li[PER];
    // Stride 16-float (64B L2-line coalesced) chunks across tiles so dense hot token ranges
    // (Qwen4 ASCII/code/en/math IDs 0..1023) spread across 64 tiles instead of starving in tile 0.
    const int hw = tid >> 4, sl = tid & 15;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int idx = ((k * 16 + hw) * n_tiles + tile) * 16 + sl;
        li[k] = idx;
        lv[k] = (idx < V) ? lg[idx] : -1.0e30f;
    }

    const size_t obase = ((size_t) row * n_tiles + tile) * K_TILE;
    for (int t = 0; t < K_TILE; ++t) {
        float bv = -1.0e30f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            if (topk_better(lv[k], li[k], bv, bi)) { bv = lv[k]; bi = li[k]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = wv[0]; int gi = wi[0];
            for (int w = 1; w < 8; ++w) {
                if (topk_better(wv[w], wi[w], gv, gi)) { gv = wv[w]; gi = wi[w]; }
            }
            s1_v[obase + t] = gv;
            s1_i[obase + t] = (gv > -0.5e30f) ? gi : 0;
            win_id = gi;
        }
        __syncthreads();
        const int chosen = win_id;
#pragma unroll
        for (int k = 0; k < PER; ++k) if (li[k] == chosen) lv[k] = -1.0e30f;
    }
}

template <int N>
__global__ void __launch_bounds__(256) vocab_topk_s2_bitonic_kernel(const float* __restrict__ s1_v,
                                                                    const int32_t* __restrict__ s1_i,
                                                                    int n_cand_s1, int k_cand,
                                                                    int32_t* __restrict__ out_ids,
                                                                    const int32_t* __restrict__ idmap,
                                                                    const int32_t* __restrict__ extra_ids,
                                                                    const int32_t* __restrict__ n_extra_ptr) { STRATA_KACQ();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[N];
    __shared__ int32_t si[N];

    const float* iv = s1_v + (size_t) row * n_cand_s1;
    const int32_t* ii = s1_i + (size_t) row * n_cand_s1;
    for (int i = tid; i < N; i += 256) {
        if (i < n_cand_s1) { sv[i] = iv[i]; si[i] = ii[i]; }
        else { sv[i] = -1.0e30f; si[i] = 0x7fffffff; }
    }
    __syncthreads();

    // N-element bitonic sort (descending by value, ascending tie-break by id)
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < N / 2; p += 256) {
                const int lo = p & (j - 1);
                const int hi = (p - lo) << 1;
                const int i = hi + lo;
                const int ixj = i | j;
                const bool want_desc = (i & k) == 0;
                const float va = sv[i], vb = sv[ixj];
                const int32_t ia = si[i], ib = si[ixj];
                const bool a_gt_b = topk_better(va, ia, vb, ib);
                if (want_desc ? (!a_gt_b) : a_gt_b) {
                    sv[i] = vb; si[i] = ib;
                    sv[ixj] = va; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    int32_t* dst = out_ids + (size_t) row * k_cand;
    const int n_ex = (extra_ids != nullptr && n_extra_ptr != nullptr) ? *n_extra_ptr : 0;
    const int keep = (n_ex > 0 && n_ex < k_cand) ? (k_cand - n_ex) : k_cand;
    for (int i = tid; i < k_cand; i += 256) {
        dst[i] = (i < keep) ? (idmap != nullptr ? idmap[si[i]] : si[i]) : extra_ids[i - keep];
    }
}

// ============================================================================
// Stage 4: 7-Step Causal Tail Corrector
// ============================================================================

__global__ void __launch_bounds__(256) tail_innov_prep_kernel(const int32_t* __restrict__ cur_tok,
                                                              int emb_type, const uint8_t* __restrict__ emb_w, size_t emb_rb,
                                                              int head_type, const uint8_t* __restrict__ head_w, size_t head_rb,
                                                              const float* __restrict__ eh_s,
                                                              const float* __restrict__ u_s,
                                                              const float* __restrict__ tail_en_w,
                                                              const float* __restrict__ tail_ln_w,
                                                              const float* __restrict__ innov_norm_w,
                                                              const float* __restrict__ spine_norm_w,
                                                              float* __restrict__ cat_6144,
                                                              float* __restrict__ innov_cat_2560,
                                                              int V, float eps,
                                                              int8_t* __restrict__ xq_cat,   float* __restrict__ xd_cat,
                                                              int8_t* __restrict__ xq_innov, float* __restrict__ xd_innov,
    const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048, DS = 512;
    __shared__ float e_buf[D];
    __shared__ float w_buf[D];

    int tok = *cur_tok;
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;
    const uint8_t* erow = emb_w + (size_t) tok * emb_rb;
    const uint8_t* wrow = head_w + (size_t) tok * head_rb;
    for (int sb = warp; sb < 8; sb += 8) {
        dq_superblock_warp(emb_type,  erow, sb, e_buf + sb * 256, lane);
        dq_superblock_warp(head_type, wrow, sb, w_buf + sb * 256, lane);
    }
    __syncthreads();

    float ev[8], wv[8], dfv[8];
    float se = 0.0f, sw = 0.0f, sd = 0.0f, su = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float e = e_buf[i];
        const float w = w_buf[i];
        const float df = e - eh_s[i];
        ev[j] = e; wv[j] = w; dfv[j] = df;
        se = fmaf(e, e, se);
        sw = fmaf(w, w, sw);
        sd = fmaf(df, df, sd);
    }
    float uv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float u = u_s[i];
        uv[j] = u;
        su = fmaf(u, u, su);
    }
    __shared__ float red[4][8];
    {
        float t = warp_sum(se); if (lane == 0) red[0][warp] = t;
        t = warp_sum(sw); if (lane == 0) red[1][warp] = t;
        t = warp_sum(sd); if (lane == 0) red[2][warp] = t;
        t = warp_sum(su); if (lane == 0) red[3][warp] = t;
    }
    __syncthreads();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < 8; ++k) { s0 += red[0][k]; s1 += red[1][k]; s2 += red[2][k]; s3 += red[3][k]; }
    const float inv_e = rsqrtf(s0 / (float) D + eps);
    const float inv_w = rsqrtf(s1 / (float) D + eps);
    const float inv_d = rsqrtf(s2 / (float) D + eps);
    const float inv_u = rsqrtf(s3 / (float) DS + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float en = ev[j] * inv_e * tail_en_w[i];
        const float wn = wv[j] * inv_w * tail_ln_w[i];
        const float dn = dfv[j] * inv_d * innov_norm_w[i];
        if (cat_6144) { cat_6144[D + i] = en; cat_6144[2 * D + i] = wn; }
        if (innov_cat_2560) innov_cat_2560[i] = dn;
        if (xq_cat) {
            dsp2_quant_block(en, 64 + blk, 0, 3 * D, xq_cat, xd_cat);
            dsp2_quant_block(wn, 128 + blk, 0, 3 * D, xq_cat, xd_cat);
        }
        if (xq_innov) dsp2_quant_block(dn, blk, 0, D + DS, xq_innov, xd_innov);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float un = uv[j] * inv_u * spine_norm_w[i];
        if (innov_cat_2560) innov_cat_2560[D + i] = un;
        if (xq_innov) dsp2_quant_block(un, 64 + blk, 0, D + DS, xq_innov, xd_innov);
    }
}

__global__ void __launch_bounds__(256) tail_innov_finish_kernel(const float* __restrict__ hs,
                                                                const float* __restrict__ in_delta,
                                                                const float* __restrict__ tail_hn_w,
                                                                float* __restrict__ h_base_out,
                                                                float* __restrict__ cat_6144, float eps,
                                                                int8_t* __restrict__ xq_cat, float* __restrict__ xd_cat,
    const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    __shared__ float red[8];
    float hbv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float hb = hs[i] + in_delta[i];
        h_base_out[i] = hb;
        hbv[j] = hb;
        ss = fmaf(hb, hb, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float hn = hbv[j] * inv * tail_hn_w[i];
        if (cat_6144) cat_6144[i] = hn;
        if (xq_cat) dsp2_quant_block(hn, blk, 0, 3 * D, xq_cat, xd_cat);
    }
}

__global__ void __launch_bounds__(256) tail_add_rmsnorm_kernel(const float* __restrict__ a,
                                                               const float* __restrict__ b,
                                                               const float* __restrict__ nw,
                                                               float* __restrict__ sum_out,
                                                               float* __restrict__ norm_out, float eps,
                                                               int8_t* __restrict__ xq, float* __restrict__ xd,
    const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    __shared__ float red[8];
    float sv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float s = a[i] + b[i];
        sum_out[i] = s;
        sv[j] = s;
        ss = fmaf(s, s, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float nv = sv[j] * inv * nw[i];
        if (norm_out) norm_out[i] = nv;
        if (xq) dsp2_quant_block(nv, blk, 0, D, xq, xd);
    }
}

__global__ void __launch_bounds__(128) tail_pfx7_attn_kernel(const float* __restrict__ q,
                                                             const float* __restrict__ k,
                                                             const float* __restrict__ v,
                                                             float* __restrict__ k_buf,
                                                             float* __restrict__ v_buf,
                                                             float* __restrict__ ao_out,
                                                             int step_s,
                                                             int8_t* __restrict__ xq, float* __restrict__ xd,
    const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int h = blockIdx.x;    // 0..15
    const int d = threadIdx.x;   // 0..127
    const int warp = d >> 5, lane = d & 31;
    __shared__ float red[4];

    const float qv = q[h * 128 + d];
    const float kv = k[h * 128 + d];
    const float vv = v[h * 128 + d];
    const int base = h * (7 * 128);
    k_buf[base + step_s * 128 + d] = kv;
    v_buf[base + step_s * 128 + d] = vv;

    float aov = vv;
    if (step_s > 0) {
        constexpr float scale = 0.08838834764831845f;
        const float slope = -0.25f * powf(2.0f, (float) h / 15.0f);
        float m_val = -1.0e30f, l_sum = 0.0f, acc = 0.0f;
        for (int j = 0; j <= step_s; ++j) {
            const float kj = k_buf[base + j * 128 + d];
            const float vj = v_buf[base + j * 128 + d];
            float p = warp_sum(qv * kj);
            if (lane == 0) red[warp] = p;
            __syncthreads();
            const float sc = (red[0] + red[1] + red[2] + red[3]) * scale + slope * (float) (step_s - j);
            const float m_new = fmaxf(m_val, sc);
            const float a0 = __expf(m_val - m_new);
            const float pj = __expf(sc - m_new);
            acc = fmaf(pj, vj, acc * a0);
            l_sum = l_sum * a0 + pj;
            m_val = m_new;
            __syncthreads();
        }
        aov = acc / l_sum;
    }
    if (ao_out) ao_out[h * 128 + d] = aov;
    if (xq) dsp2_quant_block(aov, h * 4 + warp, 0, 2048, xq, xd);
}


__global__ void __launch_bounds__(256) tail_swiglu_quant_kernel(const float* __restrict__ gate,
                                                                const float* __restrict__ up, int I,
                                                                int8_t* __restrict__ xq, float* __restrict__ xd,
                                                                const int32_t* __restrict__ stop) { STRATA_KACQ();
    if (stop != nullptr && *stop != 0) return;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const int i = blk * 32 + lane;
    const float g = gate[i];
    const float v = (g / (1.0f + __expf(-g))) * up[i];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    xq[i] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) xd[blk] = d;
}

// ============================================================================
// State Commit Kernels (Target -> Drafter, zero host sync)
// ============================================================================

__global__ void __launch_bounds__(256) commit_states_kernel(const float* __restrict__ head_mixed,
                                                            const float* __restrict__ tap_dev,
                                                            int n_taps, int aux_slot0, int bnd34_slot, int bnd38_slot,
                                                            int n_commit, int64_t new_seq_len, int is_cont,
                                                            float* __restrict__ h_prev_out,
                                                            float* __restrict__ aux_prev_out,
                                                            float* __restrict__ bnd34_out,
                                                            float* __restrict__ bnd38_out,
                                                            uint8_t* __restrict__ bnd_valid_out) { STRATA_KACQ();
    const int part = blockIdx.x;  // 0 = h_prev + bnd34/38, 1..5 = aux_prev[0..4]
    const int tid = threadIdx.x;
    constexpr int D = 2048;
    if (n_commit <= 0) return;
    const int last = n_commit - 1;
    const size_t tap_stride = (size_t) n_taps * D;

    if (part >= 1) {
        const int tap = part - 1;
        const float* src = tap_dev + (size_t) last * tap_stride + (size_t) (aux_slot0 + tap) * D;
        float* dst = aux_prev_out + (size_t) tap * D;
        for (int d = tid; d < D; d += 256) dst[d] = src[d];
        return;
    }

    if (head_mixed != nullptr) {
        const float* hsrc = head_mixed + (size_t) last * D;
        for (int d = tid; d < D; d += 256) h_prev_out[d] = hsrc[d];
    }

    const uint8_t old_bv1 = is_cont ? bnd_valid_out[1] : 0;
    const uint8_t old_bv2 = is_cont ? bnd_valid_out[2] : 0;
    uint8_t nbv0 = 0, nbv1 = 0, nbv2 = 0;

    if (n_commit == 1) {
        for (int d = tid; d < D; d += 256) {
            const float o34_1 = is_cont ? bnd34_out[1 * D + d] : 0.0f;
            const float o34_2 = is_cont ? bnd34_out[2 * D + d] : 0.0f;
            const float o38_1 = is_cont ? bnd38_out[1 * D + d] : 0.0f;
            const float o38_2 = is_cont ? bnd38_out[2 * D + d] : 0.0f;
            bnd34_out[0 * D + d] = o34_1;
            bnd34_out[1 * D + d] = o34_2;
            bnd34_out[2 * D + d] = tap_dev[(size_t) bnd34_slot * D + d];
            bnd38_out[0 * D + d] = o38_1;
            bnd38_out[1 * D + d] = o38_2;
            bnd38_out[2 * D + d] = tap_dev[(size_t) bnd38_slot * D + d];
        }
        nbv0 = (old_bv1 && new_seq_len >= 3) ? 1 : 0;
        nbv1 = (old_bv2 && new_seq_len >= 2) ? 1 : 0;
        nbv2 = (new_seq_len >= 1) ? 1 : 0;
    } else if (n_commit == 2) {
        for (int d = tid; d < D; d += 256) {
            const float o34_2 = is_cont ? bnd34_out[2 * D + d] : 0.0f;
            const float o38_2 = is_cont ? bnd38_out[2 * D + d] : 0.0f;
            bnd34_out[0 * D + d] = o34_2;
            bnd34_out[1 * D + d] = tap_dev[0 * tap_stride + (size_t) bnd34_slot * D + d];
            bnd34_out[2 * D + d] = tap_dev[1 * tap_stride + (size_t) bnd34_slot * D + d];
            bnd38_out[0 * D + d] = o38_2;
            bnd38_out[1 * D + d] = tap_dev[0 * tap_stride + (size_t) bnd38_slot * D + d];
            bnd38_out[2 * D + d] = tap_dev[1 * tap_stride + (size_t) bnd38_slot * D + d];
        }
        nbv0 = (old_bv2 && new_seq_len >= 3) ? 1 : 0;
        nbv1 = (new_seq_len >= 2) ? 1 : 0;
        nbv2 = (new_seq_len >= 1) ? 1 : 0;
    } else {
        const int r0 = last - 2, r1 = last - 1, r2 = last;
        for (int d = tid; d < D; d += 256) {
            bnd34_out[0 * D + d] = tap_dev[(size_t) r0 * tap_stride + (size_t) bnd34_slot * D + d];
            bnd34_out[1 * D + d] = tap_dev[(size_t) r1 * tap_stride + (size_t) bnd34_slot * D + d];
            bnd34_out[2 * D + d] = tap_dev[(size_t) r2 * tap_stride + (size_t) bnd34_slot * D + d];
            bnd38_out[0 * D + d] = tap_dev[(size_t) r0 * tap_stride + (size_t) bnd38_slot * D + d];
            bnd38_out[1 * D + d] = tap_dev[(size_t) r1 * tap_stride + (size_t) bnd38_slot * D + d];
            bnd38_out[2 * D + d] = tap_dev[(size_t) r2 * tap_stride + (size_t) bnd38_slot * D + d];
        }
        nbv0 = (new_seq_len >= 3) ? 1 : 0;
        nbv1 = (new_seq_len >= 2) ? 1 : 0;
        nbv2 = (new_seq_len >= 1) ? 1 : 0;
    }
    if (tid == 0) {
        bnd_valid_out[0] = nbv0;
        bnd_valid_out[1] = nbv1;
        bnd_valid_out[2] = nbv2;
    }
}

__global__ void __launch_bounds__(256) normalize_qsa_slots_kernel(const int32_t* __restrict__ raw_sel_5,
                                                                  int64_t layer_stride, int64_t row_stride,
                                                                  int last_off, int k_raw, int64_t seq_len,
                                                                  int k_sel, int w_loc,
                                                                  int32_t* __restrict__ out_slots_5,
                                                                  int32_t* __restrict__ out_cnts_5) { STRATA_KACQ();
    const int ql = blockIdx.x;  // 0..4
    const int tid = threadIdx.x;
    int32_t* out = out_slots_5 + (size_t) ql * k_sel;
    const int L_c = (int) seq_len;

    if (L_c <= 0) {
        for (int i = tid; i < k_sel; i += 256) out[i] = -1;
        if (tid == 0) out_cnts_5[ql] = 0;
        return;
    }
    if (L_c <= k_sel || raw_sel_5 == nullptr) {
        const int cnt = min(L_c, k_sel);
        for (int i = tid; i < k_sel; i += 256) out[i] = (i < cnt) ? i : -1;
        if (tid == 0) out_cnts_5[ql] = cnt;
        return;
    }

    // L_c > k_sel: collect up to (k_sel - w_loc) unique sparse cells < (L_c - w_loc) from raw_sel_5,
    // followed by the last w_loc local cells [L_c - w_loc .. L_c - 1].
    const int tail_start = L_c - w_loc;
    const int n_sp_cap = k_sel - w_loc;
    const int32_t* raw = raw_sel_5 + (size_t) ql * layer_stride + (size_t) last_off * row_stride;

    // Single-thread deterministic order-preserving compaction (~2050 ints in L1 = ~4 us)
    __shared__ int n_sp_sh;
    for (int i = tid; i < k_sel; i += 256) out[i] = -1;
    __syncthreads();
    if (tid == 0) {
        const int32_t s0 = (0 < k_raw) ? raw[0] : -2;
        const int32_t s1 = (1 < k_raw) ? raw[1] : -2;
        const int32_t s2 = (2 < k_raw) ? raw[2] : -2;
        int n_sp = 0;
        for (int i = 0; i < k_raw && n_sp < n_sp_cap; ++i) {
            const int32_t c = raw[i];
            if (c < 0 || c >= tail_start) continue;
            if (i >= 3 && (c == s0 || c == s1 || c == s2)) continue;
            out[n_sp++] = c;
        }
        n_sp_sh = n_sp;
        out_cnts_5[ql] = n_sp + w_loc;
    }
    __syncthreads();
    const int n_sp = n_sp_sh;
    for (int i = tid; i < w_loc; i += 256) out[n_sp + i] = tail_start + i;
}


// ============================================================================
// Tiled Q4_0 dp4a GEMM (reuses planar int8 + f32 activation buffer xqp_/xdp_)
// ============================================================================

struct Dsp2Q4Seg { const uint8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Dsp2Q4Segs { Dsp2Q4Seg s[3]; int n; const int32_t* stop = nullptr; };

__device__ __forceinline__ int dsp2_u4_to_i8(uint32_t u) {
    // 4 unsigned nibbles in [0..15] -> 4 signed int8 in [-8..+7] with zero cross-byte borrow
    return (int) ((((u & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
}

// GGUF Q4_0 blocks (18 bytes: fp16 d, 16 bytes lo=0..15 / hi=16..31) -> tiled uint2 nibbles + tiled fp16 d plane.
// Each 16-byte block is repacked so even lane reads bytes 0..7 (elems 0..15) as uint2(lo=0..3|hi=4..7, lo=8..11|hi=12..15)
// and odd lane reads bytes 8..15 (elems 16..31) as uint2(lo=16..19|hi=20..23, lo=24..27|hi=28..31).
__global__ void q4_tile_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs,
                               __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + bi * 16;
    const uint8_t* p = src + 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[k]      = (uint8_t) ((p[k]      & 0x0Fu) | ((p[4 + k]  & 0x0Fu) << 4));
        o[4 + k]  = (uint8_t) ((p[8 + k]  & 0x0Fu) | ((p[12 + k] & 0x0Fu) << 4));
        o[8 + k]  = (uint8_t) ((p[k]      >> 4)    | ((p[4 + k]  >> 4)    << 4));
        o[12 + k] = (uint8_t) ((p[8 + k]  >> 4)    | ((p[12 + k] >> 4)    << 4));
    }
}

template <int WARPS, int R, int STEPS, int PF, int NC>
__global__ void __launch_bounds__(WARPS * 32) gemm_q4_rp_kernel(Dsp2Q4Segs segs, const int8_t* __restrict__ xq,
                                                                const float* __restrict__ xd, int ncols) { STRATA_KACQ();
    if (segs.stop != nullptr && *segs.stop != 0) return;
    static_assert(STEPS % PF == 0, "gemm_q4_rp_kernel: whole prefetch groups");
    constexpr int PER = 8 / R, n_in = STEPS * 512, nb = n_in / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * WARPS + warp;
    const int row_g = (wg / PER) * 8, sub = (wg % PER) * R;
    int si = 0;
    while (si + 1 < segs.n && row_g >= segs.s[si + 1].row0) ++si;
    const Dsp2Q4Seg sg = segs.s[si];
    const int row0 = row_g - sg.row0;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < STEPS; s0 += PF) {
        uint2 w[PF][R];
        float dw[PF][R];
#pragma unroll
        for (int p = 0; p < PF; ++p)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w[p][r] = wq[(size_t) (s0 + p) * 256 + r * 32];
                dw[p][r] = __half2float(wd[(size_t) (s0 + p) * 128 + r * 16]);
            }
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int st = s0 + p;
            int4 wu[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wu[r].x = dsp2_u4_to_i8(w[p][r].x);
                wu[r].y = dsp2_u4_to_i8(w[p][r].x >> 4);
                wu[r].z = dsp2_u4_to_i8(w[p][r].y);
                wu[r].w = dsp2_u4_to_i8(w[p][r].y >> 4);
            }
            float xs[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(wu[r].x, x.x, 0);
                    isum = STRATA_DP4A(wu[r].y, x.y, isum);
                    isum = STRATA_DP4A(wu[r].z, x.z, isum);
                    isum = STRATA_DP4A(wu[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[p][r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[r][c];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0 && c < ncols) sg.y[(size_t) c * sg.n_out + row0 + sub + r] = v;
        }
}

template <int RGROUPS, int KPAR, int STEPS, int PF, int NC>
__global__ void __launch_bounds__(RGROUPS * KPAR * 32) gemm_q4_rp_kpar_kernel(Dsp2Q4Segs segs,
                                                                              const int8_t* __restrict__ xq,
                                                                              const float* __restrict__ xd, int ncols) { STRATA_KACQ();
    if (segs.stop != nullptr && *segs.stop != 0) return;
    static_assert(STEPS % KPAR == 0 && (STEPS / KPAR) % PF == 0, "gemm_q4_rp_kpar_kernel: whole split-k/pf groups");
    constexpr int n_in = STEPS * 512, nb = n_in / 32, STEPS_P = STEPS / KPAR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rg = warp / KPAR, kp = warp % KPAR;
    const int row = blockIdx.x * RGROUPS + rg;
    const int row_g = row & ~7, sub = row & 7;
    int si = 0;
    while (si + 1 < segs.n && row_g >= segs.s[si + 1].row0) ++si;
    const Dsp2Q4Seg sg = segs.s[si];
    const int r0 = row_g - sg.row0;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) r0 * (n_in / 2)) + lane + sub * 32;
    const __half* wd = sg.d + (size_t) r0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const int st_beg = kp * STEPS_P, st_end = st_beg + STEPS_P;
#pragma unroll 1
    for (int s0 = st_beg; s0 < st_end; s0 += PF) {
        uint2 w[PF];
        float dw[PF];
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            w[p] = wq[(size_t) (s0 + p) * 256];
            dw[p] = __half2float(wd[(size_t) (s0 + p) * 128]);
        }
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int st = s0 + p;
            const int w0 = dsp2_u4_to_i8(w[p].x);
            const int w1 = dsp2_u4_to_i8(w[p].x >> 4);
            const int w2 = dsp2_u4_to_i8(w[p].y);
            const int w3 = dsp2_u4_to_i8(w[p].y >> 4);
            float xs[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
                int isum = STRATA_DP4A(w0, x.x, 0);
                isum = STRATA_DP4A(w1, x.y, isum);
                isum = STRATA_DP4A(w2, x.z, isum);
                isum = STRATA_DP4A(w3, x.w, isum);
                acc[c] = fmaf(dw[p] * xs[c], (float) isum, acc[c]);
            }
        }
    }
    __shared__ float smem[RGROUPS][KPAR][NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) smem[rg][kp][c] = v;
    }
    __syncthreads();
    if (kp == 0 && lane < NC && lane < ncols) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < KPAR; ++k) tot += smem[rg][k][lane];
        sg.y[(size_t) lane * sg.n_out + r0 + sub] = tot;
    }
}

template <int NC>
__global__ void __launch_bounds__(128) gemm_q4_r_kernel(Dsp2Q4Segs segs, const int8_t* __restrict__ xq,
                                                        const float* __restrict__ xd, int n_in, int ncols) { STRATA_KACQ();
    if (segs.stop != nullptr && *segs.stop != 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * 4 + warp;
    const int row_g = (wg / 8) * 8, sub = wg & 7;
    int si = 0;
    while (si + 1 < segs.n && row_g >= segs.s[si + 1].row0) ++si;
    const Dsp2Q4Seg sg = segs.s[si];
    const int row0 = row_g - sg.row0, nb = n_in / 32, steps = n_in / 512;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int st = 0; st < steps; ++st) {
        const uint2 w = wq[(size_t) st * 256];
        const float dw = __half2float(wd[(size_t) st * 128]);
        const int w0 = dsp2_u4_to_i8(w.x), w1 = dsp2_u4_to_i8(w.x >> 4);
        const int w2 = dsp2_u4_to_i8(w.y), w3 = dsp2_u4_to_i8(w.y >> 4);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= ncols) break;
            const float xs = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int isum = STRATA_DP4A(w0, x.x, 0);
            isum = STRATA_DP4A(w1, x.y, isum);
            isum = STRATA_DP4A(w2, x.z, isum);
            isum = STRATA_DP4A(w3, x.w, isum);
            acc[c] = fmaf(dw * xs, (float) isum, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c >= ncols) break;
        float v = acc[c];
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) sg.y[(size_t) c * sg.n_out + row0 + sub] = v;
    }
}

// ============================================================================
// Device-side ver.commit() overlap + fused graph-internal commit_verify
// ============================================================================

__global__ void __launch_bounds__(32) signal_seq_kernel(int32_t* __restrict__ d_seq, int32_t val) {
    if (threadIdx.x == 0) {
        __threadfence();
        atomicExch(d_seq, val);
    }
}

__global__ void __launch_bounds__(32) wait_seq_kernel(int32_t* __restrict__ d_seq,
                                                      const int32_t* __restrict__ d_target) { STRATA_KACQ();
    if (threadIdx.x == 0) {
        const int32_t t = *d_target;
        if (t > 0) {
            while (atomicAdd(d_seq, 0) < t) {}
            __threadfence();
        }
    }
}

// Fused 13-block vectorized commit_verify inside the draft graph:
// blk 0 = h_prev, blk 1 = bnd34 + bnd_valid, blk 2 = bnd38, blk 3..7 = aux[0..4], blk 8..12 = normalize_qsa_slots[0..4].
__global__ void __launch_bounds__(256) commit_verify_dev_kernel(const float* __restrict__ head_mixed,
                                                                const float* __restrict__ tap_dev,
                                                                int n_taps, int aux_slot0, int bnd34_slot, int bnd38_slot,
                                                                const int32_t* __restrict__ raw_sel_5,
                                                                int64_t layer_stride, int64_t row_stride,
                                                                int k_sel, int w_loc,
                                                                const int32_t* __restrict__ mc,
                                                                float* __restrict__ h_prev_out,
                                                                float* __restrict__ aux_prev_out,
                                                                float* __restrict__ bnd34_out,
                                                                float* __restrict__ bnd38_out,
                                                                uint8_t* __restrict__ bnd_valid_out,
                                                                int32_t* __restrict__ out_slots_5,
                                                                int32_t* __restrict__ out_cnts_5) { STRATA_KACQ();
    if (mc[0] == 0) return;
    const int n_commit = mc[1];
    if (n_commit <= 0) return;
    const int64_t new_seq_len = (int64_t) mc[2];
    const int k_raw = mc[3];
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    constexpr int D = 2048, D4 = D / 4;  // 512 float4s -> 2 float4s per thread!
    const int last = n_commit - 1;
    const size_t tap_stride4 = (size_t) n_taps * D4;

    if (blk == 0) {
        if (head_mixed != nullptr) {
            const float4* hsrc = reinterpret_cast<const float4*>(head_mixed) + (size_t) last * D4;
            float4* hdst = reinterpret_cast<float4*>(h_prev_out);
            hdst[tid] = hsrc[tid];
            hdst[tid + 256] = hsrc[tid + 256];
        }
        return;
    }
    if (blk == 1 || blk == 2) {
        const bool is34 = (blk == 1);
        const int bslot = is34 ? bnd34_slot : bnd38_slot;
        float4* bout = reinterpret_cast<float4*>(is34 ? bnd34_out : bnd38_out);
        const float4* t4 = reinterpret_cast<const float4*>(tap_dev);
        if (n_commit == 1) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = tid + j * 256;
                const float4 o1 = bout[1 * D4 + d], o2 = bout[2 * D4 + d];
                bout[0 * D4 + d] = o1;
                bout[1 * D4 + d] = o2;
                bout[2 * D4 + d] = t4[(size_t) bslot * D4 + d];
            }
        } else if (n_commit == 2) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = tid + j * 256;
                const float4 o2 = bout[2 * D4 + d];
                bout[0 * D4 + d] = o2;
                bout[1 * D4 + d] = t4[0 * tap_stride4 + (size_t) bslot * D4 + d];
                bout[2 * D4 + d] = t4[1 * tap_stride4 + (size_t) bslot * D4 + d];
            }
        } else {
            const int r0 = last - 2, r1 = last - 1, r2 = last;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = tid + j * 256;
                bout[0 * D4 + d] = t4[(size_t) r0 * tap_stride4 + (size_t) bslot * D4 + d];
                bout[1 * D4 + d] = t4[(size_t) r1 * tap_stride4 + (size_t) bslot * D4 + d];
                bout[2 * D4 + d] = t4[(size_t) r2 * tap_stride4 + (size_t) bslot * D4 + d];
            }
        }
        if (is34 && tid == 0) {
            const uint8_t old_bv1 = bnd_valid_out[1], old_bv2 = bnd_valid_out[2];
            bnd_valid_out[0] = ((n_commit == 1 ? old_bv1 : (n_commit == 2 ? old_bv2 : 1)) && new_seq_len >= 3) ? 1 : 0;
            bnd_valid_out[1] = ((n_commit == 1 ? old_bv2 : 1) && new_seq_len >= 2) ? 1 : 0;
            bnd_valid_out[2] = (new_seq_len >= 1) ? 1 : 0;
        }
        return;
    }
    if (blk < 8) {
        const int tap = blk - 3;
        const float4* src = reinterpret_cast<const float4*>(tap_dev) + (size_t) last * tap_stride4 + (size_t) (aux_slot0 + tap) * D4;
        float4* dst = reinterpret_cast<float4*>(aux_prev_out) + (size_t) tap * D4;
        dst[tid] = src[tid];
        dst[tid + 256] = src[tid + 256];
        return;
    }

    // Blocks 8..12: normalize_qsa_slots for layers 0..4
    const int ql = blk - 8;
    int32_t* out = out_slots_5 + (size_t) ql * k_sel;
    const int L_c = (int) new_seq_len;
    if (L_c <= 0) {
        for (int i = tid; i < k_sel; i += 256) out[i] = -1;
        if (tid == 0) out_cnts_5[ql] = 0;
        return;
    }
    if (L_c <= k_sel || raw_sel_5 == nullptr) {
        const int cnt = min(L_c, k_sel);
        for (int i = tid; i < k_sel; i += 256) out[i] = (i < cnt) ? i : -1;
        if (tid == 0) out_cnts_5[ql] = cnt;
        return;
    }
    const int tail_start = L_c - w_loc;
    const int n_sp_cap = k_sel - w_loc;
    const int32_t* raw = raw_sel_5 + (size_t) ql * layer_stride + (size_t) last * row_stride;
    __shared__ int n_sp_sh;
    for (int i = tid; i < k_sel; i += 256) out[i] = -1;
    __syncthreads();
    if (tid == 0) {
        const int32_t s0 = (0 < k_raw) ? raw[0] : -2;
        const int32_t s1 = (1 < k_raw) ? raw[1] : -2;
        const int32_t s2 = (2 < k_raw) ? raw[2] : -2;
        int n_sp = 0;
        for (int i = 0; i < k_raw && n_sp < n_sp_cap; ++i) {
            const int32_t c = raw[i];
            if (c < 0 || c >= tail_start) continue;
            if (i >= 3 && (c == s0 || c == s1 || c == s2)) continue;
            out[n_sp++] = c;
        }
        n_sp_sh = n_sp;
        out_cnts_5[ql] = n_sp + w_loc;
    }
    __syncthreads();
    const int n_sp = n_sp_sh;
    for (int i = tid; i < w_loc; i += 256) out[n_sp + i] = tail_start + i;
}

__global__ void __launch_bounds__(256) gguf_extract_q4_0_tiled_kernel(int ty, const uint8_t* __restrict__ table,
                                                                      size_t row_bytes, const int32_t* __restrict__ ids,
                                                                      int n_rows, int V, int H,
                                                                      uint8_t* __restrict__ out_qs,
                                                                      __half* __restrict__ out_dpl) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tok = (ids != nullptr) ? ids[r] : r;
    if (tok < 0) tok = 0;
    if (tok >= V) tok = V - 1;
    const uint8_t* src = table + (size_t) tok * row_bytes;
    __shared__ float buf[2048];
    __shared__ uint8_t qsh[8][32];
    const int n_sb = H / 256;
    for (int sb = warp; sb < n_sb; sb += 8) {
        dq_superblock_warp(ty, src, sb, buf + sb * 256, lane);
    }
    __syncthreads();
    const int nb = H / 32;
    const int g = r >> 3, rr = r & 7;
    for (int b = warp; b < nb; b += 8) {
        const float v = buf[b * 32 + lane];
        float maxv = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, maxv, o);
            if (fabsf(ov) > fabsf(maxv)) maxv = ov;
        }
        const float d = maxv / -8.0f;
        const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int q = (int) truncf(v * inv + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        qsh[warp][lane] = (uint8_t) q;
        __syncwarp();
        const int st = b >> 4, bi = b & 15;
        if (lane == 0) {
            out_dpl[(size_t) g * 8 * nb + (size_t) st * 128 + rr * 16 + bi] = __float2half(d);
        }
        if (lane < 4) {
            uint8_t* o = out_qs + (size_t) g * 8 * (H / 2) + (size_t) st * 2048 + rr * 256 + bi * 16;
            const int k = lane;
            o[k]      = (uint8_t) (qsh[warp][k]      | (qsh[warp][4 + k]  << 4));
            o[4 + k]  = (uint8_t) (qsh[warp][8 + k]  | (qsh[warp][12 + k] << 4));
            o[8 + k]  = (uint8_t) (qsh[warp][16 + k] | (qsh[warp][20 + k] << 4));
            o[12 + k] = (uint8_t) (qsh[warp][24 + k] | (qsh[warp][28 + k] << 4));
        }
    }
}

__global__ void __launch_bounds__(256) qsp_assemble_rms_quant_kernel(const float* __restrict__ raw_e_a,
                                                                     const float* __restrict__ e_pred,
                                                                     const float* __restrict__ emb_norm,
                                                                     float* __restrict__ e_in_7,
                                                                     float* __restrict__ en_7,
                                                                     float eps,
                                                                     int8_t* __restrict__ xq,
                                                                     float* __restrict__ xd) { STRATA_KACQ();
    const int r = blockIdx.x;  // 0..6
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int D = 2048;
    const float* src = (r == 0) ? raw_e_a : (e_pred + (size_t) (r - 1) * D);
    float* ein_row = e_in_7 ? (e_in_7 + (size_t) r * D) : nullptr;
    float* en_row  = en_7   ? (en_7   + (size_t) r * D) : nullptr;
    __shared__ float red[8];
    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = (warp + j * 8) * 32 + lane;
        const float v = src[i];
        xv[j] = v;
        if (ein_row) ein_row[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        const int i = blk * 32 + lane;
        const float nv = xv[j] * inv * emb_norm[i];
        if (en_row) en_row[i] = nv;
        dsp2_quant_block(nv, blk, r, D, xq, xd);
    }
}

__global__ void __launch_bounds__(256) quant_rows_dup_kernel(const float* __restrict__ x, int K,
                                                             int8_t* __restrict__ xq1, float* __restrict__ xd1,
                                                             int8_t* __restrict__ xq2, float* __restrict__ xd2) { STRATA_KACQ();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    const float v = x[(size_t) col * K + blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int8_t q = (int8_t) __float2int_rn(v * inv);
    const size_t off = (size_t) col * K + blk * 32 + lane;
    xq1[off] = q;
    if (xq2) xq2[off] = q;
    if (lane == 0) {
        const size_t doff = (size_t) col * (K / 32) + blk;
        xd1[doff] = d;
        if (xd2) xd2[doff] = d;
    }
}

struct Dsp2BatchQ4Mats {
    const uint8_t* q[6];
    const __half* d[6];
    float* y[6];
};

template <int STEPS, int PF>
__global__ void __launch_bounds__(128) gemv_batched_q4_kernel(Dsp2BatchQ4Mats bm, const int8_t* __restrict__ xq,
                                                              const float* __restrict__ xd, int n_out) { STRATA_KACQ();
    static_assert(STEPS % PF == 0, "whole prefetch groups");
    constexpr int n_in = STEPS * 512, nb = n_in / 32;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * 4 + warp;
    const int row0 = (wg >> 3) * 8, sub = wg & 7;
    if (row0 + sub >= n_out) return;
    const uint2* wq = reinterpret_cast<const uint2*>(bm.q[b] + (size_t) row0 * (n_in / 2)) + lane + sub * 32;
    const __half* wd = bm.d[b] + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq + (size_t) b * n_in) + lane;
    const float* xdb = xd + (size_t) b * nb + (lane >> 1);
    float acc = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < STEPS; s0 += PF) {
        uint2 w[PF];
        float dw[PF];
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            w[p] = wq[(size_t) (s0 + p) * 256];
            dw[p] = __half2float(wd[(size_t) (s0 + p) * 128]);
        }
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int st = s0 + p;
            const float xs = xdb[st * 16];
            const int4 x = xv[st * 32];
            int isum = STRATA_DP4A(dsp2_u4_to_i8(w[p].x), x.x, 0);
            isum = STRATA_DP4A(dsp2_u4_to_i8(w[p].x >> 4), x.y, isum);
            isum = STRATA_DP4A(dsp2_u4_to_i8(w[p].y), x.z, isum);
            isum = STRATA_DP4A(dsp2_u4_to_i8(w[p].y >> 4), x.w, isum);
            acc = fmaf(dw[p] * xs, (float) isum, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) bm.y[b][row0 + sub] = acc;
}

}  // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

namespace { const int32_t* g_dsp2_stop = nullptr; }
void dsp2_set_stop(const int32_t* stop) { g_dsp2_stop = stop; }

void dsp2_bf16_gemm(const uint16_t* w_bf16, const float* x, float* y, int n_in, int n_out, int ncols,
                    int act_mode, bool add_to_y, void* stream) {
    const unsigned grid = (unsigned) ((n_out + 7) / 8);
    cudaStream_t cs = (cudaStream_t) stream;
    auto launch = [&]<int ACT, bool ADD>() {
        if (ncols == 1)      bf16_gemm_kernel<ACT, ADD, 1><<<grid, 256, 0, cs>>>(w_bf16, x, y, n_in, n_out, g_dsp2_stop);
        else if (ncols == 6) bf16_gemm_kernel<ACT, ADD, 6><<<grid, 256, 0, cs>>>(w_bf16, x, y, n_in, n_out, g_dsp2_stop);
        else                 bf16_gemm_kernel<ACT, ADD, 7><<<grid, 256, 0, cs>>>(w_bf16, x, y, n_in, n_out, g_dsp2_stop);
    };
    if (act_mode == 0 && !add_to_y)      launch.template operator()<0, false>();
    else if (act_mode == 0 && add_to_y)  launch.template operator()<0, true>();
    else if (act_mode == 1 && !add_to_y) launch.template operator()<1, false>();
    else if (act_mode == 1 && add_to_y)  launch.template operator()<1, true>();
    else if (act_mode == 2 && !add_to_y) launch.template operator()<2, false>();
    else                                 launch.template operator()<2, true>();
    check("dsp2_bf16_gemm");
}

void dsp2_silu_f32(const float* x, float* y, int n, void* stream) {
    silu_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("dsp2_silu_f32");
}

void dsp2_silu_quant(const float* x, int K, int rows, void* xq, float* xd, void* stream) {
    silu_quant_kernel<<<dim3((unsigned) ((K / 32 + 7) / 8), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        x, K, static_cast<int8_t*>(xq), xd);
    check("dsp2_silu_quant");
}

void dsp2_gemv_batched_q8(const void* const* w_ptrs, float* const* y_ptrs, int n_batch,
                          const void* xq, const float* xd, int n_in, int n_out, void* stream) {
    if (n_batch < 1 || n_batch > 6 || (n_out & 7) != 0) throw std::invalid_argument("dsp2_gemv_batched_q8: invalid shape");
    Dsp2BatchMats bm{};
    for (int i = 0; i < n_batch; ++i) {
        const int8_t* q = static_cast<const int8_t*>(w_ptrs[i]);
        bm.q[i] = q;
        bm.d[i] = reinterpret_cast<const __half*>(q + (size_t) n_out * n_in);
        bm.y[i] = y_ptrs[i];
    }
    const dim3 grid((unsigned) (n_out / 4), (unsigned) n_batch);
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t cs = (cudaStream_t) stream;
    if (n_in == 512)       gemv_batched_q8_kernel<1, 1><<<grid, 128, 0, cs>>>(bm, xqp, xd, n_out);
    else if (n_in == 2048) gemv_batched_q8_kernel<4, 4><<<grid, 128, 0, cs>>>(bm, xqp, xd, n_out);
    else throw std::invalid_argument("dsp2_gemv_batched_q8: unsupported n_in");
    check("dsp2_gemv_batched_q8");
}

void dsp2_add_f32(const float* a, const float* b, float* y, int n, void* stream) {
    add_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(a, b, y, n);
    check("dsp2_add_f32");
}

void dsp2_f32_to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("dsp2_f32_to_bf16");
}

void dsp2_rmsnorm_f32(const float* x, const float* w, float* y, int rows, int D, float eps, void* stream) {
    rmsnorm_f32_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, y, D, eps);
    check("dsp2_rmsnorm_f32");
}

void dsp2_swiglu_f32(const float* gu, float* y, int rows, int d_ff, void* stream) {
    const int n = rows * d_ff;
    swiglu_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, y, rows, d_ff);
    check("dsp2_swiglu_f32");
}

void dsp2_aux5_rmsnorm(const float* aux_prev, const int32_t* valid_prev, const float* aux_norms5,
                       float* aux_cat_10240, float eps, void* stream, void* xq, float* xd) {
    aux5_rmsnorm_kernel<<<5, 256, 0, (cudaStream_t) stream>>>(
        aux_prev, valid_prev, aux_norms5, aux_cat_10240, eps, static_cast<int8_t*>(xq), xd);
    check("dsp2_aux5_rmsnorm");
}

void dsp2_entry_dual_eh_norm(const float* raw_e_a, const float* h_fused, const int32_t* valid_prev,
                             const float* mtp_ew, const float* mtp_hw, const float* si_ew, const float* si_hw,
                             float* mtp_cat_4096, float* si_cat_4096, float* anc_rms_out, float eps, void* stream,
                             void* xq_mtp, float* xd_mtp, void* xq_si, float* xd_si) {
    entry_dual_eh_norm_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        raw_e_a, h_fused, valid_prev, mtp_ew, mtp_hw, si_ew, si_hw, mtp_cat_4096, si_cat_4096, anc_rms_out, eps,
        static_cast<int8_t*>(xq_mtp), xd_mtp, static_cast<int8_t*>(xq_si), xd_si);
    check("dsp2_entry_dual_eh_norm");
}

void dsp2_ctx_prepare(const float* aux_prev, const float* h_prev, const int32_t* valid_prev,
                      const float* fusion_probs_5x6, float* taps6_flat_12288, float* res_ctx5, void* stream,
                      void* xq, float* xd) {
    ctx_prepare_kernel<<<8, 256, 0, (cudaStream_t) stream>>>(
        aux_prev, h_prev, valid_prev, fusion_probs_5x6, taps6_flat_12288, res_ctx5, static_cast<int8_t*>(xq), xd);
    check("dsp2_ctx_prepare");
}

void dsp2_ctx5_add_rmsnorm(const float* base_ctx, const float* res_ctx5, const float* ctx_norm_w,
                           float* ctx5_n, float eps, void* stream, void* xq, float* xd) {
    ctx5_add_rmsnorm_kernel<<<5, 256, 0, (cudaStream_t) stream>>>(
        base_ctx, res_ctx5, ctx_norm_w, ctx5_n, eps, static_cast<int8_t*>(xq), xd);
    check("dsp2_ctx5_add_rmsnorm");
}

void dsp2_slot_init_assemble(const float* raw_e_a, const float* mtp_delta, const float* mtp_gate,
                             const float* tail_delta_6, const float* slot_embed_6, const float* anc_rms,
                             const int32_t* valid_prev, const float* ctx0, const float* ctx0_gate,
                             const float* in_ln0, float* h_out_7, float* hn0_out_7,
                             float eps, void* stream, void* xq, float* xd) {
    slot_init_assemble_kernel<<<7, 256, 0, (cudaStream_t) stream>>>(
        raw_e_a, mtp_delta, mtp_gate, tail_delta_6, slot_embed_6, anc_rms, valid_prev,
        ctx0, ctx0_gate, in_ln0, h_out_7, hn0_out_7, eps, static_cast<int8_t*>(xq), xd);
    check("dsp2_slot_init_assemble");
}

void dsp2_conv2_prep_steer(const float* hn, const float* c_dyn, const float* base4,
                           const float* q_steer, float steer_scale,
                           float* hn_conv, float* hq_out, float* hkv_out, void* stream,
                           void* xq0, float* xd0, void* xq1, float* xd1) {
    conv2_prep_steer_kernel<<<dim3(8, 7), 256, 0, (cudaStream_t) stream>>>(
        hn, c_dyn, base4, q_steer, steer_scale, hn_conv, hq_out, hkv_out,
        static_cast<int8_t*>(xq0), xd0, static_cast<int8_t*>(xq1), xd1);
    check("dsp2_conv2_prep_steer");
}

void dsp2_conv2_finish_add_rmsnorm(const float* sub, const float* c_dyn, const float* base4, const float* res,
                                   const float* norm_w, float* h_out, float* hn_out, float eps, void* stream,
                                   void* xq, float* xd) {
    conv2_finish_add_rmsnorm_kernel<<<7, 256, 0, (cudaStream_t) stream>>>(
        sub, c_dyn, base4, res, norm_w, h_out, hn_out, eps, static_cast<int8_t*>(xq), xd);
    check("dsp2_conv2_finish_add_rmsnorm");
}

void dsp2_qsa_qkv_prep(const float* q_in_8192, const float* k_in_512, const float* v_in_512,
                       const int32_t* anc_pos, float theta,
                       const float* q_norm_1p, const float* q_scale_1p, const float* k_norm_1p,
                       float* q_rot_7x16x256, float* k_blk_7x2x256, float* v_blk_7x2x256,
                       float eps, void* stream) {
    qsa_qkv_prep_kernel<<<dim3(7, 18), 256, 0, (cudaStream_t) stream>>>(
        q_in_8192, k_in_512, v_in_512, anc_pos, theta, q_norm_1p, q_scale_1p, k_norm_1p,
        q_rot_7x16x256, k_blk_7x2x256, v_blk_7x2x256, eps);
    check("dsp2_qsa_qkv_prep");
}

void dsp2_qsa_splitk_attn(const float* q_rot, const QsaAttnPools& pools, int page_size,
                          const int32_t* sel_slots, const int32_t* sel_cnt,
                          float* o_part, float* lse_part, int split_k, void* stream) {
    const dim3 grid((unsigned) split_k, 2, 2);
    cudaStream_t cs = (cudaStream_t) stream;
    int kv_mode = 0;
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) kv_mode = 3;
    else if (pools.k_q4 != nullptr) kv_mode = 2;
    else if (pools.k_q != nullptr) kv_mode = 1;
    if (kv_mode == 0)      qsa_splitk_attn_kernel<0><<<grid, 256, 0, cs>>>(q_rot, pools, page_size, sel_slots, sel_cnt, o_part, lse_part, split_k);
    else if (kv_mode == 1) qsa_splitk_attn_kernel<1><<<grid, 256, 0, cs>>>(q_rot, pools, page_size, sel_slots, sel_cnt, o_part, lse_part, split_k);
    else if (kv_mode == 3) qsa_splitk_attn_kernel<3><<<grid, 256, 0, cs>>>(q_rot, pools, page_size, sel_slots, sel_cnt, o_part, lse_part, split_k);
    else                   qsa_splitk_attn_kernel<2><<<grid, 256, 0, cs>>>(q_rot, pools, page_size, sel_slots, sel_cnt, o_part, lse_part, split_k);
    check("dsp2_qsa_splitk_attn");
}

void dsp2_qsa_combine_blk7_sink_gate(const float* q_rot, const float* k_blk, const float* v_blk,
                                     const float* q_in_raw_8192, const float* o_part, const float* lse_part,
                                     const float* sink_logits, float* ao_heads_7x4096, float* qsa_stats_7x32,
                                     int split_k, void* stream, void* xq, float* xd) {
    qsa_combine_blk7_sink_gate_kernel<<<dim3(7, 16), 256, 0, (cudaStream_t) stream>>>(
        q_rot, k_blk, v_blk, q_in_raw_8192, o_part, lse_part, sink_logits, ao_heads_7x4096, qsa_stats_7x32, split_k,
        static_cast<int8_t*>(xq), xd);
    check("dsp2_qsa_combine_blk7_sink_gate");
}

void dsp2_gdn_conv4_prep(const float* q_draft_7x2048, const float* kv_draft_7x6144, const float* ab_draft_7x64,
                         const float* q_bnd_3x2048, const float* kv_bnd_3x6144, const uint8_t* bnd_valid_3,
                         const float* conv_w, const float* dt_bias, const float* a_log,
                         float* q_hv_32x7x128, float* k_hv_32x7x128, float* v_hv_32x7x128,
                         float* g_32x7, float* beta_32x7, bool is_wy, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (is_wy) {
        gdn_conv4_prep_kernel<true><<<32, 128, 0, cs>>>(
            q_draft_7x2048, kv_draft_7x6144, ab_draft_7x64, q_bnd_3x2048, kv_bnd_3x6144, bnd_valid_3,
            conv_w, dt_bias, a_log, q_hv_32x7x128, k_hv_32x7x128, v_hv_32x7x128, g_32x7, beta_32x7);
    } else {
        gdn_conv4_prep_kernel<false><<<32, 128, 0, cs>>>(
            q_draft_7x2048, kv_draft_7x6144, ab_draft_7x64, q_bnd_3x2048, kv_bnd_3x6144, bnd_valid_3,
            conv_w, dt_bias, a_log, q_hv_32x7x128, k_hv_32x7x128, v_hv_32x7x128, g_32x7, beta_32x7);
    }
    check("dsp2_gdn_conv4_prep");
}

void dsp2_gdn_state_wy7_gated_norm(const float* q_hv, const float* k_hv, const float* v_hv,
                                   const float* g_in, const float* beta_in, const float* z_in_7x4096,
                                   const float* ssm_state_strata, const int32_t* valid_prev,
                                   const float* norm_w_128, float* o_out_7x4096,
                                   float eps, bool is_wy, void* stream, void* xq, float* xd) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (is_wy) {
        gdn_state_wy7_gated_norm_kernel<true><<<32, 128, 0, cs>>>(
            q_hv, k_hv, v_hv, g_in, beta_in, z_in_7x4096, ssm_state_strata, valid_prev, norm_w_128, o_out_7x4096, eps,
            static_cast<int8_t*>(xq), xd);
    } else {
        gdn_state_wy7_gated_norm_kernel<false><<<32, 128, 0, cs>>>(
            q_hv, k_hv, v_hv, g_in, beta_in, z_in_7x4096, ssm_state_strata, valid_prev, norm_w_128, o_out_7x4096, eps,
            static_cast<int8_t*>(xq), xd);
    }
    check("dsp2_gdn_state_wy7_gated_norm");
}

void dsp2_clsm_gate_lat(const float* h_down_7x128, const float* qsa_stats_7x32,
                        const float* s_down_w_128x32, const float* s_down_b_128,
                        float* lat_7x128, void* stream) {
    clsm_gate_lat_kernel<<<7, 128, 0, (cudaStream_t) stream>>>(h_down_7x128, qsa_stats_7x32, s_down_w_128x32, s_down_b_128, lat_7x128);
    check("dsp2_clsm_gate_lat");
}

void dsp2_clsm_gate_apply_add(float* ao_7x2048, const float* go_7x2048, const float* dyn_7x2048,
                              const float* base_scale_2048, void* stream) {
    clsm_gate_apply_add_kernel<<<(7 * 2048 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(ao_7x2048, go_7x2048, dyn_7x2048, base_scale_2048);
    check("dsp2_clsm_gate_apply_add");
}

void dsp2_qsp_top2_clusters(const float* c_logits_6x1024, const int32_t* cluster_token_ids,
                            const uint8_t* cluster_is_novel, int32_t* dyn_ids_6x512,
                            uint8_t* dyn_nov_6x512, void* stream) {
    qsp_top2_clusters_kernel<<<6, 256, 0, (cudaStream_t) stream>>>(
        c_logits_6x1024, cluster_token_ids, cluster_is_novel, dyn_ids_6x512, dyn_nov_6x512);
    check("dsp2_qsp_top2_clusters");
}

void dsp2_head_gather_dot(int head_type, const void* head_w, size_t row_bytes,
                          const float* x, const float* x2_opt, const int32_t* ids, const uint8_t* mask_opt,
                          float neg_fill, float* out_scores, int n_rows, int K, int V, int H,
                          int32_t* out_argmax_tok, int32_t* out_toks_slot, void* stream, float* out_prob_slot,
                          int32_t* exit_meta, int32_t* exit_nvalid, int step) {
    cudaStream_t cs = (cudaStream_t) stream;
    const dim3 grid((unsigned) ((K + 7) / 8), (unsigned) n_rows);
    const auto* hw = static_cast<const uint8_t*>(head_w);
    if (H == 2048 && head_type == 14) {
        head_gather_dot_q81_kernel<14><<<grid, 256, 0, cs>>>(hw, row_bytes, x, x2_opt, ids, mask_opt, neg_fill, out_scores, K, V, H, g_dsp2_stop);
    } else if (H == 2048 && head_type == 13) {
        head_gather_dot_q81_kernel<13><<<grid, 256, 0, cs>>>(hw, row_bytes, x, x2_opt, ids, mask_opt, neg_fill, out_scores, K, V, H, g_dsp2_stop);
    } else if (H == 2048 && head_type == 12) {
        head_gather_dot_q81_kernel<12><<<grid, 256, 0, cs>>>(hw, row_bytes, x, x2_opt, ids, mask_opt, neg_fill, out_scores, K, V, H, g_dsp2_stop);
    } else if (H == 2048 && head_type == 8) {
        head_gather_dot_q81_kernel<8><<<grid, 256, 0, cs>>>(hw, row_bytes, x, x2_opt, ids, mask_opt, neg_fill, out_scores, K, V, H, g_dsp2_stop);
    } else {
        head_gather_dot_kernel<<<grid, 256, 0, cs>>>(head_type, hw, row_bytes, x, x2_opt, ids, mask_opt, neg_fill, out_scores, K, V, H, g_dsp2_stop);
    }
    check("dsp2_head_gather_dot");
    if (out_argmax_tok != nullptr || out_toks_slot != nullptr) {
        cand_argmax_kernel<<<1, 256, 0, cs>>>(out_scores, ids, K, out_argmax_tok, out_toks_slot, out_prob_slot,
                                              exit_meta, exit_nvalid, step);
        check("dsp2_cand_argmax");
    }
}

void dsp2_gguf_gather_row(int gguf_type, const void* table, size_t row_bytes, const int32_t* tok_ptr,
                          int V, int H, float* out_f32, void* stream) {
    gguf_gather_row_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        gguf_type, static_cast<const uint8_t*>(table), row_bytes, tok_ptr, V, H, out_f32);
    check("dsp2_gguf_gather_row");
}

void dsp2_gguf_extract_q8_0(int gguf_type, const void* table, size_t row_bytes, const int32_t* ids,
                            int n_rows, int V, int H, void* out_q8_0_blocks, void* stream) {
    gguf_extract_q8_0_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(
        gguf_type, static_cast<const uint8_t*>(table), row_bytes, ids, n_rows, V, H, static_cast<uint8_t*>(out_q8_0_blocks));
    check("dsp2_gguf_extract_q8_0");
}

void dsp2_gguf_extract_bf16(int gguf_type, const void* table, size_t row_bytes, const int32_t* ids,
                            int n_rows, int V, int H, uint16_t* out_bf16, void* stream) {
    gguf_extract_bf16_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(
        gguf_type, static_cast<const uint8_t*>(table), row_bytes, ids, n_rows, V, H, out_bf16);
    check("dsp2_gguf_extract_bf16");
}

void dsp2_qsp_softmax(const float* logits_core_6x8192, const float* logits_dyn_6x512, float beta,
                      float* p_core_6x8192, float* p_dyn_6x512, void* stream) {
    qsp_softmax_kernel<<<6, 1024, 0, (cudaStream_t) stream>>>(logits_core_6x8192, logits_dyn_6x512, beta, p_core_6x8192, p_dyn_6x512);
    check("dsp2_qsp_softmax");
}

static float dsp2_qsp_thr() {
    static const float thr = [] {
        const char* v = std::getenv("STRATA_DSP2_QSP_THR");
        return (v && v[0]) ? std::strtof(v, nullptr) : 1.0e-3f;
    }();
    return thr;
}

void dsp2_qsp_core_emb(const float* p_core_6x8192, const uint16_t* emb_core_bf16,
                       int32_t* active_cnt_6, int32_t* active_idx_6x8192, float* active_p_6x8192,
                       float* e_pred_6x2048, void* stream) {
    (void) active_cnt_6;
    (void) active_p_6x8192;
    cudaStream_t cs = (cudaStream_t) stream;
    const float thr = dsp2_qsp_thr();
    qsp_compact_core_16_kernel<<<16, 256, 0, cs>>>(p_core_6x8192, active_idx_6x8192, thr);
    check("dsp2_qsp_compact_core_16");
    qsp_core_emb_det_kernel<<<64, 256, 0, cs>>>(active_idx_6x8192, p_core_6x8192, emb_core_bf16, e_pred_6x2048);
    check("dsp2_qsp_core_emb_det");
}

void dsp2_qsp_dyn_emb_acc(int emb_type, const void* emb_table, size_t emb_row_bytes,
                          const float* p_dyn_6x512, const int32_t* dyn_ids_6x512,
                          float* e_pred_6x2048, int V, int H, void* stream) {
    const float thr = dsp2_qsp_thr();
    qsp_dyn_emb_acc_kernel<<<dim3((unsigned) (H / 256), 6), 256, 0, (cudaStream_t) stream>>>(
        emb_type, static_cast<const uint8_t*>(emb_table), emb_row_bytes, p_dyn_6x512, dyn_ids_6x512, e_pred_6x2048, V, H, thr);
    check("dsp2_qsp_dyn_emb_acc");
}

void dsp2_qsp_assemble_e7(const float* raw_e_a, const float* e_pred_6, float* e_in_7, void* stream) {
    qsp_assemble_e7_kernel<<<(7 * 2048 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(raw_e_a, e_pred_6, e_in_7);
    check("dsp2_qsp_assemble_e7");
}

void dsp2_qsp_spine7(const float* hn_shared_7x1024, const float* ctx_raw_7x512,
                     const float* en_shared_7x2048, const float* e_lat_7x512,
                     float* u_spine_7x512, const float* gate_bias_512, const float* rec_bias_512,
                     float* u_mod_7x512, float* steer_in_7x1024, bool has_uprev, void* stream,
                     void* xq_u, float* xd_u, void* xq_st, float* xd_st) {
    qsp_spine7_kernel<<<dim3(8, 7), 64, 0, (cudaStream_t) stream>>>(
        hn_shared_7x1024, ctx_raw_7x512, en_shared_7x2048, e_lat_7x512, u_spine_7x512,
        gate_bias_512, rec_bias_512, u_mod_7x512, steer_in_7x1024, has_uprev ? 1 : 0,
        static_cast<int8_t*>(xq_u), xd_u, static_cast<int8_t*>(xq_st), xd_st);
    check("dsp2_qsp_spine7");
}

void dsp2_qsp_rms_writeback(const float* h_in_7, const float* wproj_7, const float* ctx_next,
                            const float* ctx_next_gate, const int32_t* valid_prev, const float* next_in_ln,
                            float write_scale, float eps, float* h_out_7, float* hn_out_7, void* stream,
                            void* xq, float* xd) {
    qsp_rms_writeback_kernel<<<7, 256, 0, (cudaStream_t) stream>>>(
        h_in_7, wproj_7, ctx_next, ctx_next_gate, valid_prev, next_in_ln, write_scale, eps, h_out_7, hn_out_7,
        static_cast<int8_t*>(xq), xd);
    check("dsp2_qsp_rms_writeback");
}

void dsp2_vocab_topk(const float* logits_7xV, int V, int k_cand,
                     float* stage1_v, int32_t* stage1_i, int32_t* out_cand_ids_7xk, void* stream,
                     const int32_t* idmap, const int32_t* extra_ids, const int32_t* n_extra_ptr) {
    cudaStream_t cs = (cudaStream_t) stream;
    // Stage 1 keeps the K best of every tile of 256 * PER logits; stage 2 sorts them.  The first form whose stage-1
    // pool holds k_cand: the whole vocabulary takes (4 per 1024) up to k_cand 972 and (8 per 1024) beyond, as before;
    // a pruned Pass-1 head (~62K rows) takes smaller tiles.
#define DSP2_TOPK(KT, PER, N)                                                                                         \
    {                                                                                                                 \
        const int n_tiles = (V + 256 * PER - 1) / (256 * PER);                                                        \
        if (n_tiles * KT >= k_cand && n_tiles * KT <= N) {                                                            \
            vocab_topk_s1_kernel<KT, PER><<<dim3(7, (unsigned) n_tiles), 256, 0, cs>>>(logits_7xV, V, n_tiles, stage1_v, stage1_i); \
            check("dsp2_vocab_topk_s1");                                                                              \
            vocab_topk_s2_bitonic_kernel<N><<<7, 256, 0, cs>>>(stage1_v, stage1_i, n_tiles * KT, k_cand, out_cand_ids_7xk, idmap, extra_ids, n_extra_ptr); \
            check("dsp2_vocab_topk_s2");                                                                              \
            return;                                                                                                   \
        }                                                                                                             \
    }
    DSP2_TOPK(4, 4, 1024)
    DSP2_TOPK(8, 4, 2048)
    DSP2_TOPK(4, 2, 1024)
    DSP2_TOPK(8, 2, 2048)
    DSP2_TOPK(4, 1, 1024)
    DSP2_TOPK(8, 1, 2048)
#undef DSP2_TOPK
    throw std::invalid_argument("dsp2_vocab_topk: no stage-1 form holds k_cand for this vocabulary");
}

void dsp2_tail_innov_prep(const int32_t* cur_tok, int emb_type, const void* emb_w, size_t emb_rb,
                          int head_type, const void* head_w, size_t head_rb,
                          const float* eh_s, const float* u_s,
                          const float* tail_en_w, const float* tail_ln_w,
                          const float* innov_norm_w, const float* spine_norm_w,
                          float* cat_6144, float* innov_cat_2560, int V, float eps, void* stream,
                          void* xq_cat, float* xd_cat, void* xq_innov, float* xd_innov) {
    tail_innov_prep_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        cur_tok, emb_type, static_cast<const uint8_t*>(emb_w), emb_rb,
        head_type, static_cast<const uint8_t*>(head_w), head_rb,
        eh_s, u_s, tail_en_w, tail_ln_w, innov_norm_w, spine_norm_w, cat_6144, innov_cat_2560, V, eps,
        static_cast<int8_t*>(xq_cat), xd_cat, static_cast<int8_t*>(xq_innov), xd_innov, g_dsp2_stop);
    check("dsp2_tail_innov_prep");
}

void dsp2_tail_innov_finish(const float* hs, const float* in_delta, const float* tail_hn_w,
                            float* h_base_out, float* cat_6144, float eps, void* stream,
                            void* xq_cat, float* xd_cat) {
    tail_innov_finish_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        hs, in_delta, tail_hn_w, h_base_out, cat_6144, eps, static_cast<int8_t*>(xq_cat), xd_cat, g_dsp2_stop);
    check("dsp2_tail_innov_finish");
}

void dsp2_tail_add_rmsnorm(const float* a, const float* b, const float* nw,
                           float* sum_out, float* norm_out, float eps, void* stream,
                           void* xq, float* xd) {
    tail_add_rmsnorm_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        a, b, nw, sum_out, norm_out, eps, static_cast<int8_t*>(xq), xd, g_dsp2_stop);
    check("dsp2_tail_add_rmsnorm");
}

void dsp2_tail_swiglu_quant(const float* gate, const float* up, int I, void* xq, float* xd, void* stream) {
    tail_swiglu_quant_kernel<<<(unsigned) ((I / 32 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(gate, up, I, static_cast<int8_t*>(xq), xd, g_dsp2_stop);
    check("dsp2_tail_swiglu_quant");
}

void dsp2_tail_pfx7_attn(const float* q, const float* k, const float* v,
                         float* k_buf_16x7x128, float* v_buf_16x7x128,
                         float* ao_out_2048, int step_s, void* stream,
                         void* xq, float* xd) {
    tail_pfx7_attn_kernel<<<16, 128, 0, (cudaStream_t) stream>>>(
        q, k, v, k_buf_16x7x128, v_buf_16x7x128, ao_out_2048, step_s, static_cast<int8_t*>(xq), xd, g_dsp2_stop);
    check("dsp2_tail_pfx7_attn");
}

void dsp2_commit_states(const float* head_mixed, const float* tap_dev, int n_taps,
                        int aux_slot0, int bnd34_slot, int bnd38_slot,
                        int n_commit, int64_t new_seq_len, bool is_prefill_cont,
                        float* h_prev_out, float* aux_prev_out,
                        float* bnd34_out, float* bnd38_out, uint8_t* bnd_valid_out,
                        void* stream) {
    commit_states_kernel<<<6, 256, 0, (cudaStream_t) stream>>>(
        head_mixed, tap_dev, n_taps, aux_slot0, bnd34_slot, bnd38_slot,
        n_commit, new_seq_len, is_prefill_cont ? 1 : 0,
        h_prev_out, aux_prev_out, bnd34_out, bnd38_out, bnd_valid_out);
    check("dsp2_commit_states");
}

void dsp2_normalize_qsa_slots(const int32_t* raw_sel_5, int64_t layer_stride, int64_t row_stride,
                              int last_off, int k_raw, int64_t seq_len, int k_sel, int w_loc,
                              int32_t* out_slots_5, int32_t* out_cnts_5, void* stream) {
    normalize_qsa_slots_kernel<<<5, 256, 0, (cudaStream_t) stream>>>(
        raw_sel_5, layer_stride, row_stride, last_off, k_raw, seq_len, k_sel, w_loc, out_slots_5, out_cnts_5);
    check("dsp2_normalize_qsa_slots");
}


void dsp2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs), static_cast<__half*>(dpl), n_in, count);
    check("dsp2_q4_tile");
}

void dsp2_gemm_q4(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1 || ncols > 10)
        throw std::invalid_argument("dsp2_gemm_q4: unsupported shape");
    Dsp2Q4Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("dsp2_gemm_q4: n_out must be multiple of 16");
        const uint8_t* q = static_cast<const uint8_t*>(mats[i].w);
        segs.s[i] = Dsp2Q4Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * (n_in / 2)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    segs.stop = g_dsp2_stop;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    static const bool kpar_sm = [] { const char* v = std::getenv("STRATA_DSP2_KPAR"); return v != nullptr && v[0] == '1'; }();
    if (ncols == 1) {
        if (n_in == 512)   { gemm_q4_rp_kernel<4, 1, 1, 1, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1"); return; }
        if (n_in == 1024)  { gemm_q4_rp_kernel<4, 1, 2, 2, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1"); return; }
        if (n_in == 2048)  { gemm_q4_rp_kernel<4, 1, 4, 4, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1"); return; }
        if (n_in == 2560)  { gemm_q4_rp_kernel<4, 1, 5, 5, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1"); return; }
        if (n_in == 4096)  { gemm_q4_rp_kernel<4, 1, 8, 4, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1"); return; }
        if (n_in == 6144)  { gemm_q4_rp_kernel<4, 1, 12, 4, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1"); return; }
        if (n_in == 10240) { gemm_q4_rp_kpar_kernel<1, 4, 20, 5, 1><<<rows, 128, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1kp"); return; }
        if (n_in == 12288) { gemm_q4_rp_kpar_kernel<1, 6, 24, 4, 1><<<rows, 192, 0, st>>>(segs, xqp, xd, 1); check("gemm_q4_1kp"); return; }
        gemm_q4_r_kernel<1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, 1); check("gemm_q4_r1"); return;
    }
    if (ncols == 6 && n_in == 2048) {
        if (kpar_sm && rows <= 1536) { gemm_q4_rp_kpar_kernel<1, 4, 4, 1, 6><<<rows, 128, 0, st>>>(segs, xqp, xd, 6); check("gemm_q4_6kp"); return; }
        gemm_q4_rp_kernel<4, 1, 4, 2, 6><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 6); check("gemm_q4_6"); return;
    }
    if (ncols == 7) {
        if (n_in == 512)   { gemm_q4_rp_kernel<4, 1, 1, 1, 7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7"); return; }
        if (n_in == 1024)  {
            if (kpar_sm && rows <= 2048) { gemm_q4_rp_kpar_kernel<1, 2, 2, 1, 7><<<rows, 64, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7kp"); return; }
            gemm_q4_rp_kernel<4, 1, 2, 2, 7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7"); return;
        }
        if (n_in == 2048)  {
            if (kpar_sm && rows <= 1536) { gemm_q4_rp_kpar_kernel<1, 4, 4, 1, 7><<<rows, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7kp"); return; }
            static const bool pf4 = [] { const char* v = std::getenv("STRATA_DSP2_Q4PF4"); return v != nullptr && v[0] == '1'; }();
            if (pf4) { gemm_q4_rp_kernel<4, 1, 4, 4, 7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 7); }
            else     { gemm_q4_rp_kernel<4, 1, 4, 2, 7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 7); } check("gemm_q4_7"); return;
        }
        if (n_in == 4096)  {
            if (kpar_sm && rows <= 2048) { gemm_q4_rp_kpar_kernel<1, 4, 8, 2, 7><<<rows, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7kp"); return; }
            gemm_q4_rp_kernel<4, 1, 8, 2, 7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7"); return;
        }
        if (n_in == 6144)  {
            if (rows <= 2048) { gemm_q4_rp_kpar_kernel<1, 4, 12, 3, 7><<<rows, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7kp"); return; }
            gemm_q4_rp_kernel<4, 1, 12, 3, 7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 7); check("gemm_q4_7"); return;
        }
        gemm_q4_r_kernel<7><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, 7); check("gemm_q4_r7"); return;
    }
    if (ncols == 10 && n_in == 2048) {
        gemm_q4_rp_kernel<4, 1, 4, 2, 10><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, 10); check("gemm_q4_10"); return;
    }
    gemm_q4_r_kernel<10><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, ncols); check("gemm_q4_r10");
}

void dsp2_signal_seq(int32_t* d_seq, int32_t val, void* stream) {
    signal_seq_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(d_seq, val);
    check("dsp2_signal_seq");
}

void dsp2_wait_seq(int32_t* d_seq, const int32_t* d_target, void* stream) {
    wait_seq_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(d_seq, d_target);
    check("dsp2_wait_seq");
}

void dsp2_commit_verify_dev(const float* head_mixed, const float* tap_dev, int n_taps,
                            int aux_slot0, int bnd34_slot, int bnd38_slot,
                            const int32_t* raw_sel_5, int64_t qsa_layer_stride, int64_t qsa_row_stride,
                            int k_sel, int w_loc, const int32_t* d_meta_commit4,
                            float* h_prev_out, float* aux_prev_out,
                            float* bnd34_out, float* bnd38_out, uint8_t* bnd_valid_out,
                            int32_t* out_slots_5, int32_t* out_cnts_5, void* stream) {
    commit_verify_dev_kernel<<<13, 256, 0, (cudaStream_t) stream>>>(
        head_mixed, tap_dev, n_taps, aux_slot0, bnd34_slot, bnd38_slot,
        raw_sel_5, qsa_layer_stride, qsa_row_stride, k_sel, w_loc, d_meta_commit4,
        h_prev_out, aux_prev_out, bnd34_out, bnd38_out, bnd_valid_out, out_slots_5, out_cnts_5);
    check("dsp2_commit_verify_dev");
}


void dsp2_gemv_batched_q4(const void* const* w_ptrs, float* const* y_ptrs, int n_batch,
                          const void* xq, const float* xd, int n_in, int n_out, void* stream) {
    if (n_batch < 1 || n_batch > 6 || (n_in != 512 && n_in != 2048))
        throw std::invalid_argument("dsp2_gemv_batched_q4: unsupported shape");
    Dsp2BatchQ4Mats bm{};
    for (int b = 0; b < n_batch; ++b) {
        const auto* q = static_cast<const uint8_t*>(w_ptrs[b]);
        bm.q[b] = q;
        bm.d[b] = reinterpret_cast<const __half*>(q + (size_t) n_out * (n_in / 2));
        bm.y[b] = y_ptrs[b];
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n_batch);
    if (n_in == 512) {
        gemv_batched_q4_kernel<1, 1><<<grid, 128, 0, (cudaStream_t) stream>>>(bm, static_cast<const int8_t*>(xq), xd, n_out);
    } else {
        gemv_batched_q4_kernel<4, 4><<<grid, 128, 0, (cudaStream_t) stream>>>(bm, static_cast<const int8_t*>(xq), xd, n_out);
    }
    check("dsp2_gemv_batched_q4");
}

void dsp2_quant_rows_dup(const float* x, int K, int ncols, void* xq1, float* xd1,
                         void* xq2_opt, float* xd2_opt, void* stream) {
    quant_rows_dup_kernel<<<dim3((unsigned) ((K / 32 + 7) / 8), (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(
        x, K, static_cast<int8_t*>(xq1), xd1, static_cast<int8_t*>(xq2_opt), xd2_opt);
    check("dsp2_quant_rows_dup");
}

void dsp2_gguf_extract_q4_0_tiled(int gguf_type, const void* table, size_t row_bytes, const int32_t* ids_opt,
                                  int n_rows, int V, int H, void* out_q4_tiled, void* stream) {
    uint8_t* qs = static_cast<uint8_t*>(out_q4_tiled);
    __half* dpl = reinterpret_cast<__half*>(qs + (size_t) n_rows * (H / 2));
    gguf_extract_q4_0_tiled_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(
        gguf_type, static_cast<const uint8_t*>(table), row_bytes, ids_opt, n_rows, V, H, qs, dpl);
    check("dsp2_gguf_extract_q4_0_tiled");
}

void dsp2_qsp_assemble_rms_quant(const float* raw_e_a, const float* e_pred_6, const float* emb_norm,
                                 float* e_in_7_opt, float* en_7_opt, float eps,
                                 void* xq, float* xd, void* stream) {
    qsp_assemble_rms_quant_kernel<<<7, 256, 0, (cudaStream_t) stream>>>(
        raw_e_a, e_pred_6, emb_norm, e_in_7_opt, en_7_opt, eps, static_cast<int8_t*>(xq), xd);
    check("dsp2_qsp_assemble_rms_quant");
}

}  // namespace strata::kernels
