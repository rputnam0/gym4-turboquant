#pragma once

#include "common.cuh"

static __constant__ float d_turbo_centroids_2bit[4] = {
    -0.133462f, -0.039994f, 0.039994f, 0.133462f
};

static __constant__ float d_turbo_centroids_3bit[8] = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f,
     0.021460f,  0.065717f,  0.117832f,  0.190685f
};

static __constant__ float d_turbo_centroids_4bit[16] = {
    -0.241556f, -0.182907f, -0.143047f, -0.111065f,
    -0.083317f, -0.058069f, -0.034311f, -0.011353f,
     0.011353f,  0.034311f,  0.058069f,  0.083317f,
     0.111065f,  0.143047f,  0.182907f,  0.241556f,
};

static __constant__ float d_turbo_mid_2bit[3] = {
    -0.086728f, 0.0f, 0.086728f
};

static __constant__ float d_turbo_mid_3bit[7] = {
    -0.154259f, -0.091775f, -0.043589f, 0.0f, 0.043589f, 0.091775f, 0.154259f
};

static __constant__ float d_turbo_mid_4bit[15] = {
    -0.212232f, -0.162977f, -0.127056f, -0.097191f, -0.070693f,
    -0.046190f, -0.022832f, 0.000000f, 0.022832f, 0.046190f,
     0.070693f, 0.097191f, 0.127056f, 0.162977f, 0.212232f,
};

static __device__ __forceinline__ uint8_t turbo_find_nearest_2bit(float val) {
    if (val < d_turbo_mid_2bit[0]) return 0;
    if (val < d_turbo_mid_2bit[1]) return 1;
    if (val < d_turbo_mid_2bit[2]) return 2;
    return 3;
}

static __device__ __forceinline__ uint8_t turbo_find_nearest_3bit(float val) {
    if (val < d_turbo_mid_3bit[0]) return 0;
    if (val < d_turbo_mid_3bit[1]) return 1;
    if (val < d_turbo_mid_3bit[2]) return 2;
    if (val < d_turbo_mid_3bit[3]) return 3;
    if (val < d_turbo_mid_3bit[4]) return 4;
    if (val < d_turbo_mid_3bit[5]) return 5;
    if (val < d_turbo_mid_3bit[6]) return 6;
    return 7;
}

static __device__ __forceinline__ uint8_t turbo_find_nearest_4bit(float val) {
    if (val < d_turbo_mid_4bit[7]) {
        if (val < d_turbo_mid_4bit[3]) {
            if (val < d_turbo_mid_4bit[1]) {
                return val < d_turbo_mid_4bit[0] ? 0 : 1;
            }
            return val < d_turbo_mid_4bit[2] ? 2 : 3;
        }
        if (val < d_turbo_mid_4bit[5]) {
            return val < d_turbo_mid_4bit[4] ? 4 : 5;
        }
        return val < d_turbo_mid_4bit[6] ? 6 : 7;
    }

    if (val < d_turbo_mid_4bit[11]) {
        if (val < d_turbo_mid_4bit[9]) {
            return val < d_turbo_mid_4bit[8] ? 8 : 9;
        }
        return val < d_turbo_mid_4bit[10] ? 10 : 11;
    }

    if (val < d_turbo_mid_4bit[13]) {
        return val < d_turbo_mid_4bit[12] ? 12 : 13;
    }

    return val < d_turbo_mid_4bit[14] ? 14 : 15;
}

static __device__ __forceinline__ void dequantize_turbo2_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo2_0 * x = (const block_turbo2_0 *) vx;
    const float norm = __half2float(x[ib].norm);
    {
        const int j = iqs;
        const uint8_t idx = (x[ib].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
        v.x = d_turbo_centroids_2bit[idx] * norm;
    }
    {
        const int j = iqs + 16;
        const uint8_t idx = (x[ib].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
        v.y = d_turbo_centroids_2bit[idx] * norm;
    }
}

static __device__ __forceinline__ void dequantize_turbo3_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo3_0 * x = (const block_turbo3_0 *) vx;
    const float norm = __half2float(x[ib].norm);
    {
        const int j = iqs;
        const uint8_t low2 = (x[ib].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
        const uint8_t hi1  = (x[ib].signs[j / 8] >> (j % 8)) & 0x1;
        v.x = d_turbo_centroids_3bit[low2 | (hi1 << 2)] * norm;
    }
    {
        const int j = iqs + 16;
        const uint8_t low2 = (x[ib].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
        const uint8_t hi1  = (x[ib].signs[j / 8] >> (j % 8)) & 0x1;
        v.y = d_turbo_centroids_3bit[low2 | (hi1 << 2)] * norm;
    }
}

static __device__ __forceinline__ void dequantize_turbo4_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo4_0 * x = (const block_turbo4_0 *) vx;
    const float norm = __half2float(x[ib].norm);
    {
        const int j = iqs;
        const uint8_t idx = (j & 1) ? (x[ib].qs[j / 2] >> 4) : (x[ib].qs[j / 2] & 0xF);
        v.x = d_turbo_centroids_4bit[idx] * norm;
    }
    {
        const int j = iqs + 64;
        const uint8_t idx = (j & 1) ? (x[ib].qs[j / 2] >> 4) : (x[ib].qs[j / 2] & 0xF);
        v.y = d_turbo_centroids_4bit[idx] * norm;
    }
}

static __device__ __forceinline__ void quantize_f32_turbo4_0_block(const float * src, block_turbo4_0 * dst) {
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO4; ++j) {
        norm_sq += src[j] * src[j];
    }

    const float norm = sqrtf(norm_sq);
    const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    float recon_norm_sq = 0.0f;

    for (int j = 0; j < QK_TURBO4; j += 2) {
        const uint8_t idx0 = turbo_find_nearest_4bit(src[j + 0] * inv_norm);
        const uint8_t idx1 = turbo_find_nearest_4bit(src[j + 1] * inv_norm);
        dst->qs[j / 2] = (idx1 << 4) | idx0;
        recon_norm_sq += d_turbo_centroids_4bit[idx0] * d_turbo_centroids_4bit[idx0];
        recon_norm_sq += d_turbo_centroids_4bit[idx1] * d_turbo_centroids_4bit[idx1];
    }

    const float recon_norm = sqrtf(recon_norm_sq);
    dst->norm = __float2half(recon_norm > 1e-10f ? norm / recon_norm : norm);
}

template<typename idx_t>
static __global__ void k_set_rows_turbo2(
        const float * __restrict__ src0, const idx_t * __restrict__ src1,
        block_turbo2_0 * __restrict__ dst, const int64_t ne_total_groups,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const uint3 ne00_fd, const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= ne_total_groups) {
        return;
    }

    const int64_t i_base = i * QK_TURBO2_GROUP;
    uint32_t tmp = (uint32_t) i_base;
    uint2 div_mod;

    div_mod = fast_div_modulo(tmp, ne00_fd); const int64_t i00 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne01_fd); const int64_t i01 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne02_fd); const int64_t i02 = div_mod.y; const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t dst_row = *(src1 + i01 * s10 + i11 * s11 + i12 * s12);

    const float * grp_src = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    block_turbo2_0 * dst_row_ptr = (block_turbo2_0 *) ((char *) dst + dst_row * s1 + i02 * s2 + i03 * s3);
    const int grp_idx = i00 / QK_TURBO2_GROUP;
    const int blocks_per_group = QK_TURBO2_GROUP / QK_TURBO2;

    float x[QK_TURBO2_GROUP];
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO2_GROUP; ++j) {
        x[j] = grp_src[j];
        norm_sq += x[j] * x[j];
    }

    const float norm = sqrtf(norm_sq);
    const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    for (int j = 0; j < QK_TURBO2_GROUP; ++j) {
        x[j] *= inv_norm;
    }

    float recon_norm_sq = 0.0f;
    for (int b = 0; b < blocks_per_group; ++b) {
        block_turbo2_0 & blk = dst_row_ptr[grp_idx * blocks_per_group + b];
        for (int j = 0; j < QK_TURBO2 / 4; ++j) {
            blk.qs[j] = 0;
        }
        for (int j = 0; j < QK_TURBO2; ++j) {
            const uint8_t idx = turbo_find_nearest_2bit(x[b * QK_TURBO2 + j]);
            blk.qs[j / 4] |= idx << ((j % 4) * 2);
            recon_norm_sq += d_turbo_centroids_2bit[idx] * d_turbo_centroids_2bit[idx];
        }
    }

    const float recon_norm = sqrtf(recon_norm_sq);
    const float corrected_norm = recon_norm > 1e-10f ? norm / recon_norm : norm;
    for (int b = 0; b < blocks_per_group; ++b) {
        dst_row_ptr[grp_idx * blocks_per_group + b].norm = __float2half(corrected_norm);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

static __device__ __forceinline__ void quantize_f32_turbo2_0_block(const float * src, block_turbo2_0 * dst) {
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO2; ++j) {
        norm_sq += src[j] * src[j];
    }

    const float norm = sqrtf(norm_sq);
    const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    float recon_norm_sq = 0.0f;

    for (int j = 0; j < QK_TURBO2 / 4; ++j) {
        dst->qs[j] = 0;
    }

    for (int j = 0; j < QK_TURBO2; ++j) {
        const uint8_t idx = turbo_find_nearest_2bit(src[j] * inv_norm);
        dst->qs[j / 4] |= idx << ((j % 4) * 2);
        recon_norm_sq += d_turbo_centroids_2bit[idx] * d_turbo_centroids_2bit[idx];
    }

    const float recon_norm = sqrtf(recon_norm_sq);
    dst->norm = __float2half(recon_norm > 1e-10f ? norm / recon_norm : norm);
}

template<typename idx_t>
static __global__ void k_set_rows_turbo3(
        const float * __restrict__ src0, const idx_t * __restrict__ src1,
        block_turbo3_0 * __restrict__ dst, const int64_t ne_total_groups,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const uint3 ne00_fd, const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= ne_total_groups) {
        return;
    }

    const int64_t i_base = i * QK_TURBO3_GROUP;
    uint32_t tmp = (uint32_t) i_base;
    uint2 div_mod;

    div_mod = fast_div_modulo(tmp, ne00_fd); const int64_t i00 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne01_fd); const int64_t i01 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne02_fd); const int64_t i02 = div_mod.y; const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t dst_row = *(src1 + i01 * s10 + i11 * s11 + i12 * s12);

    const float * grp_src = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    block_turbo3_0 * dst_row_ptr = (block_turbo3_0 *) ((char *) dst + dst_row * s1 + i02 * s2 + i03 * s3);
    const int grp_idx = i00 / QK_TURBO3_GROUP;
    const int blocks_per_group = QK_TURBO3_GROUP / QK_TURBO3;

    float x[QK_TURBO3_GROUP];
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO3_GROUP; ++j) {
        x[j] = grp_src[j];
        norm_sq += x[j] * x[j];
    }

    const float norm = sqrtf(norm_sq);
    const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    for (int j = 0; j < QK_TURBO3_GROUP; ++j) {
        x[j] *= inv_norm;
    }

    float recon_norm_sq = 0.0f;
    for (int b = 0; b < blocks_per_group; ++b) {
        block_turbo3_0 & blk = dst_row_ptr[grp_idx * blocks_per_group + b];
        for (int j = 0; j < QK_TURBO3 / 4; ++j) {
            blk.qs[j] = 0;
        }
        for (int j = 0; j < QK_TURBO3 / 8; ++j) {
            blk.signs[j] = 0;
        }
        for (int j = 0; j < QK_TURBO3; ++j) {
            const uint8_t idx = turbo_find_nearest_3bit(x[b * QK_TURBO3 + j]);
            blk.qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
            if (idx & 0x4) {
                blk.signs[j / 8] |= 1u << (j % 8);
            }
            recon_norm_sq += d_turbo_centroids_3bit[idx] * d_turbo_centroids_3bit[idx];
        }
    }

    const float recon_norm = sqrtf(recon_norm_sq);
    const float corrected_norm = recon_norm > 1e-10f ? norm / recon_norm : norm;
    for (int b = 0; b < blocks_per_group; ++b) {
        dst_row_ptr[grp_idx * blocks_per_group + b].norm = __float2half(corrected_norm);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

static __device__ __forceinline__ void quantize_f32_turbo3_0_block(const float * src, block_turbo3_0 * dst) {
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO3; ++j) {
        norm_sq += src[j] * src[j];
    }

    const float norm = sqrtf(norm_sq);
    const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    float recon_norm_sq = 0.0f;

    for (int j = 0; j < QK_TURBO3 / 4; ++j) {
        dst->qs[j] = 0;
    }
    for (int j = 0; j < QK_TURBO3 / 8; ++j) {
        dst->signs[j] = 0;
    }

    for (int j = 0; j < QK_TURBO3; ++j) {
        const uint8_t idx = turbo_find_nearest_3bit(src[j] * inv_norm);
        dst->qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
        if (idx & 0x4) {
            dst->signs[j / 8] |= 1u << (j % 8);
        }
        recon_norm_sq += d_turbo_centroids_3bit[idx] * d_turbo_centroids_3bit[idx];
    }

    const float recon_norm = sqrtf(recon_norm_sq);
    dst->norm = __float2half(recon_norm > 1e-10f ? norm / recon_norm : norm);
}
