#include "ggml-quants.h"
#include "ggml-common.h"
#include "ggml-impl.h"

#include <assert.h>
#include <math.h>
#include <string.h>

static const float CENTROIDS_2BIT[4] = {
    -0.133462f, -0.039994f, 0.039994f, 0.133462f
};

static const float CENTROIDS_3BIT[8] = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f,
     0.021460f,  0.065717f,  0.117832f,  0.190685f,
};

static const float CENTROIDS_4BIT[16] = {
    -0.241556f, -0.182907f, -0.143047f, -0.111065f,
    -0.083317f, -0.058069f, -0.034311f, -0.011353f,
     0.011353f,  0.034311f,  0.058069f,  0.083317f,
     0.111065f,  0.143047f,  0.182907f,  0.241556f,
};

static const float MIDPOINTS_2BIT[3] = {
    -0.086728f, 0.0f, 0.086728f,
};

static const float MIDPOINTS_3BIT[7] = {
    -0.154259f, -0.091775f, -0.043589f, 0.0f, 0.043589f, 0.091775f, 0.154259f,
};

static const float MIDPOINTS_4BIT[15] = {
    -0.212232f, -0.162977f, -0.127056f, -0.097191f, -0.070693f,
    -0.046190f, -0.022832f, 0.000000f, 0.022832f, 0.046190f,
     0.070693f, 0.097191f, 0.127056f, 0.162977f, 0.212232f,
};

static inline uint8_t nearest_centroid_2bit(float val) {
    if (val < MIDPOINTS_2BIT[0]) return 0;
    if (val < MIDPOINTS_2BIT[1]) return 1;
    if (val < MIDPOINTS_2BIT[2]) return 2;
    return 3;
}

static inline uint8_t nearest_centroid_3bit(float val) {
    if (val < MIDPOINTS_3BIT[0]) return 0;
    if (val < MIDPOINTS_3BIT[1]) return 1;
    if (val < MIDPOINTS_3BIT[2]) return 2;
    if (val < MIDPOINTS_3BIT[3]) return 3;
    if (val < MIDPOINTS_3BIT[4]) return 4;
    if (val < MIDPOINTS_3BIT[5]) return 5;
    if (val < MIDPOINTS_3BIT[6]) return 6;
    return 7;
}

static inline uint8_t nearest_centroid_4bit(float val) {
    if (val < MIDPOINTS_4BIT[7]) {
        if (val < MIDPOINTS_4BIT[3]) {
            if (val < MIDPOINTS_4BIT[1]) {
                return val < MIDPOINTS_4BIT[0] ? 0 : 1;
            }
            return val < MIDPOINTS_4BIT[2] ? 2 : 3;
        }
        if (val < MIDPOINTS_4BIT[5]) {
            return val < MIDPOINTS_4BIT[4] ? 4 : 5;
        }
        return val < MIDPOINTS_4BIT[6] ? 6 : 7;
    }

    if (val < MIDPOINTS_4BIT[11]) {
        if (val < MIDPOINTS_4BIT[9]) {
            return val < MIDPOINTS_4BIT[8] ? 8 : 9;
        }
        return val < MIDPOINTS_4BIT[10] ? 10 : 11;
    }

    if (val < MIDPOINTS_4BIT[13]) {
        return val < MIDPOINTS_4BIT[12] ? 12 : 13;
    }

    return val < MIDPOINTS_4BIT[14] ? 14 : 15;
}

void quantize_row_turbo2_0_ref(const float * GGML_RESTRICT x, block_turbo2_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO2_GROUP == 0);

    const int ng = k / QK_TURBO2_GROUP;
    const int blocks_per_group = QK_TURBO2_GROUP / QK_TURBO2;

    for (int g = 0; g < ng; ++g) {
        const float * src = x + g * QK_TURBO2_GROUP;
        float norm_sq = 0.0f;
        float normalized[QK_TURBO2_GROUP];

        for (int i = 0; i < QK_TURBO2_GROUP; ++i) {
            norm_sq += src[i] * src[i];
        }

        const float norm = sqrtf(norm_sq);
        const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
        for (int i = 0; i < QK_TURBO2_GROUP; ++i) {
            normalized[i] = src[i] * inv_norm;
        }

        float recon_norm_sq = 0.0f;

        for (int b = 0; b < blocks_per_group; ++b) {
            block_turbo2_0 * blk = &y[g * blocks_per_group + b];
            memset(blk->qs, 0, sizeof(blk->qs));

            for (int j = 0; j < QK_TURBO2; ++j) {
                const uint8_t idx = nearest_centroid_2bit(normalized[b * QK_TURBO2 + j]);
                blk->qs[j / 4] |= idx << ((j % 4) * 2);
                recon_norm_sq += CENTROIDS_2BIT[idx] * CENTROIDS_2BIT[idx];
            }
        }

        const float recon_norm = sqrtf(recon_norm_sq);
        const float corrected_norm = recon_norm > 1e-10f ? norm / recon_norm : norm;

        for (int b = 0; b < blocks_per_group; ++b) {
            y[g * blocks_per_group + b].norm = GGML_FP32_TO_FP16(corrected_norm);
        }
    }
}

void dequantize_row_turbo2_0(const block_turbo2_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO2 == 0);
    const int nb = k / QK_TURBO2;

    for (int block = 0; block < nb; ++block) {
        const float norm = GGML_FP16_TO_FP32(x[block].norm);
        for (int j = 0; j < QK_TURBO2; ++j) {
            const uint8_t idx = (x[block].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
            y[block * QK_TURBO2 + j] = CENTROIDS_2BIT[idx] * norm;
        }
    }
}

size_t quantize_turbo2_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_TURBO2_GROUP == 0);

    const size_t row_size = (n_per_row / QK_TURBO2) * sizeof(block_turbo2_0);
    for (int64_t row = 0; row < nrows; ++row) {
        quantize_row_turbo2_0_ref(src + row * n_per_row, (block_turbo2_0 *) ((char *) dst + row * row_size), n_per_row);
    }
    return nrows * row_size;
}

void quantize_row_turbo3_0_ref(const float * GGML_RESTRICT x, block_turbo3_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO3_GROUP == 0);

    const int ng = k / QK_TURBO3_GROUP;
    const int blocks_per_group = QK_TURBO3_GROUP / QK_TURBO3;

    for (int g = 0; g < ng; ++g) {
        const float * src = x + g * QK_TURBO3_GROUP;
        float norm_sq = 0.0f;
        float normalized[QK_TURBO3_GROUP];

        for (int i = 0; i < QK_TURBO3_GROUP; ++i) {
            norm_sq += src[i] * src[i];
        }

        const float norm = sqrtf(norm_sq);
        const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
        for (int i = 0; i < QK_TURBO3_GROUP; ++i) {
            normalized[i] = src[i] * inv_norm;
        }

        float recon_norm_sq = 0.0f;

        for (int b = 0; b < blocks_per_group; ++b) {
            block_turbo3_0 * blk = &y[g * blocks_per_group + b];
            memset(blk->qs, 0, sizeof(blk->qs));
            memset(blk->signs, 0, sizeof(blk->signs));

            for (int j = 0; j < QK_TURBO3; ++j) {
                const uint8_t idx = nearest_centroid_3bit(normalized[b * QK_TURBO3 + j]);
                blk->qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
                if (idx & 0x4) {
                    blk->signs[j / 8] |= 1u << (j % 8);
                }
                recon_norm_sq += CENTROIDS_3BIT[idx] * CENTROIDS_3BIT[idx];
            }
        }

        const float recon_norm = sqrtf(recon_norm_sq);
        const float corrected_norm = recon_norm > 1e-10f ? norm / recon_norm : norm;

        for (int b = 0; b < blocks_per_group; ++b) {
            y[g * blocks_per_group + b].norm = GGML_FP32_TO_FP16(corrected_norm);
        }
    }
}

void dequantize_row_turbo3_0(const block_turbo3_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO3 == 0);
    const int nb = k / QK_TURBO3;

    for (int block = 0; block < nb; ++block) {
        const float norm = GGML_FP16_TO_FP32(x[block].norm);
        for (int j = 0; j < QK_TURBO3; ++j) {
            const uint8_t low2 = (x[block].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
            const uint8_t hi1  = (x[block].signs[j / 8] >> (j % 8)) & 0x1;
            y[block * QK_TURBO3 + j] = CENTROIDS_3BIT[low2 | (hi1 << 2)] * norm;
        }
    }
}

size_t quantize_turbo3_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_TURBO3_GROUP == 0);

    const size_t row_size = (n_per_row / QK_TURBO3) * sizeof(block_turbo3_0);
    for (int64_t row = 0; row < nrows; ++row) {
        quantize_row_turbo3_0_ref(src + row * n_per_row, (block_turbo3_0 *) ((char *) dst + row * row_size), n_per_row);
    }
    return nrows * row_size;
}

void quantize_row_turbo4_0_ref(const float * GGML_RESTRICT x, block_turbo4_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO4 == 0);
    const int nb = k / QK_TURBO4;

    for (int block = 0; block < nb; ++block) {
        const float * src = x + block * QK_TURBO4;
        float norm_sq = 0.0f;
        float normalized[QK_TURBO4];

        for (int i = 0; i < QK_TURBO4; ++i) {
            norm_sq += src[i] * src[i];
        }

        const float norm = sqrtf(norm_sq);
        const float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
        for (int i = 0; i < QK_TURBO4; ++i) {
            normalized[i] = src[i] * inv_norm;
        }

        float recon_norm_sq = 0.0f;
        for (int i = 0; i < QK_TURBO4; i += 2) {
            const uint8_t idx0 = nearest_centroid_4bit(normalized[i + 0]);
            const uint8_t idx1 = nearest_centroid_4bit(normalized[i + 1]);
            y[block].qs[i / 2] = (idx1 << 4) | idx0;
            recon_norm_sq += CENTROIDS_4BIT[idx0] * CENTROIDS_4BIT[idx0];
            recon_norm_sq += CENTROIDS_4BIT[idx1] * CENTROIDS_4BIT[idx1];
        }

        const float recon_norm = sqrtf(recon_norm_sq);
        y[block].norm = GGML_FP32_TO_FP16(recon_norm > 1e-10f ? norm / recon_norm : norm);
    }
}

void dequantize_row_turbo4_0(const block_turbo4_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO4 == 0);
    const int nb = k / QK_TURBO4;

    for (int block = 0; block < nb; ++block) {
        const float norm = GGML_FP16_TO_FP32(x[block].norm);
        for (int j = 0; j < QK_TURBO4; ++j) {
            const uint8_t idx = (j & 1) ? (x[block].qs[j / 2] >> 4) : (x[block].qs[j / 2] & 0xF);
            y[block * QK_TURBO4 + j] = CENTROIDS_4BIT[idx] * norm;
        }
    }
}

size_t quantize_turbo4_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_TURBO4 == 0);

    const size_t row_size = (n_per_row / QK_TURBO4) * sizeof(block_turbo4_0);
    for (int64_t row = 0; row < nrows; ++row) {
        quantize_row_turbo4_0_ref(src + row * n_per_row, (block_turbo4_0 *) ((char *) dst + row * row_size), n_per_row);
    }
    return nrows * row_size;
}
