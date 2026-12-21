#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>

#define NN_ACT ACT_SIG
#define NN_IMPLEMENTATION
#include "nn.h"

#define EPOCHS 40
#define IN_SIZE 64
#define H1_SIZE 32
#define H2_SIZE 16
#define OUT_SIZE 10

uint32_t read_be32(FILE *f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "Unexpected EOF\n"); exit(1); }
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

void dump_array(FILE *f, const char *name, const float *data, size_t len) {
    fprintf(f, "static const float %s[%zu] = {\n    ", name, len);
    for (size_t i = 0; i < len; ++i) {
        fprintf(f, "%.6ff,%s", data[i], (i + 1) % 8 == 0 ? "\n    " : " ");
    }
    fprintf(f, "\n};\n\n");
}

// Crops bounding box of 28x28 digit and bilinearly resamples to 8x8
void downsample_28_to_8(const uint8_t img[28 * 28], float out[64]) {
    int min_r = 28, max_r = -1, min_c = 28, max_c = -1;
    for (int r = 0; r < 28; ++r) {
        for (int c = 0; c < 28; ++c) {
            if (img[r * 28 + c] > 20) {
                if (r < min_r) min_r = r;
                if (r > max_r) max_r = r;
                if (c < min_c) min_c = c;
                if (c > max_c) max_c = c;
            }
        }
    }

    if (max_r < min_r) {
        for (int i = 0; i < 64; ++i) out[i] = 0.0f;
        return;
    }

    // Pad bounding box slightly into a square
    int h = max_r - min_r + 1;
    int w = max_c - min_c + 1;
    int side = (h > w ? h : w) + 2;
    float center_r = (min_r + max_r) * 0.5f;
    float center_c = (min_c + max_c) * 0.5f;
    float start_r = center_r - side * 0.5f;
    float start_c = center_c - side * 0.5f;

    // Supersample 4x4 subpixels per 8x8 output cell
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float sum = 0.0f;
            for (int sr = 0; sr < 4; ++sr) {
                for (int sc = 0; sc < 4; ++sc) {
                    int yr = (int)(start_r + ((r + (sr + 0.5f) / 4.0f) / 8.0f) * side);
                    int xc = (int)(start_c + ((c + (sc + 0.5f) / 4.0f) / 8.0f) * side);
                    if (yr >= 0 && yr < 28 && xc >= 0 && xc < 28) {
                        sum += img[yr * 28 + xc] / 255.0f;
                    }
                }
            }
            out[r * 8 + c] = sum / 16.0f;
        }
    }
}

Mat load_mnist_idx(Region *reg, const char *img_path, const char *lbl_path) {
    FILE *fi = fopen(img_path, "rb");
    FILE *fl = fopen(lbl_path, "rb");
    if (!fi || !fl) {
        fprintf(stderr, "Error opening %s or %s\n", img_path, lbl_path);
        exit(1);
    }

    uint32_t magic_i = read_be32(fi);
    uint32_t count_i = read_be32(fi);
    uint32_t rows    = read_be32(fi);
    uint32_t cols    = read_be32(fi);

    uint32_t magic_l = read_be32(fl);
    uint32_t count_l = read_be32(fl);

    if (magic_i != 2051 || magic_l != 2049 || count_i != count_l || rows != 28 || cols != 28) {
        fprintf(stderr, "Invalid MNIST IDX headers!\n");
        exit(1);
    }

    Mat t = mat_alloc(reg, count_i, IN_SIZE + OUT_SIZE);
    mat_fill(t, 0.0f);

    uint8_t buf[28 * 28];
    float down[64];
    for (uint32_t i = 0; i < count_i; ++i) {
        uint8_t label = 0;
        if (fread(buf, 1, 28 * 28, fi) != 28 * 28 || fread(&label, 1, 1, fl) != 1) {
            fprintf(stderr, "Unexpected EOF at sample %u\n", i);
            exit(1);
        }
        downsample_28_to_8(buf, down);
        for (int j = 0; j < IN_SIZE; ++j) {
            MAT_AT(t, i, j) = down[j];
        }
        if (label < OUT_SIZE) {
            MAT_AT(t, i, IN_SIZE + label) = 1.0f;
        }
    }

    fclose(fi);
    fclose(fl);
    printf("Loaded %u MNIST samples from %s\n", count_i, img_path);
    return t;
}

float eval_accuracy(NN nn, Mat test) {
    size_t correct = 0;
    for (size_t i = 0; i < test.rows; ++i) {
        Row row = mat_row(test, i);
        Row x = row_slice(row, 0, IN_SIZE);
        Row y = row_slice(row, IN_SIZE, OUT_SIZE);

        row_copy(NN_INPUT(nn), x);
        nn_forward(nn);

        size_t pred = 0, actual = 0;
        for (size_t j = 1; j < OUT_SIZE; ++j) {
            if (ROW_AT(NN_OUTPUT(nn), j) > ROW_AT(NN_OUTPUT(nn), pred)) pred = j;
            if (ROW_AT(y, j) > ROW_AT(y, actual)) actual = j;
        }
        if (pred == actual) correct++;
    }
    return (float)correct / (float)test.rows * 100.0f;
}

int main(void) {
    srand((unsigned)time(NULL));
    // 60,000 + 10,000 rows * 74 floats * 4 bytes = ~20.7 MB -> allocate 32 MB
    Region main_reg = region_alloc_alloc(32 * 1024 * 1024);
    Region temp_reg = region_alloc_alloc(4 * 1024 * 1024);

    size_t arch[] = { IN_SIZE, H1_SIZE, H2_SIZE, OUT_SIZE };
    NN nn = nn_alloc(&main_reg, arch, ARRAY_LEN(arch));
    nn_rand(nn, -0.5f, 0.5f);

    Mat train = load_mnist_idx(&main_reg, "data/train-images.idx3-ubyte", "data/train-labels.idx1-ubyte");
    Mat test  = load_mnist_idx(&main_reg, "data/t10k-images.idx3-ubyte",  "data/t10k-labels.idx1-ubyte");

    float loss_history[EPOCHS] = {0};
    float replay_out_weights[EPOCHS][H2_SIZE * OUT_SIZE];

    Batch batch = {0};
    for (int ep = 0; ep < EPOCHS; ++ep) {
        mat_shuffle_rows(train);
        batch = (Batch){0};
        while (!batch.finished) {
            region_reset(&temp_reg);
            batch_process(&temp_reg, &batch, 32, nn, train, 0.5f);
        }
        loss_history[ep] = batch.cost;
        memcpy(replay_out_weights[ep], nn.ws[2].elements, sizeof(float) * H2_SIZE * OUT_SIZE);

        if ((ep + 1) % 5 == 0 || ep == 0) {
            printf("Epoch %2d/%d | Loss: %.6f | Test Acc: %.2f%%\n",
                   ep + 1, EPOCHS, batch.cost, eval_accuracy(nn, test));
        }
    }

    FILE *out = fopen("model_weights.h", "w");
    fprintf(out, "#pragma once\n\n");
    fprintf(out, "#define MODEL_EPOCHS %d\n\n", EPOCHS);

    dump_array(out, "W0", nn.ws[0].elements, IN_SIZE * H1_SIZE);
    dump_array(out, "B0", nn.bs[0].elements, H1_SIZE);
    dump_array(out, "W1", nn.ws[1].elements, H1_SIZE * H2_SIZE);
    dump_array(out, "B1", nn.bs[1].elements, H2_SIZE);
    dump_array(out, "W2", nn.ws[2].elements, H2_SIZE * OUT_SIZE);
    dump_array(out, "B2", nn.bs[2].elements, OUT_SIZE);

    dump_array(out, "LOSS_HISTORY", loss_history, EPOCHS);
    dump_array(out, "REPLAY_W2", &replay_out_weights[0][0], EPOCHS * H2_SIZE * OUT_SIZE);
    fclose(out);

    printf("Saved model_weights.h (Final Test Accuracy: %.2f%%)\n", eval_accuracy(nn, test));
    return 0;
}
