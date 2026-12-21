#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define NN_ACT ACT_SIG
#define NN_ASSERT(cond) ((cond) ? (void)0 : __builtin_trap())

extern unsigned char __heap_base;
static size_t bump_offset = 0;
void *wasm_malloc(size_t size) {
    size = (size + 7) & ~7;
    void *ptr = &__heap_base + bump_offset;
    bump_offset += size;
    return ptr;
}
#define NN_MALLOC wasm_malloc

void *memset(void *dst, int c, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    while (n--) *d++ = (unsigned char)c;
    return dst;
}
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}


__attribute__((import_module("env"), import_name("expf"))) float expf(float x);
__attribute__((import_module("env"), import_name("sinf"))) float sinf(float x);
__attribute__((import_module("env"), import_name("cosf"))) float cosf(float x);
__attribute__((import_module("env"), import_name("asinf"))) float asinf(float x);

#define RAND_MAX 0x7FFFFFFF
int rand(void) { return 0; }
int printf(const char *fmt, ...) { (void)fmt; return 0; }
int snprintf(char *buf, size_t n, const char *fmt, ...) { (void)buf; (void)n; (void)fmt; return 0; }

#define NN_IMPLEMENTATION
#include "nn.h"
#include "model_weights.h"

static size_t arch[] = { 64, 32, 16, 10 };
static NN nn;
static Region reg;
static float softmax_probs[10];

#define WASM_EXPORT(name) __attribute__((export_name(name)))

WASM_EXPORT("init")
void init(void) {
    reg = region_alloc_alloc(64 * 1024); // 64 KB is plenty for inference
    nn = nn_alloc(&reg, arch, ARRAY_LEN(arch));

    // Load trained weights baked into Wasm memory
    memcpy(nn.ws[0].elements, W0, sizeof(W0));
    memcpy(nn.bs[0].elements, B0, sizeof(B0));
    memcpy(nn.ws[1].elements, W1, sizeof(W1));
    memcpy(nn.bs[1].elements, B1, sizeof(B1));
    memcpy(nn.ws[2].elements, W2, sizeof(W2));
    memcpy(nn.bs[2].elements, B2, sizeof(B2));
}

WASM_EXPORT("get_input_ptr")  float *get_input_ptr(void) { return nn.as[0].elements; }
WASM_EXPORT("get_act_ptr")    float *get_act_ptr(size_t l) { return nn.as[l].elements; }
WASM_EXPORT("get_weight_ptr") float *get_weight_ptr(size_t l) { return nn.ws[l].elements; }
WASM_EXPORT("get_probs_ptr")  float *get_probs_ptr(void) { return softmax_probs; }
WASM_EXPORT("get_loss_ptr")   const float *get_loss_ptr(void) { return LOSS_HISTORY; }
WASM_EXPORT("get_replay_ptr") const float *get_replay_ptr(void) { return REPLAY_W2; }
WASM_EXPORT("get_epochs")     int get_epochs(void) { return MODEL_EPOCHS; }

WASM_EXPORT("predict")
int predict(void) {
    nn_forward(nn);

    // Compute Softmax over output layer for calibrated confidence bars
    float max_val = ROW_AT(NN_OUTPUT(nn), 0);
    for (int i = 1; i < 10; ++i) {
        float v = ROW_AT(NN_OUTPUT(nn), i);
        if (v > max_val) max_val = v;
    }
    float sum = 0.0f;
    for (int i = 0; i < 10; ++i) {
        softmax_probs[i] = expf((ROW_AT(NN_OUTPUT(nn), i) - max_val) * 6.0f);
        sum += softmax_probs[i];
    }
    int best = 0;
    for (int i = 0; i < 10; ++i) {
        softmax_probs[i] /= sum;
        if (softmax_probs[i] > softmax_probs[best]) best = i;
    }
    return best;
}


// clang --target=wasm32 -O3 -nostdlib -I./wasm_stubs `
//   "-Wl,--no-entry" `
//   "-Wl,--allow-undefined" `
//   "-Wl,--initial-memory=262144" `
//   -o infer.wasm infer_wasm.c
