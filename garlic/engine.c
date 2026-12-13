// Relay GPU suffix, derived from Garlic LLM ce3c1497, GPLv3.
// One process owns one fixed partition. No text, batching, speculative or speech paths.
#define GARLIC_4B 1
#include "assets.h"
static unsigned first_layer;

// Qwen3 / Qwen3.5 inference on the PS4 GPU from a native app (the same command packets as pc/gpu.py).
//
// One block of Garlic memory (CPU write-combined, GPU read/write) holds everything the GPU touches. Each run builds
// a command buffer: Sony's default state, then for every token ~400 compute dispatches (embed, per layer: norm,
// q/k/v, q/k norm + RoPE + cache, attention, o, add, norm, gate/up, SiLU x up, down, add; final norm, logits,
// sample), each followed by CS_PARTIAL_FLUSH and an ACQUIRE_MEM that drops stale L1 / scalar cache lines; then an
// end-of-pipe event writes a label the CPU polls. Kernels come from assets/kernels.bin (shaders/qwen3.cl or,
// for Qwen3.5, shaders/qwen35.cl, whose DeltaNet layers replace attention by conv + delta rule).

#include "engine.h"

#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <orbis/GnmDriver.h>
#include <orbis/libkernel.h>

#define SH_START_X 0x204
#define SH_NUM_THREAD_X 0x207
#define SH_PGM_LO 0x20C
#define SH_PGM_RSRC1 0x212
#define SH_RESOURCE_LIMITS 0x215
#define SH_STATIC_THREAD_MGMT_SE0 0x216
#define SH_STATIC_THREAD_MGMT_SE2 0x219
#define SH_TMPRING_SIZE 0x218

int sceKernelIsNeoMode(void);
#define SH_USER_DATA_0 0x240
#define EV_CS_PARTIAL_FLUSH (7 | (4 << 8))
#define EV_BOTTOM_OF_PIPE_TS (0x28 | (5 << 8))
#define EV_CACHE_FLUSH_AND_INV_TS (0x14 | (5 << 8))
#define COHER_TCL1_KCACHE ((1u << 22) | (1u << 27))
// The GPU's L2 is write-back and does not see the CPU's writes: invalidate it (writing back dirty lines) when a
// submission starts, so kernel arguments, staged rows and the like that the CPU just rewrote at the same addresses are
// fetched fresh, and write it back before the end-of-pipe label, so the CPU reads the GPU's last results.
// (CP_COHER_CNTL TC_ACTION_ENA; on the end-of-pipe event, Gnm's kCacheActionWriteBackAndInvalidateL1andL2 = 0x38 << 12.)
#define COHER_L2_TCL1_KCACHE ((1u << 22) | (1u << 23) | (1u << 27))
#define EOP_WB_INV_L1_L2 (0x38u << 12)
#define LABEL_DONE 0x600DF00Du
#define NO_TOKEN 0xFFFFFFFFu
#define DCB_BYTES (4u << 20)
#define KARGS_BYTES (4u << 20)
#define STEPS_PER_SUBMIT 40
#define PF_ROWS 32              // prompt tokens per batch (shaders/prefill.h; at most STEPS_PER_SUBMIT staging rows)
#define ALIGN_2MB (2ull << 20)
#define ATT_BLOCK 64            // ATT_BLOCK in shaders/attn.h (MAX_SEQ comes from model.idx)
#define ROW_CACHE 4096          // embedding rows kept in memory (power of two)
#define SWAR_SPLIT_ROWS 12416   // split-K (partial sums) only for matrices up to this many rows

void say(const char* fmt, ...);   // main.c
static int gpu_selftest(Engine* e);   // (after begin)

static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
    char line[200];
    snprintf(line, sizeof(line), "[ps4ai] error: %s\n", e->error);
    sceKernelDebugOutText(0, line);
}


static uint64_t gpu_alloc(Engine* e, uint64_t size) {
    uint64_t off = (e->next + 255) & ~255ull;
    if (off + size > e->mem_size) return 0;
    e->next = off + size;
    return (uint64_t)(uintptr_t)(e->mem + off);
}

int eng_margin_mb = 64;

static int reserve_garlic(Engine* e) {
    // as much of the app's direct memory as is still free (the framebuffers took theirs), 32 MiB at a time
    // (the first size that works, less eng_margin_mb left for the system dialogs: 64 MiB, or 32 when main.c took
    // 32 of them for the screen copies, which leaves the same block for the model). Cap at 4608 MiB so on PS4 Pro
    // in Neo mode the extra 512 MiB of RAM stays free for flexible memory (Parakeet ASR, Python, network).
    uint64_t top = (sceKernelGetDirectMemorySize() >> 20) & ~31ull;
    uint64_t cap = first_layer<25 ? 2624 - 64 * first_layer : 1024;
    if (top > cap) top = cap;
    for (uint64_t m = top; m >= 1024; m -= 32) {
        uint64_t size = m << 20;
        off_t off = 0;
        void* addr = NULL;
        if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, ALIGN_2MB, 3 /* WC Garlic */, &off))
            continue;
        if (sceKernelMapDirectMemory(&addr, size, 0x33 /* CPU + GPU read/write */, 0, off, ALIGN_2MB)) {
            sceKernelReleaseDirectMemory(off, size);
            continue;
        }
        sceKernelMunmap(addr, size);   // found the largest block; take it again with a 64 MiB margin
        sceKernelReleaseDirectMemory(off, size);
        if(m < cap) return -1;
        size -= (uint64_t)eng_margin_mb << 20;
        if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, ALIGN_2MB, 3, &off)) return -1;
        if (sceKernelMapDirectMemory(&addr, size, 0x33, 0, off, ALIGN_2MB)) return -1;
        e->mem = addr;
        e->mem_size = size;
        return 0;
    }
    return -1;
}

static const GpuKernel* kernel(Engine* e, const char* name) {
    for (int i = 0; i < e->nk; i++)
        if (!strcmp(e->k[i].name, name)) return &e->k[i];
    fail(e, "kernel %s missing from kernels.bin", name);
    return NULL;
}


static int load_kernels(Engine* e) {
    const uint8_t* d = relay_kernels;
    uint32_t n, text_size;
    memcpy(&n, d + 4, 4);
    memcpy(&text_size, d + 8, 4);
    uint64_t text = gpu_alloc(e, text_size);
    memcpy((void*)(uintptr_t)text, d + 12 + n * 52, text_size);
    e->nk = 0;
    for (uint32_t i = 0; i < n && i < sizeof(e->k) / sizeof(e->k[0]); i++) {
        const uint8_t* r = d + 12 + i * 52;
        GpuKernel* k = &e->k[e->nk++];
        memcpy(k->name, r, 32);
        k->name[31] = 0;
        uint32_t entry;
        memcpy(&entry, r + 32, 4);
        memcpy(&k->rsrc1, r + 36, 4);
        memcpy(&k->rsrc2, r + 40, 4);
        memcpy(&k->user_sgprs, r + 44, 4);
        memcpy(&k->kernarg_sgpr, r + 48, 4);
        k->addr = text + entry;
    }
    int q4i = e->t[0].fmt == 3 || e->t[0].fmt == 4;   // the embedding's format tells the layout of the file
    e->k_embed = kernel(e, q4i ? "embed_q4i" : "embed_q4");
    if (q4i) {
        e->k_bsum = kernel(e, "block_sums");
        e->k_mvi = kernel(e, "matvec_q4i");
        e->k_mvi8 = kernel(e, "matvec_q4i8");
        if (!e->k_bsum || !e->k_mvi || !e->k_mvi8) return -1;
    }
    e->k_copy = kernel(e, "copy_f32");   // (all models: "Pensar" copies the DeltaNet state with it)
    if (e->swar) {   // q4s weights: the SWAR kernels of shaders/spec.h
        static const char* var[5] = {"w4", "w8", "w16", "w8_s2", "w8_s4"};
        e->k_qx8 = kernel(e, "quant_x8");
        e->k_sumsplit = kernel(e, "sum_split");
        if (!e->k_qx8 || !e->k_sumsplit) return -1;
        for (int n = 0; n < 4; n++)
            for (int v = 0; v < 5; v++) {
                char nm[32];
                snprintf(nm, sizeof(nm), "swar_mv%d_%s", n + 1, var[v]);
                if (!(e->k_swar[n][v] = kernel(e, nm))) return -1;
                snprintf(nm, sizeof(nm), "swar3_mv%d_%s", n + 1, var[v]);
                e->k_swar3[n][v] = kernel(e, nm);   // (q3s: only needed if the model has such matrices)
            }
        e->error[0] = 0;
    }
    if (e->cpu_embed) {
        e->k_mv3 = kernel(e, "matvec_q3i");
        e->k_mv38 = kernel(e, "matvec_q3i8");
        if (!e->k_mv3 || !e->k_mv38 || !e->k_copy) return -1;
    }
    e->k_rmsnorm = kernel(e, "rmsnorm");
    e->k_qk = kernel(e, "qk_rope_cache");
    e->k_attn = kernel(e, "attn_part");
    e->k_attn_comb = kernel(e, "attn_combine");
    e->k_silu = kernel(e, "silu_mul");
    e->k_add = kernel(e, "add");
    e->k_mv = kernel(e, "matvec_q4");
    e->k_sample = kernel(e, "sample");
    if (e->qwen35) {
        e->k_sig = kernel(e, "mul_sigmoid");
        e->k_conv = kernel(e, "conv_silu");
        e->k_delta = kernel(e, "delta_step");
        if (!e->k_sig || !e->k_conv || !e->k_delta) return -1;
    }

    e->pf=0; e->tq=0;
    if(!e->k_sig || !e->k_conv || !e->k_delta) return -1;
    return e->k_embed && e->k_rmsnorm && e->k_qk && e->k_attn && e->k_attn_comb && e->k_silu && e->k_add && e->k_mv && e->k_sample ? 0 : -1;
}

static int load_index(Engine* e) {
    const uint8_t *d=relay_index;
    e->qwen35 = !memcmp(d, "PMQ5", 4);
    uint32_t v[10];
    memcpy(v, d + 4, 40);
    e->n_layers = v[0], e->hidden = v[1], e->inter = v[2], e->n_heads = v[3], e->n_kv = v[4];
    e->head_dim = v[5], e->vocab = v[6], e->max_seq = v[7], e->eos = v[8], e->eos2 = v[9];
    memcpy(&e->eps, d + 44, 4);
    memcpy(&e->rope_theta, d + 48, 4);
    memcpy(e->weights_path, d + 52, 128);
    e->weights_path[128] = 0;
    memcpy(&e->weights_size, d + 180, 8);
    memcpy(&e->n_tensors, d + 188, 4);
    uint32_t rec0 = 192, vocab_map = 0;
    if (e->qwen35) {   // "<8I" after the header: n_kh, n_vh, dk, dv, rope_dim, full_mask, im_start, 0
        uint32_t x[8];
        memcpy(x, d + 192, 32);
        e->n_kh = x[0], e->n_vh = x[1], e->dk = x[2], e->dv = x[3], e->rope_dim = x[4], e->full_mask = x[5];
        e->im_start = x[6];
        e->has_head = x[7] & 1;
        e->cpu_embed = (x[7] >> 1) & 1;
        vocab_map = (x[7] >> 2) & 1;   // lm_head trimmed, an "ids" record (row -> token id) after it
        rec0 = 224;
    } else {
        e->rope_dim = e->head_dim;
        e->full_mask = 0xFFFFFFFFu;
        e->im_start = 151644;
    }
    e->im_end = e->eos;
    e->layer_base = calloc(e->n_layers, sizeof(uint32_t));

    if(!e->layer_base) return -1;
    for (uint32_t i = 0, b = 2; i < e->n_layers; i++) {   // full attention 8 tensors per layer, DeltaNet 10
        e->layer_base[i] = b;
        b += (e->full_mask >> i & 1) ? 8 : 10;
    }
    e->t = calloc(e->n_tensors, sizeof(Tensor));

    if(!e->t) return -1;
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const uint8_t* r = d + rec0 + i * 36;   // "<QQIIQI" records (pc/export_chat.py)
        memcpy(&e->t[i].off, r, 8);
        memcpy(&e->t[i].size, r + 8, 8);
        memcpy(&e->t[i].rows, r + 16, 4);
        memcpy(&e->t[i].cols, r + 20, 4);
        memcpy(&e->t[i].scales, r + 24, 8);
        memcpy(&e->t[i].fmt, r + 32, 4);
        if (e->t[i].fmt == 6 || e->t[i].fmt == 8) e->swar = 1;   // q4s / q3s matrices: SWAR products (spec.h)
    }

    // Keep tied output head and final norm. Excise complete prefix records, including padding.
    uint32_t cut=e->layer_base[first_layer];
    uint64_t removed=e->t[cut].off-e->t[2].off;
    for(uint32_t j=2;j<cut;j++) memset(&e->t[j],0,sizeof(Tensor));
    for(uint32_t j=cut;j<e->n_tensors;j++) e->t[j].off-=removed;
    e->weights_size-=removed;
    e->head_idx = e->has_head ? e->n_tensors - 1 - vocab_map : 0;
    if (vocab_map && (e->t[e->n_tensors - 1].fmt != 7 || e->t[e->n_tensors - 1].rows != e->vocab)) {
        fail(e, "model.idx: the ids record does not match the vocabulary");
        return -1;
    }
    return 0;
}
// TurboQuant 4-bit KV cache (shaders/attn_tq.h): the 16 Lloyd-Max levels for the coordinates of a rotated head of
// 256, the 15 boundaries between them, 0, then the 8 words of random sign bits; as float bit patterns, from
// pc/turboquant.py (python -c "import turboquant as t; print(t.c_table())")
#define TQ_TABLE \
    0xc02d6e45u, 0xc0039f58u, 0xbfce1f1du, 0xbfa0262eu, 0xbf705f2du, 0xbf2790a4u, 0xbec60879u, 0xbe030d12u, \
    0x3e030d12u, 0x3ec60879u, 0x3f2790a4u, 0x3f705f2du, 0x3fa0262eu, 0x3fce1f1du, 0x40039f58u, 0x402d6e45u, \
    0xc01886ceu, 0xbfeaaee6u, 0xbfb722a6u, 0xbf8c2ae2u, 0xbf4bf7e8u, 0xbf054a70u, 0xbe83c781u, 0x00000000u, \
    0x3e83c781u, 0x3f054a70u, 0x3f4bf7e8u, 0x3f8c2ae2u, 0x3fb722a6u, 0x3feaaee6u, 0x401886ceu, 0x00000000u, \
    0x76452f77u, 0x1d5aee0du, 0xda3d646du, 0x05d4b13du, 0x9642207cu, 0x5d203182u, 0x0d2a2a6du, 0xb4a5b633u


static int init_shard(Engine *e, unsigned cut) {
    if(cut>31) return -1;
    first_layer=cut;
    memset(e, 0, sizeof(*e));
    e->tsc_freq = sceKernelGetTscFrequency();
    e->neo = sceKernelIsNeoMode() == 1;
    e->pf_rows = e->neo ? 64 : PF_ROWS;

    if(load_index(e)) return -1;
    if (reserve_garlic(e)) {
        fail(e, "could not reserve GPU memory");
        return -1;
    }
    char line[200];
    snprintf(line, sizeof(line), "[ps4ai] %u MiB of GPU memory at %p; model %u layers, hidden %u, vocab %u\n",
             (unsigned)(e->mem_size >> 20), e->mem, e->n_layers, e->hidden, e->vocab);
    sceKernelDebugOutText(0, line);

    e->dcb = (uint32_t*)(uintptr_t)gpu_alloc(e, DCB_BYTES);
    e->dcb_cap = DCB_BYTES / 4;
    e->kargs = (uint8_t*)(uintptr_t)gpu_alloc(e, KARGS_BYTES);
    e->kargs_cap = KARGS_BYTES;
    e->label = (volatile uint32_t*)(uintptr_t)gpu_alloc(e, 256);
    e->stamps = (volatile uint64_t*)(uintptr_t)gpu_alloc(e, 256);

    if(!e->stamps || load_kernels(e)) return -1;
    uint32_t* init = (uint32_t*)(uintptr_t)gpu_alloc(e, 1024);
    sceGnmDrawInitDefaultHardwareState350(init, 256);
    memcpy(e->init_state, init, sizeof(e->init_state));
    if (gpu_selftest(e)) return -1;   // before reading gigabytes of weights: does this console's GPU do the right thing?

    if (e->tq && (e->head_dim != 256 || e->max_seq != 8192)) e->tq = 0;   // the kernels' shape (qwen35.cl MAX_SEQ)
    // TurboQuant with a kernels.bin whose attn_tq.h takes the split argument: 16K of context, positions 8192.. in
    // kv_hi (while it is not lent to S3Gen)
    if (e->tq && e->tq16) e->max_seq = 2 * 8192;
    // RoPE table: [max_seq][rope_dim] = cos of the first half, then sin (RoPE on the first rope_dim dims of a head)
    uint32_t half = e->rope_dim / 2;
    e->rope = gpu_alloc(e, (uint64_t)e->max_seq * e->rope_dim * 4);
    float* rope = (float*)(uintptr_t)e->rope;
    for (uint32_t p = 0; p < e->max_seq; p++)
        for (uint32_t i = 0; i < half; i++) {
            double ang = p * pow((double)e->rope_theta, -2.0 * i / e->rope_dim);
            rope[(uint64_t)p * e->rope_dim + i] = (float)cos(ang);
            rope[(uint64_t)p * e->rope_dim + half + i] = (float)sin(ang);
        }

    if (e->head_dim != (e->qwen35 ? 256u : 128u) || e->n_heads / e->n_kv > 4 || e->max_seq % ATT_BLOCK) {
        fail(e, "model shape not supported by the kernels (max_seq %u, head_dim %u)", e->max_seq, e->head_dim);
        return -1;
    }
    // per layer: fp16 KV cache, k transposed [n_kv][head_dim][max_seq], v [max_seq][n_kv][head_dim] (shaders/attn.h);
    // or, for a Gated DeltaNet layer, the conv state [conv_n][3] and the delta-rule state [n_vh][dk][dv] (fp32)
    e->layer_cache = (uint64_t)e->max_seq * e->n_kv * e->head_dim * 2;
    e->conv_n = 2ull * e->n_kh * e->dk + (uint64_t)e->n_vh * e->dv;
    e->state_bytes = (uint64_t)e->n_vh * e->dk * e->dv * 4;
    e->kc = calloc(e->n_layers, sizeof(uint64_t));
    e->vc = calloc(e->n_layers, sizeof(uint64_t));

    if(!e->kc || !e->vc) return -1;
    e->ctx_limit = e->max_seq;
    e->lend_ctx = e->max_seq / 2;
    if (e->qwen35 && e->tq) {
        // TurboQuant (shaders/attn_tq.h), per full layer and block of 8192 positions: k = 4-bit words
        // [n_kv][head_dim / 8][8192] + scales [n_kv][8192]; v = 4-bit codes [8192][n_kv][head_dim / 2 bytes] +
        // scales [8192][n_kv]. Positions 0..8191 of all the layers in one block (66 MiB). kv_hi is a block of its own,
        // the size of the second halves without TurboQuant (S3Gen's weights in voice mode). With 16K (max_seq 16384)
        // positions 8192.. of each layer are in kv_hi at the same offset (tq_split bytes from the first block):
        // lending it shortens the context to 8192 (lend_ctx); with 8K, lending it leaves the context whole.
        static const uint32_t tab[40] = {TQ_TABLE};
        uint64_t kb = (uint64_t)e->n_kv * 8192 * (e->head_dim / 2 + 4), n_full = 0;
        for (uint32_t i = first_layer; i < e->n_layers; i++) n_full += e->full_mask >> i & 1;
        uint64_t all = gpu_alloc(e, n_full * 2 * kb);
        e->kv_split = n_full * (4096ull * e->n_kv * e->head_dim * 2 + 4096ull * e->n_kv * (e->head_dim + 4));
        e->kv_hi = e->kv_split ? gpu_alloc(e, e->kv_split) : 0;
        e->lend_ctx = e->max_seq;
        if (e->max_seq > 8192) {
            if (all && e->kv_hi && e->kv_split >= n_full * 2 * kb) {
                e->tq_split = e->kv_hi - all;
                e->lend_ctx = 8192;
            } else {
                e->max_seq = 8192;   // (cannot happen: the block is 96.5 MiB, the second 8K takes 66)
            }
        }
        e->ctx_limit = e->max_seq;
        e->tq_tab = gpu_alloc(e, 256);
        if (e->tq_tab) memcpy((void*)(uintptr_t)e->tq_tab, tab, sizeof(tab));
        for (uint32_t i = first_layer, j = 0; all && e->tq_tab && i < e->n_layers; i++) {
            if (e->full_mask >> i & 1) {
                e->kc[i] = all + j * 2 * kb;
                e->vc[i] = e->kc[i] + kb;
                j++;
            } else {
                e->kc[i] = gpu_alloc(e, e->conv_n * 12);
                e->vc[i] = gpu_alloc(e, e->state_bytes);
            }
        }
        char line[160];
        snprintf(line, sizeof(line), "[ps4ai] TurboQuant KV cache: %u MiB for 8192 positions (+%u MiB lendable; "
                 "context %u, %u while lent)\n", (unsigned)(n_full * 2 * kb >> 20), (unsigned)(e->kv_split >> 20),
                 e->max_seq, e->lend_ctx);
        sceKernelDebugOutText(0, line);
    } else if (e->qwen35) {
        // values in int8 + a float scale per (position, kv head) (V_INT8 in shaders/qwen35.cl); each full layer's
        // k and v in two halves of max_seq / 2 positions (ATTN_SPLIT): the first halves of all the layers in one
        // block, the second halves in the next, kv_split bytes further
        uint64_t khalf = e->layer_cache / 2, vhalf = (uint64_t)e->max_seq / 2 * e->n_kv * (e->head_dim + 4), n_full = 0;
        for (uint32_t i = first_layer; i < e->n_layers; i++) n_full += e->full_mask >> i & 1;
        e->kv_split = n_full * (khalf + vhalf);
        uint64_t lo = gpu_alloc(e, e->kv_split);
        e->kv_hi = gpu_alloc(e, e->kv_split);
        if (lo && e->kv_hi && e->kv_hi != lo + e->kv_split) e->kv_hi = 0;   // (gpu_alloc rounds to 256 bytes)
        for (uint32_t i = first_layer, j = 0; lo && e->kv_hi && i < e->n_layers; i++) {
            if (e->full_mask >> i & 1) {
                e->kc[i] = lo + j * (khalf + vhalf);
                e->vc[i] = e->kc[i] + khalf;
                j++;
            } else {
                e->kc[i] = gpu_alloc(e, e->conv_n * 12);
                e->vc[i] = gpu_alloc(e, e->state_bytes);
            }
        }
    } else {
        for (uint32_t i = first_layer; i < e->n_layers; i++) {
            int full = e->full_mask >> i & 1;
            e->kc[i] = gpu_alloc(e, full ? e->layer_cache : e->conv_n * 12);
            e->vc[i] = gpu_alloc(e, full ? e->layer_cache : e->state_bytes);
        }
    }
    for (uint32_t i = first_layer; i < e->n_layers; i++)
        if (!e->kc[i] || !e->vc[i]) {
            fail(e, "caches do not fit in %u MiB", (unsigned)(e->mem_size >> 20));
            return -1;
        }
    e->x = gpu_alloc(e, e->hidden * 4);
    e->xn = gpu_alloc(e, e->hidden * 4);
    e->attn = gpu_alloc(e, (uint64_t)(e->n_heads * e->head_dim > e->n_vh * e->dv ? e->n_heads * e->head_dim
                                                                                  : e->n_vh * e->dv) * 4);
    // (the TurboQuant kernels of a kernels.bin with the batched prompt always lay it out for 16K, 256 blocks)
    uint32_t part_seq = e->max_seq;
    if (e->tq16 && part_seq < 16384) part_seq = 16384;
    e->attn_part = gpu_alloc(e, (uint64_t)e->n_heads * (part_seq / ATT_BLOCK) * (e->head_dim + 2) * 4);
    e->hmlp = gpu_alloc(e, e->inter * 4);
    e->bsum = gpu_alloc(e, (uint64_t)(e->inter > e->hidden ? e->inter : e->hidden) / 32 * 4 + 4096);
    uint32_t stage_rows = STEPS_PER_SUBMIT;
    if (e->pf && e->cpu_embed)
        stage_rows = 2 * e->pf_rows > STEPS_PER_SUBMIT ? 2 * e->pf_rows : STEPS_PER_SUBMIT;   // two batches of the prompt
    e->staging = gpu_alloc(e, (uint64_t)stage_rows * e->hidden * 4);
    // q | k | v (| output gate, Qwen3.5); the DeltaNet input projection: q | k | v | z | b | a
    e->qkv = gpu_alloc(e, (uint64_t)(e->n_heads + 2 * e->n_kv + (e->qwen35 ? e->n_heads : 0)) * e->head_dim * 4);
    e->lin = gpu_alloc(e, (e->conv_n + (uint64_t)e->n_vh * e->dv + 2 * e->n_vh + 64) * 4);
    e->o = gpu_alloc(e, e->hidden * 4);
    e->gu = gpu_alloc(e, 2 * e->inter * 4);
    e->down = gpu_alloc(e, e->hidden * 4);
    e->logits = gpu_alloc(e, (uint64_t)(e->head_idx ? e->t[e->head_idx].rows : e->vocab) * 4);
    e->last = gpu_alloc(e, 256);
    e->history = gpu_alloc(e, 4096 * 4);
    e->model = gpu_alloc(e, e->weights_size);
    if (!e->model || !e->history || !e->logits || !e->last) {
        fail(e, "model does not fit in %u MiB", (unsigned)(e->mem_size >> 20));
        return -1;
    }

    engine_reset(e);
    return 0;
}
void engine_reset(Engine* e) {
    for (uint32_t i = first_layer; i < e->n_layers; i++)
        if (!(e->full_mask >> i & 1)) {
            memset((void*)(uintptr_t)e->kc[i], 0, e->conv_n * 12);
            memset((void*)(uintptr_t)e->vc[i], 0, e->state_bytes);
        }
    __asm__ volatile("sfence" ::: "memory");
#ifdef GARLIC_SPEC
    spec_reset(e);
#endif
}

// ---- command buffer ----------------------------------------------------------------------------------------------

static void put(Engine* e, uint32_t w) {
    if (e->ndw < e->dcb_cap) e->dcb[e->ndw] = w;
    e->ndw++;
}

static void pkt3(Engine* e, uint32_t op, int n, int compute) {
    put(e, (3u << 30) | ((uint32_t)(n - 1) << 16) | (op << 8) | (compute ? 2 : 0));
}

static void set_sh(Engine* e, uint32_t reg, int n, const uint32_t* v) {
    pkt3(e, 0x76, n + 1, 0);
    put(e, reg);
    for (int i = 0; i < n; i++) put(e, v[i]);
}

static void set_sh1(Engine* e, uint32_t reg, uint32_t a) { set_sh(e, reg, 1, &a); }

// ACQUIRE_MEM over all memory: the cache actions in cntl (CP_COHER_CNTL), waiting for them to finish.
static void acquire(Engine* e, uint32_t cntl) {
    pkt3(e, 0x58, 6, 0);
    put(e, cntl);
    put(e, 0xFFFFFFFF);
    put(e, 0);
    put(e, 0);
    put(e, 0);
    put(e, 0x0A);
}

static void eop(Engine* e, uint32_t event, uint64_t addr, uint32_t data_sel, uint32_t value) {
    pkt3(e, 0x47, 5, 0);
    put(e, event);
    put(e, (uint32_t)addr);
    put(e, (uint32_t)((addr >> 32) & 0xFFFF) | (data_sel << 29));
    put(e, value);
    put(e, 0);
}

// Kernel arguments as the compiler lays out the C struct: 'p' pointer (8 bytes), 'u' uint, 'f' float.
static uint64_t args_v(Engine* e, const char* spec, ...) {
    uint32_t off = (e->kargs_used + 63) & ~63u;
    uint8_t* p = e->kargs + off;
    uint32_t pos = 0;
    va_list ap;
    va_start(ap, spec);
    for (const char* s = spec; *s; s++) {
        if (*s == 'p') {
            pos = (pos + 7) & ~7u;
            uint64_t v = va_arg(ap, uint64_t);
            memcpy(p + pos, &v, 8);
            pos += 8;
        } else if (*s == 'u') {
            uint32_t v = va_arg(ap, uint32_t);
            memcpy(p + pos, &v, 4);
            pos += 4;
        } else {
            float v = (float)va_arg(ap, double);
            memcpy(p + pos, &v, 4);
            pos += 4;
        }
    }
    va_end(ap);
    e->kargs_used = off + pos;
    return (uint64_t)(uintptr_t)p;
}

// args(e, "spec", values...): the spec must name every value passed, checked when compiling. A spec with one letter
// too many would make va_arg read stack garbage into a kernel's arguments.
#define NARGS_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, N, ...) N
#define NARGS(...) NARGS_(__VA_ARGS__, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#define args(e, spec, ...) \
    (sizeof(char[sizeof(spec) - 1 == NARGS(__VA_ARGS__) ? 1 : -1]) ? args_v(e, spec, __VA_ARGS__) : 0)

static void dispatch(Engine* e, const GpuKernel* k, uint64_t kargs, uint32_t groups, uint32_t threads) {
    uint32_t pgm[2] = {(uint32_t)(k->addr >> 8), (uint32_t)((k->addr >> 40) & 0xFF)};
    uint32_t rsrc[2] = {k->rsrc1, k->rsrc2};
    uint32_t nthr[3] = {threads, 1, 1};
    uint32_t user[6] = {0, 0, 0, 0, (uint32_t)kargs, (uint32_t)(kargs >> 32)};
    set_sh(e, SH_PGM_LO, 2, pgm);
    set_sh(e, SH_PGM_RSRC1, 2, rsrc);
    set_sh(e, SH_NUM_THREAD_X, 3, nthr);
    set_sh(e, SH_USER_DATA_0, (int)k->user_sgprs, user);
    pkt3(e, 0x15, 4, 1);   // DISPATCH_DIRECT
    put(e, groups);
    put(e, 1);
    put(e, 1);
    put(e, 1);
    pkt3(e, 0x46, 1, 0);   // EVENT_WRITE CS_PARTIAL_FLUSH: wait for the dispatch to finish...
    put(e, EV_CS_PARTIAL_FLUSH);
    acquire(e, COHER_TCL1_KCACHE);   // ...and drop stale L1 / scalar cache lines before the next one
}

static uint64_t W(Engine* e, uint32_t idx) { return (uint64_t)(uintptr_t)e->model + e->t[idx].off; }

// ---- SWAR products on q4s weights (shaders/spec.h) ----------------------------------------------------------------
// Y[t] (+)= W X[t] for n rows of X (row-major, cols floats each) into Y rows of t->rows: the activations go to int8
// per block of 32 once (quant_x8), then the weights are read once per group of up to 4 rows (swar_mv<n>), with the
// variant swar_tune found fastest for this shape and count (split-K ones add their parts with sum_split).
// gate (0 = none): a GPU word; when it is not 0 the kernels do nothing (the draft chain after it stopped).
static const uint32_t swar_waves[5] = {4, 8, 16, 8, 8}, swar_split[5] = {1, 1, 1, 2, 4};

int swar_fixed = -1;   // (tests: >= 0 forces one variant for every shape and token count, so n tokens sum like 1)

static int swar_variant(Engine* e, const Tensor* t, uint32_t n) {
    if (swar_fixed >= 0) return swar_fixed;
    for (int i = 0; i < e->swar_n; i++)
        if (e->swar_tab[i].rows == t->rows && e->swar_tab[i].cols == t->cols && e->swar_tab[i].fmt == t->fmt)
            return e->swar_tab[i].v[n - 1];
    return t->rows >= 16384 ? 0 : 1;   // (before swar_tune: w4 for tall matrices, else w8)
}

static void swar_chunk(Engine* e, const Tensor* t, uint64_t w, int v, uint32_t c, uint32_t t0, uint64_t Y,
                       uint32_t acc, uint64_t gate) {
    uint32_t nb = t->cols / 32, S = swar_split[v];
    if (S > 1 && t->rows > e->yp_rows) S = 1, v = 1;
    uint64_t y = Y + (uint64_t)t0 * t->rows * 4;
    dispatch(e, (t->fmt == 8 ? e->k_swar3 : e->k_swar)[c - 1][v],
             args(e, "ppppppuuup", w, w + t->scales, e->x8 + (uint64_t)t0 * t->cols * 4, e->dx8 + (uint64_t)t0 * nb * 4,
                  e->init8 + (uint64_t)t0 * nb * 4, S > 1 ? e->yp : y, t->cols, t->rows, acc, gate),
             t->rows / 128 * S, 64 * swar_waves[v]);
    if (S > 1)
        dispatch(e, e->k_sumsplit, args(e, "ppuuup", e->yp, y, c * t->rows, S, acc, gate), (c * t->rows + 255) / 256, 256);
}

static void swar_mm(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint64_t gate) {
    const Tensor* t = &e->t[idx];
    uint64_t w = W(e, idx);
    uint32_t nb = t->cols / 32;
    dispatch(e, e->k_qx8, args(e, "ppppup", X, e->x8, e->dx8, e->init8, n * nb, gate), (n * nb + 255) / 256, 256);
    for (uint32_t t0 = 0; t0 < n; t0 += 4) {
        uint32_t c = n - t0 < 4 ? n - t0 : 4;
        swar_chunk(e, t, w, swar_variant(e, t, c), c, t0, Y, acc, gate);
    }
}

static void matvec(Engine* e, uint32_t idx, uint64_t x, uint64_t y) {
    const Tensor* t = &e->t[idx];
    uint64_t w = W(e, idx);
    if (t->fmt == 6 || t->fmt == 8) {
        swar_mm(e, idx, x, y, 1, 0, 0);
        return;
    }
    if (t->fmt == 3 || t->fmt == 5) {   // q4i / q3i: block sums of x, then one lane per row (4 waves per tile
        uint32_t waves = t->rows < 4096 || t->cols < 4096 ? 8 : 4;   // of 64 rows, 8 for small matrices)
        const GpuKernel* k = t->fmt == 5 ? (waves == 8 ? e->k_mv38 : e->k_mv3) : (waves == 8 ? e->k_mvi8 : e->k_mvi);
        dispatch(e, e->k_bsum, args(e, "ppu", x, e->bsum, t->cols), (t->cols / 32 + 255) / 256, 256);
        dispatch(e, k, args(e, "pppppu", w, w + t->scales, x, e->bsum, y, t->cols), t->rows / 64, 64 * waves);
        return;
    }
    dispatch(e, e->k_mv, args(e, "ppppu", w, w + t->scales, x, y, t->cols), t->rows / 4, 64);
}


// At cut zero the reference receives token IDs. Otherwise x already holds a complete residual.
static void shard_step(Engine* e,uint32_t pos,uint32_t forced,int project_output) {
    if(first_layer==0) {
        uint64_t emb = W(e, 0);
        dispatch(e, e->k_embed, args(e, "pppupu", emb, emb + e->t[0].scales, e->last, forced, e->x, e->hidden),
                 1, 256);
    }
    for (uint32_t i = first_layer; i < e->n_layers; i++) {
        // full attention: attn_norm, mlp_norm, q_norm, k_norm, wqkv, wo, wgu, wdown
        // Gated DeltaNet:  attn_norm, mlp_norm, w_in, conv, A, dt_bias, gnorm, wout, wgu, wdown
        uint32_t b = e->layer_base[i];
        int full = e->full_mask >> i & 1;
        uint32_t mlp = b + (full ? 6 : 8);
        uint64_t kc = e->kc[i], vc = e->vc[i];
        dispatch(e, e->k_rmsnorm, args(e, "pppuf", e->x, W(e, b), e->xn, e->hidden, (double)e->eps), 1, 256);
        if (!full) {
            uint32_t vd = e->n_vh * e->dv;
            matvec(e, b + 2, e->xn, e->lin);
            dispatch(e, e->k_conv, args(e, "pppu", e->lin, W(e, b + 3), kc, (uint32_t)e->conv_n),
                     (uint32_t)(e->conv_n + 255) / 256, 256);
            dispatch(e, e->k_delta,
                     args(e, "ppppppuuf", e->lin, W(e, b + 4), W(e, b + 5), vc, W(e, b + 6), e->attn, e->n_kh,
                          e->n_vh, (double)e->eps),
                     e->n_vh, 256);
            matvec(e, b + 7, e->attn, e->o);
            (void)vd;
            goto mlp_block;
        }
        matvec(e, b + 4, e->xn, e->qkv);
        // attention in blocks of 64 positions (one group per block and kv head), then merge the blocks
        uint32_t blocks = pos / ATT_BLOCK + 1;
        double sc = 1.0 / sqrt((double)e->head_dim);
        if (e->tq) {   // TurboQuant cache: q rotated, k and v in 4 bits; the merge (always) rotates the output back
            // (tq_split: where positions 8192.. are; an older kernels.bin ignores the last argument)
            dispatch(e, e->k_qk_tq,
                     args(e, "pppppppuuufp", e->qkv, W(e, b + 2), W(e, b + 3), e->rope, kc, vc, e->tq_tab, pos,
                          e->n_heads, e->n_kv, (double)e->eps, e->tq_split),
                     e->n_heads + 2 * e->n_kv, 64);
            dispatch(e, e->k_attn_tq,
                     args(e, "pppppuuufp", e->qkv, kc, vc, e->attn_part, e->tq_tab, pos, e->n_heads, e->n_kv, sc,
                          e->tq_split),
                     blocks * e->n_kv, 256);
            dispatch(e, e->k_comb_tq, args(e, "pppuu", e->attn_part, e->attn, e->tq_tab, e->n_heads, blocks),
                     e->n_heads, 256);
        } else {
            // (Qwen3.5: one more argument, where the second half of the cache is)
            dispatch(e, e->k_qk,
                     e->qwen35 ? args(e, "ppppppuuufp", e->qkv, W(e, b + 2), W(e, b + 3), e->rope, kc, vc, pos,
                                      e->n_heads, e->n_kv, (double)e->eps, e->kv_split)
                               : args(e, "ppppppuuuf", e->qkv, W(e, b + 2), W(e, b + 3), e->rope, kc, vc, pos,
                                      e->n_heads, e->n_kv, (double)e->eps),
                     e->n_heads + 2 * e->n_kv, 64);
            // a context of one block is finished by attn_part itself
            dispatch(e, e->k_attn,
                     e->qwen35 ? args(e, "pppppuuufp", e->qkv, kc, vc, e->attn_part, e->attn, pos, e->n_heads, e->n_kv,
                                      sc, e->kv_split)
                               : args(e, "pppppuuuf", e->qkv, kc, vc, e->attn_part, e->attn, pos, e->n_heads, e->n_kv,
                                      sc),
                     blocks * e->n_kv, 256);
            if (blocks > 1)
                dispatch(e, e->k_attn_comb, args(e, "ppuu", e->attn_part, e->attn, e->n_heads, blocks), e->n_heads,
                         e->head_dim);
        }
        if (e->qwen35) {   // output gate: attn *= sigmoid(gate), the gate rows follow q, k, v in the projection
            uint32_t n = e->n_heads * e->head_dim;
            uint64_t gate = e->qkv + (uint64_t)(e->n_heads + 2 * e->n_kv) * e->head_dim * 4;
            dispatch(e, e->k_sig, args(e, "ppu", e->attn, gate, n), (n + 255) / 256, 256);
        }
        matvec(e, b + 5, e->attn, e->o);
    mlp_block:
        dispatch(e, e->k_add, args(e, "ppu", e->x, e->o, e->hidden), e->hidden / 256, 256);
        dispatch(e, e->k_rmsnorm, args(e, "pppuf", e->x, W(e, b + 1), e->xn, e->hidden, (double)e->eps), 1, 256);
        matvec(e, mlp, e->xn, e->gu);
        dispatch(e, e->k_silu, args(e, "ppu", e->gu, e->hmlp, e->inter), (e->inter + 255) / 256, 256);
        matvec(e, mlp + 1, e->hmlp, e->down);
        dispatch(e, e->k_add, args(e, "ppu", e->x, e->down, e->hidden), e->hidden / 256, 256);
    }
    if(!project_output)return;
        dispatch(e, e->k_rmsnorm, args(e, "pppuf", e->x, W(e, 1), e->xn, e->hidden, (double)e->eps), 1, 256);
        matvec(e, e->head_idx, e->xn, e->logits);

}
// submit = submit_go (the command buffer to the GPU) + submit_wait (until its end-of-pipe label); between the two the
// CPU may prepare the next submission's inputs (not the command buffer, which the GPU is reading).
static int submit_go(Engine* e) {
    eop(e, EV_CACHE_FLUSH_AND_INV_TS, (uint64_t)(uintptr_t)(e->stamps + 1), 3, 0);
    eop(e, EV_CACHE_FLUSH_AND_INV_TS | EOP_WB_INV_L1_L2, (uint64_t)(uintptr_t)e->label, 1, LABEL_DONE);
    while (e->ndw % 8) put(e, 0x80000000);
    if (e->ndw > e->dcb_cap || e->kargs_used > e->kargs_cap) {
        fail(e, "command buffer overflow (%u dwords, %u argument bytes)", e->ndw, e->kargs_used);
        return -1;
    }
    *e->label = 0;
    __asm__ volatile("sfence" ::: "memory");   // the GPU must see the command buffer the CPU just wrote
    void* dcbs[1] = {e->dcb};
    uint32_t sizes[1] = {e->ndw * 4};
    int r = sceGnmSubmitCommandBuffers(1, dcbs, sizes, NULL, NULL);
    if (r) {
        fail(e, "sceGnmSubmitCommandBuffers -> 0x%08x", (unsigned)r);
        return -1;
    }
    sceGnmSubmitDone();
    e->submit_tsc = sceKernelReadTsc();
    return 0;
}

static int submit_wait(Engine* e) {
    uint64_t t0 = e->submit_tsc;
    // Spin for the first 20 ms (T3 and the voice need the answer at once), then sleep between checks. Reading the
    // results as soon as the label flips relies on the L2 write-back before it (EOP_WB_INV_L1_L2): without it the
    // GPU's last writes could still sit in its L2.
    while (*e->label != LABEL_DONE) {
        uint64_t dt = sceKernelReadTsc() - t0;
        if (dt > e->tsc_freq * 10) {
            fail(e, "GPU did not finish within 10 s");
            return -1;
        }
        if (dt > e->tsc_freq / 50) sceKernelUsleep(200);
        else __asm__ volatile("pause" ::: "memory");
    }
    __asm__ volatile("mfence" ::: "memory");
    __asm__ volatile("lfence" ::: "memory");
    e->last_gpu_seconds = (double)(e->stamps[1] - e->stamps[0]) / 100.0e6;   // GPU timestamps tick at 100 MHz
    return 0;
}

static int submit(Engine* e) { return submit_go(e) || submit_wait(e) ? -1 : 0; }

static void begin(Engine* e) {
    e->ndw = 0;
    e->kargs_used = 0;
    for (int i = 0; i < 256; i++) put(e, e->init_state[i]);
    uint32_t all[2] = {0xFFFFFFFF, 0xFFFFFFFF}, zero3[3] = {0, 0, 0};
    set_sh1(e, SH_RESOURCE_LIMITS, 0);
    set_sh(e, SH_STATIC_THREAD_MGMT_SE0, 2, all);
    if (e->neo) set_sh(e, SH_STATIC_THREAD_MGMT_SE2, 2, all);
    set_sh1(e, SH_TMPRING_SIZE, 0);
    set_sh(e, SH_START_X, 3, zero3);
    acquire(e, COHER_L2_TCL1_KCACHE);   // see COHER_L2_TCL1_KCACHE
    eop(e, EV_BOTTOM_OF_PIPE_TS, (uint64_t)(uintptr_t)e->stamps, 3, 0);
}

// Start-up check of what the engine relies on, with the "add" kernel every kernels.bin has: dispatches that read what
// the previous one wrote (L1 / scalar cache dropped in between), results written back for the CPU before the label, and
// a second submission after the CPU rewrote the inputs at the same addresses (L2 invalidated when a submission starts).
// Only tested on one console (FW 11.52); on another model or firmware a difference there would give nonsense answers
// instead of an error. Takes well under a millisecond; the buffers are given back.
// Mandatory in Relay.
static int gpu_selftest(Engine* e) {
    enum { N = 16384 };   // 64 groups of 256: every compute unit gets some
    uint64_t mark = e->next;
    float* a = (float*)(uintptr_t)gpu_alloc(e, N * 4);
    float* b = (float*)(uintptr_t)gpu_alloc(e, N * 4);
    if (!a || !b) {
        fail(e, "GPU self-test: no memory");
        return -1;
    }
    uint64_t pa = (uint64_t)(uintptr_t)a, pb = (uint64_t)(uintptr_t)b;
    const char* what = NULL;
    uint32_t bad = 0, first = 0;
    float got = 0.0f, want = 0.0f;
    double gpu = 0.0;
    // 1: a += b; b += a; a += b  ->  a = 2 a0 + 3 b0, b = a0 + 2 b0 (small halves and integers: exact in fp32)
    for (uint32_t i = 0; i < N; i++) a[i] = 0.5f * i, b[i] = 1.0f + (i & 7);
    __asm__ volatile("sfence" ::: "memory");
    begin(e);
    dispatch(e, e->k_add, args(e, "ppu", pa, pb, (uint32_t)N), N / 256, 256);
    dispatch(e, e->k_add, args(e, "ppu", pb, pa, (uint32_t)N), N / 256, 256);
    dispatch(e, e->k_add, args(e, "ppu", pa, pb, (uint32_t)N), N / 256, 256);
    if (submit(e)) {
        e->next = mark;
        return -1;   // (fail() said why: GPU did not finish, or the submission was refused)
    }
    gpu += e->last_gpu_seconds;
    for (uint32_t i = 0; i < N && !what; i++) {
        float a0 = 0.5f * i, b0 = 1.0f + (i & 7);
        if (a[i] != 2 * a0 + 3 * b0) what = "chained dispatches", first = i, got = a[i], want = 2 * a0 + 3 * b0;
        else if (b[i] != a0 + 2 * b0) what = "chained dispatches", first = i, got = b[i], want = a0 + 2 * b0;
    }
    for (uint32_t i = 0; i < N; i++) {
        float a0 = 0.5f * i, b0 = 1.0f + (i & 7);
        bad += a[i] != 2 * a0 + 3 * b0 || b[i] != a0 + 2 * b0;
    }
    // 2: new inputs at the same addresses, one more submission: a += b  ->  a = a0 + b0
    if (!what) {
        for (uint32_t i = 0; i < N; i++) a[i] = 3.0f * (i & 1023), b[i] = -0.25f * (i & 15);
        __asm__ volatile("sfence" ::: "memory");
        begin(e);
        dispatch(e, e->k_add, args(e, "ppu", pa, pb, (uint32_t)N), N / 256, 256);
        if (submit(e)) {
            e->next = mark;
            return -1;
        }
        gpu += e->last_gpu_seconds;
        for (uint32_t i = 0; i < N; i++) {
            float w = 3.0f * (i & 1023) - 0.25f * (i & 15);
            if (a[i] != w) {
                if (!what) what = "stale data in a new submission", first = i, got = a[i], want = w;
                bad++;
            }
        }
    }
    e->next = mark;   // give the two buffers back
    if (what) {
        // (e->error holds 160 bytes: the longest case is ~120)
        fail(e, "GPU self-test failed (%s): %u of %u values wrong, first [%u] = %g, expected %g", what, bad,
             (unsigned)N, first, (double)got, (double)want);
        return -1;
    }
    say("GPU self-test: ok (%u values, 4 dispatches in 2 submissions, %.3f ms GPU)", (unsigned)N, gpu * 1e3);
    return 0;
}

static int shard_forward(Engine *e,unsigned pos,const float *residual,unsigned token,int project_output) {
    if(pos>=e->ctx_limit || (!first_layer && token>=e->vocab)) return -1;
    if(first_layer) {
        if(!residual) return -1;
        memcpy((void*)(uintptr_t)e->x,residual,e->hidden*sizeof(float));
        __asm__ volatile("sfence" ::: "memory");
    }
    begin(e);
    shard_step(e,pos,token,project_output);
    return submit(e);
}
