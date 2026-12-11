/*
 * cnn_int.c: a plain C99 port of the integer golden model, filter and CNN
 * (SPEC.md, Task 10.1). It is Phase 10's CPU baseline: built on the board with
 * gcc -O3 -mcpu=cortex-a9 -mfpu=neon, it must match the golden vectors exactly (R8),
 * and it times the same work on one core for the benchmark (Task 10.2).
 *
 *   cnn_int test [--json FILE] SET_DIR...
 *       Runs every window of each vector set (golden/vectors.py) and compares y16, x8,
 *       the DEBUG_LAYERS tensors and the score with the expected files, word by word.
 *   cnn_int bench --windows N --warmup N [--cpu K] PROFILE INPUT
 *       Runs N + warm-up windows of INPUT (an H3 stream, as input.bin, cycled) back to
 *       back from a filter reset and prints the time of each timed window, as JSON.
 *   cnn_int soak --seconds S [--cpu K] PROFILE INPUT
 *       Runs windows back to back for S seconds, for a power reading (Task 10.3), and
 *       prints how many, as JSON.
 *   cnn_int crc FILE
 *       Prints zlib's CRC-32 of a file, the checksum that ends a profile (H4).
 *
 * The arithmetic is the numeric contract's (N1-N7), written as golden/fixed.py,
 * filter_fixed.py and cnn_int.py write it. The variant, the window length and the number
 * formats come from accel_params.h, which hw/scripts/gen_params.py writes from the
 * config for the IP; like the IP, this program takes profiles of that variant only (H6
 * error 4). Profiles are checked as golden/blob.py's unpack checks them.
 *
 * Exit codes: 0 everything exact; 1 a mismatch; 2 an error (a file, a bad profile, a
 * filter state or an accumulator out of range).
 */
#if defined(__linux__)
#define _GNU_SOURCE /* clock_gettime, sched_setaffinity */
#else
#define _POSIX_C_SOURCE 200809L /* clock_gettime */
#endif

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__)
#include <sched.h>
#endif

#include "accel_params.h"

/* ------------------------------------------------------------------ the contract */

/* H4: the profile blob. */
#define BLOB_MAGIC 0x31505A53u /* the bytes "SZP1" */
#define BLOB_VERSION 1u
#define HEADER_WORDS 9
#define FILTER_SECTIONS 3
#define FILTER_TERMS 5 /* b0, b1, b2, a1, a2 */
#define FILTER_WORDS (FILTER_SECTIONS * FILTER_TERMS)
#define WEIGHT_MAX 127      /* N5 */
#define MAX_INPUT_SHIFT 15  /* N4 */
#define MAX_LAYER_SHIFT 31  /* N5 */

/* H6: error codes. */
#define ERR_OK 0
#define ERR_MAGIC 1
#define ERR_VERSION 2
#define ERR_LENGTH 3
#define ERR_ARCH 4
#define ERR_CHANNELS 5
#define ERR_CRC 6
#define ERR_INVALID 100 /* not an H6 code: a field outside N3-N5 (blob.validate) */

/* H1 flags of a window (golden/vectors.py). */
#define FLAG_RESET_FILTER 1u
#define FLAG_BYPASS_FILTER 2u

#define EXIT_EXACT 0
#define EXIT_MISMATCH 1
#define EXIT_ERROR 2

#define N_LAYERS 3
#define LAYER_TENSORS 4 /* conv1, conv2, conv3 and g, as DEBUG_LAYERS streams them */

/* Lengths after each layer's pool (N5, N9). */
#define L1_LP (L1_LOUT / L1_POOL)
#define L2_LP (L2_LOUT / L2_POOL)
#define L3_LP (L3_LOUT / L3_POOL)

#if L3_LP != HEAD_LEN || L3_COUT != HEAD_CH
#error "conv3 must end with HEAD_CH channels of HEAD_LEN samples (N6)"
#endif
#if L1_LIN != WIN || L2_LIN != L1_LP || L3_LIN != L2_LP
#error "the layer lengths in accel_params.h do not chain"
#endif

/* Words per window of each vector file (golden/vectors.py). */
#define WORDS(values, per_word) (((values) + (per_word)-1) / (per_word))

/* ------------------------------------------------------------------- reporting */

static const char *g_prog = "cnn_int";

static void fail(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "%s: ", g_prog);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

static const char *error_name(int code)
{
    switch (code) {
    case ERR_OK: return "ok";
    case ERR_MAGIC: return "bad magic";
    case ERR_VERSION: return "bad version";
    case ERR_LENGTH: return "bad length";
    case ERR_ARCH: return "arch mismatch";
    case ERR_CHANNELS: return "channel mismatch";
    case ERR_CRC: return "CRC failure";
    default: return "invalid profile";
    }
}

/* ------------------------------------------------------------------ N1 helpers */

/* rshift_round(v, s): add 2^(s-1), then shift right arithmetically by s (s >= 0).
   C99 leaves >> of a negative value to the compiler; main() checks it is arithmetic. */
static int64_t rshift_round(int64_t v, int s)
{
    return s == 0 ? v : (v + ((int64_t)1 << (s - 1))) >> s;
}

static int64_t clamp64(int64_t v, int64_t lo, int64_t hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

static int shift_is_arithmetic(void)
{
    volatile int64_t m = -3;
    volatile int32_t n = -3;
    return (m >> 1) == -2 && (n >> 1) == -2;
}

/* Little-endian words, whatever the host's byte order. */
static uint32_t le32(const uint8_t *b)
{
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
}

static int32_t as_s32(uint32_t w)
{
    return w >= 0x80000000u ? (int32_t)(w - 0x80000000u) - INT32_MAX - 1 : (int32_t)w;
}

static int lane8(uint32_t w, int i) /* the i-th int8 of a word, first in bits 7:0 */
{
    int v = (int)((w >> (8 * i)) & 0xFFu);
    return v >= 128 ? v - 256 : v;
}

static int lane16(uint32_t w, int i) /* the i-th int16 of a word, first in bits 15:0 */
{
    int v = (int)((w >> (16 * i)) & 0xFFFFu);
    return v >= 32768 ? v - 65536 : v;
}

/* zlib's CRC-32: reflected polynomial 0xEDB88320, initial and final XOR 0xFFFFFFFF. */
static uint32_t crc32_bytes(const uint8_t *data, size_t n)
{
    static uint32_t table[256];
    static int ready = 0;
    if (!ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++)
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = 1;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++)
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

/* --------------------------------------------------------------------- files */

typedef struct {
    uint8_t *data;
    size_t size;
} file_t;

static int read_file(const char *path, file_t *f)
{
    f->data = NULL;
    f->size = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fail("cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    size_t cap = 1 << 16, n = 0;
    uint8_t *buf = malloc(cap);
    while (buf) {
        n += fread(buf + n, 1, cap - n, fp);
        if (n < cap)
            break;
        uint8_t *bigger = realloc(buf, cap * 2);
        if (!bigger) {
            free(buf);
            buf = NULL;
            break;
        }
        buf = bigger;
        cap *= 2;
    }
    int bad = ferror(fp);
    fclose(fp);
    if (!buf || bad) {
        free(buf);
        fail("cannot read %s", path);
        return -1;
    }
    f->data = buf;
    f->size = n;
    return 0;
}

/* ------------------------------------------------------------------ profiles */

typedef struct {
    uint32_t profile_id;
    int n_ch;
    int input_shift;
    int shift[N_LAYERS];
    int32_t alert;
    int64_t coef[FILTER_SECTIONS][FILTER_TERMS];
    int8_t w1[L1_COUT][MAX_CH][L1_K];
    int32_t b1[L1_COUT];
    int8_t w2[L2_COUT][L2_CIN][L2_K];
    int32_t b2[L2_COUT];
    int8_t w3[L3_COUT][L3_CIN][L3_K];
    int32_t b3[L3_COUT];
    int8_t wfc[N_CLASSES][HEAD_CH];
    int32_t bfc[N_CLASSES];
    /* 1 where the operands' bounds prove that every accumulator of a conv layer fits
       int32, so the int32 path is exact; otherwise the int64 path checks each one (N7). */
    int safe32[N_LAYERS];
} profile_t;

static int blob_words(int n_ch)
{
    return HEADER_WORDS + FILTER_WORDS + WORDS(L1_COUT * n_ch * L1_K, 4) + L1_COUT +
           WORDS(L2_COUT * L2_CIN * L2_K, 4) + L2_COUT + WORDS(L3_COUT * L3_CIN * L3_K, 4) +
           L3_COUT + WORDS(N_CLASSES * HEAD_CH, 4) + N_CLASSES + 1;
}

/* Reads `count` int8 weights packed four per word into `dst`; returns the words used. */
static int read_weights(const uint8_t *data, int pos, int count, int8_t *dst, int *bad)
{
    for (int i = 0; i < count; i++) {
        int v = lane8(le32(data + 4 * (pos + i / 4)), i % 4);
        if (v < -WEIGHT_MAX || v > WEIGHT_MAX)
            *bad = 1;
        dst[i] = (int8_t)v;
    }
    return WORDS(count, 4);
}

static void read_biases(const uint8_t *data, int pos, int count, int32_t *dst)
{
    for (int i = 0; i < count; i++)
        dst[i] = as_s32(le32(data + 4 * (pos + i)));
}

/* Largest |acc| a layer can reach: |b| + sum |w| * amax, over its outputs (N7). */
static int64_t acc_bound(const int8_t *w, const int32_t *b, int cout, int fan_in, int64_t amax)
{
    int64_t worst = 0;
    for (int o = 0; o < cout; o++) {
        int64_t s = b[o] < 0 ? -(int64_t)b[o] : b[o];
        for (int i = 0; i < fan_in; i++)
            s += (w[o * fan_in + i] < 0 ? -w[o * fan_in + i] : w[o * fan_in + i]) * amax;
        if (s > worst)
            worst = s;
    }
    return worst;
}

/* Checks a blob as golden/blob.py's unpack does, in the same order, against this
   program's variant; returns the H6 code of the first failed check, ERR_INVALID for a
   field outside the contract, or ERR_OK with `p` filled in. */
static int parse_profile(const uint8_t *data, size_t size, profile_t *p, char *why, size_t len)
{
    size_t n = size / 4;
    const int64_t coef_lim = (int64_t)1 << (COEF_BITS - 1);
    memset(p, 0, sizeof *p);
    why[0] = '\0';
    if (n < 1) {
        snprintf(why, len, "%zu bytes is too short for a blob", size);
        return ERR_LENGTH;
    }
    if (le32(data) != BLOB_MAGIC) {
        snprintf(why, len, "magic is 0x%08" PRIX32, le32(data));
        return ERR_MAGIC;
    }
    if (n < 2) {
        snprintf(why, len, "the blob ends before its version word");
        return ERR_LENGTH;
    }
    if (le32(data + 4) != BLOB_VERSION) {
        snprintf(why, len, "version is %" PRIu32, le32(data + 4));
        return ERR_VERSION;
    }
    if (n < HEADER_WORDS + FILTER_WORDS + 1) {
        snprintf(why, len, "%zu bytes is too short for a blob", size);
        return ERR_LENGTH;
    }
    uint32_t total = le32(data + 8);
    if ((uint64_t)size != 4u * (uint64_t)total) {
        snprintf(why, len, "total_words is %" PRIu32 "; the blob has %zu bytes", total, size);
        return ERR_LENGTH;
    }
    uint32_t arch = le32(data + 20), ch = le32(data + 16);
    if (arch != ARCH_ID) {
        snprintf(why, len, "arch_id is %" PRIu32 ", this program's is %d", arch, ARCH_ID);
        return ERR_ARCH;
    }
    if (!(ch == 2 || ch == 4 || ch == 6 || ch == 8) || ch > MAX_CH) {
        snprintf(why, len, "n_channels is %" PRIu32, ch);
        return ERR_CHANNELS;
    }
    if (total != (uint32_t)blob_words((int)ch)) {
        snprintf(why, len, "total_words is %" PRIu32 "; %" PRIu32 " channels need %d", total, ch,
                 blob_words((int)ch));
        return ERR_LENGTH;
    }
    uint32_t crc = crc32_bytes(data, size - 4);
    if (crc != le32(data + size - 4)) {
        snprintf(why, len, "CRC is 0x%08" PRIX32 ", computed 0x%08" PRIX32,
                 le32(data + size - 4), crc);
        return ERR_CRC;
    }

    p->profile_id = le32(data + 12);
    p->n_ch = (int)ch;
    uint32_t input_shift = le32(data + 24), shifts = le32(data + 28);
    p->alert = as_s32(le32(data + 32));
    if (shifts >> 24) {
        snprintf(why, len, "layer shift word 0x%08" PRIX32 " has bits above bit 23", shifts);
        return ERR_INVALID;
    }
    if (input_shift > MAX_INPUT_SHIFT) {
        snprintf(why, len, "input_shift is %" PRIu32, input_shift);
        return ERR_INVALID;
    }
    p->input_shift = (int)input_shift;
    for (int l = 0; l < N_LAYERS; l++) {
        p->shift[l] = (int)((shifts >> (8 * l)) & 0xFFu);
        if (p->shift[l] > MAX_LAYER_SHIFT) {
            snprintf(why, len, "layer %d shift is %d", l + 1, p->shift[l]);
            return ERR_INVALID;
        }
    }
    int pos = HEADER_WORDS;
    for (int s = 0; s < FILTER_SECTIONS; s++)
        for (int t = 0; t < FILTER_TERMS; t++) {
            int64_t c = as_s32(le32(data + 4 * pos++));
            if (c < -coef_lim || c >= coef_lim) {
                snprintf(why, len, "a filter coefficient does not fit %d-bit signed", COEF_BITS);
                return ERR_INVALID;
            }
            p->coef[s][t] = c;
        }

    /* conv1 is [out][in][k] with in = n_channels; keep it in the [MAX_CH] array. */
    int8_t w1[L1_COUT * MAX_CH * L1_K];
    int bad = 0;
    pos += read_weights(data, pos, L1_COUT * p->n_ch * L1_K, w1, &bad);
    for (int o = 0; o < L1_COUT; o++)
        for (int c = 0; c < p->n_ch; c++)
            memcpy(p->w1[o][c], &w1[(o * p->n_ch + c) * L1_K], L1_K);
    read_biases(data, pos, L1_COUT, p->b1);
    pos += L1_COUT;
    pos += read_weights(data, pos, L2_COUT * L2_CIN * L2_K, &p->w2[0][0][0], &bad);
    read_biases(data, pos, L2_COUT, p->b2);
    pos += L2_COUT;
    pos += read_weights(data, pos, L3_COUT * L3_CIN * L3_K, &p->w3[0][0][0], &bad);
    read_biases(data, pos, L3_COUT, p->b3);
    pos += L3_COUT;
    pos += read_weights(data, pos, N_CLASSES * HEAD_CH, &p->wfc[0][0], &bad);
    read_biases(data, pos, N_CLASSES, p->bfc);
    if (bad) {
        snprintf(why, len, "a weight leaves [-%d, %d]", WEIGHT_MAX, WEIGHT_MAX);
        return ERR_INVALID;
    }

    p->safe32[0] = acc_bound(w1, p->b1, L1_COUT, p->n_ch * L1_K, 128) <= INT32_MAX;
    p->safe32[1] = acc_bound(&p->w2[0][0][0], p->b2, L2_COUT, L2_CIN * L2_K, 255) <= INT32_MAX;
    p->safe32[2] = acc_bound(&p->w3[0][0][0], p->b3, L3_COUT, L3_CIN * L3_K, 255) <= INT32_MAX;
    return ERR_OK;
}

static int load_profile(const char *path, profile_t *p)
{
    file_t f;
    char why[160];
    if (read_file(path, &f))
        return -1;
    int code = parse_profile(f.data, f.size, p, why, sizeof why);
    free(f.data);
    if (code != ERR_OK) {
        if (code == ERR_INVALID)
            fail("%s: invalid profile: %s", path, why);
        else
            fail("%s: error %d (%s): %s", path, code, error_name(code), why);
        return -1;
    }
    return 0;
}

/* -------------------------------------------------------------- N3, N4: filter */

typedef struct {
    int64_t s[MAX_CH][FILTER_SECTIONS][2]; /* [channel][section] = {s1, s2} */
} fstate_t;

/* Filters one window of int16 samples, time-major and channel-minor (H3), into y16 in
   the same order. The state carries over from the previous window. Returns 0, or -1 if a
   state reaches 2^(61 - COEF_FRAC), beyond which int64 could overflow (decisions D37). */
static int filter_window(const profile_t *p, fstate_t *st, const int16_t *x16, int16_t *y16)
{
    const int n_ch = p->n_ch;
    const int64_t lo = -((int64_t)1 << (STATE_BITS - 1)), hi = ((int64_t)1 << (STATE_BITS - 1)) - 1;
    const int64_t limit = (int64_t)1 << (61 - COEF_FRAC);
    const int64_t half = (int64_t)1 << (COEF_FRAC - 1);
    for (int t = 0; t < WIN; t++) {
        for (int c = 0; c < n_ch; c++) {
            int64_t x = (int64_t)x16[t * n_ch + c] * ((int64_t)1 << STATE_FRAC);
            for (int k = 0; k < FILTER_SECTIONS; k++) {
                const int64_t *b = p->coef[k];
                int64_t *s = st->s[c][k];
                int64_t y = clamp64(((b[0] * x + half) >> COEF_FRAC) + s[0], lo, hi);
                if (y >= limit || y <= -limit)
                    return -1;
                int64_t s1 = clamp64(((b[1] * x - b[3] * y + half) >> COEF_FRAC) + s[1], lo, hi);
                int64_t s2 = clamp64((b[2] * x - b[4] * y + half) >> COEF_FRAC, lo, hi);
                if (s1 >= limit || s1 <= -limit || s2 >= limit || s2 <= -limit)
                    return -1;
                s[0] = s1;
                s[1] = s2;
                x = y;
            }
            y16[t * n_ch + c] = (int16_t)clamp64(rshift_round(x, STATE_FRAC), -32768, 32767);
        }
    }
    return 0;
}

/* ----------------------------------------------------------------- N5-N7: CNN */

typedef struct {
    int16_t x8[WIN * MAX_CH];      /* N4's x8, time-major and channel-minor (DEBUG_TAP) */
    uint8_t a1[L1_COUT][L1_LP];    /* conv1 after its pool */
    uint8_t a2[L2_COUT][L2_LP];    /* conv2 after its pool */
    uint8_t a3[L3_COUT][L3_LP];    /* conv3 */
    uint8_t g[HEAD_CH];
    int32_t z[N_CLASSES];
    int32_t score;
} result_t;

/* Inputs with 'same' padding on both sides, channel-major, as int32 for the MACs. */
#define PAD1 (L1_LIN + 2 * L1_PAD)
#define PAD2 (L2_LIN + 2 * L2_PAD)
#define PAD3 (L3_LIN + 2 * L3_PAD)

typedef struct {
    int32_t in1[MAX_CH][PAD1];
    int32_t in2[L2_CIN][PAD2];
    int32_t in3[L3_CIN][PAD3];
    uint8_t q[L1_COUT > L2_COUT ? L1_COUT : L2_COUT][L1_LOUT > L2_LOUT ? L1_LOUT : L2_LOUT];
} scratch_t;

/* One layer (N5): acc = b + sum_c sum_k w * in (zeros outside the input), then
   q = sat(rshift_round(acc, shift), 8, unsigned), then the max of each group of `pool`
   values. `in` is [cin][lin + 2 pad]; `out` is [cout][lout / pool]. Returns -1 if an
   accumulator leaves int32 (N7). */
static int conv_layer(const int32_t *in, int in_stride, int cin, const int8_t *w, int w_cin,
                      const int32_t *b, int cout, int k, int stride, int dil, int lout, int pool,
                      int shift, int safe32, uint8_t *q, int q_stride, uint8_t *out,
                      int out_stride)
{
    for (int o = 0; o < cout; o++) {
        const int8_t *wo = w + o * w_cin * k;
        for (int t = 0; t < lout; t++) {
            int64_t acc;
            if (safe32) {
                int32_t a = b[o];
                for (int c = 0; c < cin; c++) {
                    const int32_t *x = in + c * in_stride + t * stride;
                    const int8_t *wc = wo + c * k;
                    for (int j = 0; j < k; j++)
                        a += wc[j] * x[j * dil];
                }
                acc = a;
            } else {
                acc = b[o];
                for (int c = 0; c < cin; c++) {
                    const int32_t *x = in + c * in_stride + t * stride;
                    const int8_t *wc = wo + c * k;
                    for (int j = 0; j < k; j++)
                        acc += (int64_t)wc[j] * x[j * dil];
                }
                if (acc < INT32_MIN || acc > INT32_MAX)
                    return -1;
            }
            q[o * q_stride + t] = (uint8_t)clamp64(rshift_round(acc, shift), 0, 255);
        }
        for (int t = 0; t < lout / pool; t++) {
            uint8_t m = 0;
            for (int j = 0; j < pool; j++)
                if (q[o * q_stride + t * pool + j] > m)
                    m = q[o * q_stride + t * pool + j];
            out[o * out_stride + t] = m;
        }
    }
    return 0;
}

/* y16 (time-major, channel-minor) -> x8 -> CNN -> layers, g, z and score (N4-N6).
   Returns 0, or -1 if an accumulator or a logit leaves int32 (N7). */
static int cnn_window(const profile_t *p, const int16_t *y16, result_t *r, scratch_t *sc)
{
    const int n_ch = p->n_ch;
    memset(sc->in1, 0, sizeof sc->in1);
    for (int t = 0; t < WIN; t++)
        for (int c = 0; c < n_ch; c++) {
            int16_t v = (int16_t)clamp64(rshift_round(y16[t * n_ch + c], p->input_shift), -128, 127);
            r->x8[t * n_ch + c] = v;
            sc->in1[c][L1_PAD + t] = v;
        }
    if (conv_layer(&sc->in1[0][0], PAD1, n_ch, &p->w1[0][0][0], MAX_CH, p->b1, L1_COUT, L1_K,
                   L1_S, L1_D, L1_LOUT, L1_POOL, p->shift[0], p->safe32[0], &sc->q[0][0],
                   (int)sizeof sc->q[0], &r->a1[0][0], L1_LP))
        return -1;
    memset(sc->in2, 0, sizeof sc->in2);
    for (int c = 0; c < L2_CIN; c++)
        for (int t = 0; t < L2_LIN; t++)
            sc->in2[c][L2_PAD + t] = r->a1[c][t];
    if (conv_layer(&sc->in2[0][0], PAD2, L2_CIN, &p->w2[0][0][0], L2_CIN, p->b2, L2_COUT, L2_K,
                   L2_S, L2_D, L2_LOUT, L2_POOL, p->shift[1], p->safe32[1], &sc->q[0][0],
                   (int)sizeof sc->q[0], &r->a2[0][0], L2_LP))
        return -1;
    memset(sc->in3, 0, sizeof sc->in3);
    for (int c = 0; c < L3_CIN; c++)
        for (int t = 0; t < L3_LIN; t++)
            sc->in3[c][L3_PAD + t] = r->a2[c][t];
    if (conv_layer(&sc->in3[0][0], PAD3, L3_CIN, &p->w3[0][0][0], L3_CIN, p->b3, L3_COUT, L3_K,
                   L3_S, L3_D, L3_LOUT, L3_POOL, p->shift[2], p->safe32[2], &sc->q[0][0],
                   (int)sizeof sc->q[0], &r->a3[0][0], L3_LP))
        return -1;
    /* N6: global average pool by a HEAD_SHIFT-bit shift, then the FC layer. */
    for (int c = 0; c < HEAD_CH; c++) {
        int64_t s = 0;
        for (int t = 0; t < HEAD_LEN; t++)
            s += r->a3[c][t];
        r->g[c] = (uint8_t)clamp64(rshift_round(s, HEAD_SHIFT), 0, 255);
    }
    for (int j = 0; j < N_CLASSES; j++) {
        int64_t z = p->bfc[j];
        for (int c = 0; c < HEAD_CH; c++)
            z += (int64_t)p->wfc[j][c] * r->g[c];
        if (z < INT32_MIN || z > INT32_MAX)
            return -1;
        r->z[j] = (int32_t)z;
    }
    r->score = (int32_t)clamp64((int64_t)r->z[1] - r->z[0], INT32_MIN, INT32_MAX);
    return 0;
}

/* --------------------------------------------------------- vector sets (test) */

typedef struct {
    const char *name;
    int words;           /* per window */
    const uint8_t *data; /* the expected file */
    uint32_t *got;       /* this window's words, as the IP would send them */
    long exact;          /* windows whose words all match */
} tensor_t;

static void pack8(uint32_t *dst, const int *vals, int n)
{
    for (int i = 0; i < WORDS(n, 4); i++)
        dst[i] = 0;
    for (int i = 0; i < n; i++)
        dst[i / 4] |= ((uint32_t)vals[i] & 0xFFu) << (8 * (i % 4));
}

static void pack16(uint32_t *dst, const int16_t *vals, int n)
{
    for (int i = 0; i < WORDS(n, 2); i++)
        dst[i] = 0;
    for (int i = 0; i < n; i++)
        dst[i / 2] |= ((uint32_t)(uint16_t)vals[i]) << (16 * (i % 2));
}

static void json_string(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(fp, "\\%c", *s);
        else if ((unsigned char)*s < 0x20)
            fprintf(fp, "\\u%04x", (unsigned char)*s);
        else
            fputc(*s, fp);
    }
    fputc('"', fp);
}

typedef struct {
    char path[1024];
    uint32_t profile_id;
    int n_ch;
    long windows;
    long exact[4]; /* y16, x8, layers, score */
    char first[256];
    int status; /* EXIT_EXACT, EXIT_MISMATCH or EXIT_ERROR */
} set_result_t;

static int test_set(const char *dir, set_result_t *res)
{
    static const char *names[] = {"profile.bin", "input.bin", "flags.bin", "expected_y16.bin",
                                  "expected_x8.bin", "expected_layers.bin",
                                  "expected_score.bin"};
    file_t f[7];
    char path[1100];
    profile_t *p = malloc(sizeof *p);
    int status = EXIT_ERROR;
    memset(f, 0, sizeof f);
    memset(res, 0, sizeof *res);
    snprintf(res->path, sizeof res->path, "%s", dir);
    snprintf(res->first, sizeof res->first, "%s", "");
    if (!p)
        goto done;
    for (int i = 0; i < 7; i++) {
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        if (read_file(path, &f[i]))
            goto done;
    }
    snprintf(path, sizeof path, "%s/profile.bin", dir);
    {
        char why[160];
        int code = parse_profile(f[0].data, f[0].size, p, why, sizeof why);
        if (code != ERR_OK) {
            if (code == ERR_INVALID)
                fail("%s: invalid profile: %s", path, why);
            else
                fail("%s: error %d (%s): %s", path, code, error_name(code), why);
            snprintf(res->first, sizeof res->first, "profile.bin: %s", error_name(code));
            goto done;
        }
    }
    res->profile_id = p->profile_id;
    res->n_ch = p->n_ch;
    const int n_ch = p->n_ch;
    const int in_words = WORDS(WIN * n_ch, 2);
    const long windows = (long)(f[1].size / (4u * (size_t)in_words));
    tensor_t ts[4] = {
        {"y16", WORDS(WIN * n_ch, 2), f[3].data, NULL, 0},
        {"x8", WORDS(WIN * n_ch, 4), f[4].data, NULL, 0},
        {"layers",
         WORDS(L1_COUT * L1_LP, 4) + WORDS(L2_COUT * L2_LP, 4) + WORDS(L3_COUT * L3_LP, 4) +
             WORDS(HEAD_CH, 4),
         f[5].data, NULL, 0},
        {"score", 1, f[6].data, NULL, 0},
    };
    if (windows < 1 || f[1].size != (size_t)windows * 4u * (size_t)in_words ||
        f[2].size != (size_t)windows * 4u) {
        fail("%s: input.bin and flags.bin do not hold whole windows of %d channels", dir, n_ch);
        goto done;
    }
    for (int i = 0; i < 4; i++)
        if (f[3 + i].size != (size_t)windows * 4u * (size_t)ts[i].words) {
            fail("%s: %s has %zu bytes, %ld windows need %ld", dir, names[3 + i], f[3 + i].size,
                 windows, windows * 4L * ts[i].words);
            goto done;
        }
    res->windows = windows;

    fstate_t *st = calloc(1, sizeof *st);
    result_t *r = malloc(sizeof *r);
    scratch_t *sc = malloc(sizeof *sc);
    int16_t *x16 = malloc(sizeof(int16_t) * WIN * MAX_CH);
    int16_t *y16 = malloc(sizeof(int16_t) * WIN * MAX_CH);
    int *vals = malloc(sizeof(int) * WIN * MAX_CH);
    uint32_t *got = malloc(sizeof(uint32_t) * WIN * MAX_CH);
    if (!st || !r || !sc || !x16 || !y16 || !vals || !got) {
        fail("out of memory");
        goto free_all;
    }
    status = EXIT_EXACT;
    for (long w = 0; w < windows; w++) {
        const uint8_t *in = f[1].data + (size_t)w * 4u * (size_t)in_words;
        uint32_t flags = le32(f[2].data + 4 * w);
        for (int i = 0; i < WIN * n_ch; i++)
            x16[i] = (int16_t)lane16(le32(in + 4 * (i / 2)), i % 2);
        if (flags & FLAG_RESET_FILTER)
            memset(st, 0, sizeof *st);
        if (flags & FLAG_BYPASS_FILTER) {
            memcpy(y16, x16, sizeof(int16_t) * WIN * n_ch); /* the state is kept (D58) */
        } else if (filter_window(p, st, x16, y16)) {
            fail("%s: window %ld: a filter state reached 2^%d (decisions D37)", dir, w,
                 61 - COEF_FRAC);
            status = EXIT_ERROR;
            break;
        }
        if (cnn_window(p, y16, r, sc)) {
            fail("%s: window %ld: an accumulator or logit left int32 (N7)", dir, w);
            status = EXIT_ERROR;
            break;
        }
        for (int i = 0; i < 4; i++) {
            const uint8_t *want = ts[i].data + (size_t)w * 4u * (size_t)ts[i].words;
            int words = ts[i].words, pos = 0;
            if (i == 0) {
                pack16(got, y16, WIN * n_ch);
            } else if (i == 1) {
                for (int j = 0; j < WIN * n_ch; j++)
                    vals[j] = r->x8[j];
                pack8(got, vals, WIN * n_ch);
            } else if (i == 2) {
                const uint8_t *parts[LAYER_TENSORS] = {&r->a1[0][0], &r->a2[0][0], &r->a3[0][0],
                                                       r->g};
                const int sizes[LAYER_TENSORS] = {L1_COUT * L1_LP, L2_COUT * L2_LP,
                                                  L3_COUT * L3_LP, HEAD_CH};
                for (int k = 0; k < LAYER_TENSORS; k++) {
                    for (int j = 0; j < sizes[k]; j++)
                        vals[j] = parts[k][j];
                    pack8(got + pos, vals, sizes[k]);
                    pos += WORDS(sizes[k], 4);
                }
            } else {
                got[0] = (uint32_t)r->score;
            }
            int same = 1;
            for (int j = 0; j < words; j++)
                if (got[j] != le32(want + 4 * j)) {
                    if (!res->first[0])
                        snprintf(res->first, sizeof res->first,
                                 "window %ld, %s word %d: got 0x%08" PRIX32
                                 ", expected 0x%08" PRIX32,
                                 w, ts[i].name, j, got[j], le32(want + 4 * j));
                    same = 0;
                    break;
                }
            if (same)
                ts[i].exact++;
            else
                status = EXIT_MISMATCH;
        }
    }
    for (int i = 0; i < 4; i++)
        res->exact[i] = ts[i].exact;
free_all:
    free(st);
    free(r);
    free(sc);
    free(x16);
    free(y16);
    free(vals);
    free(got);
done:
    for (int i = 0; i < 7; i++)
        free(f[i].data);
    free(p);
    res->status = status;
    return status;
}

static int cmd_test(int argc, char **argv)
{
    const char *json = NULL;
    int first = 0;
    if (argc >= 2 && strcmp(argv[0], "--json") == 0) {
        json = argv[1];
        first = 2;
    }
    if (argc - first < 1) {
        fail("usage: cnn_int test [--json FILE] SET_DIR...");
        return EXIT_ERROR;
    }
    int n = argc - first, worst = EXIT_EXACT;
    set_result_t *res = calloc((size_t)n, sizeof *res);
    if (!res) {
        fail("out of memory");
        return EXIT_ERROR;
    }
    for (int i = 0; i < n; i++) {
        set_result_t *s = &res[i];
        int status = test_set(argv[first + i], s);
        if (status > worst)
            worst = status;
        if (status == EXIT_ERROR) {
            printf("%s: ERROR%s%s\n", s->path, s->first[0] ? ": " : "", s->first);
            continue;
        }
        printf("%s: %ld windows of profile %" PRIu32 ", %d channels: y16 %ld/%ld, x8 %ld/%ld, "
               "layers %ld/%ld, score %ld/%ld exact\n",
               s->path, s->windows, s->profile_id, s->n_ch, s->exact[0], s->windows, s->exact[1],
               s->windows, s->exact[2], s->windows, s->exact[3], s->windows);
        if (status == EXIT_MISMATCH)
            printf("  first mismatch: %s\n", s->first);
    }
    printf("%s\n", worst == EXIT_EXACT    ? "all exact"
                   : worst == EXIT_MISMATCH ? "MISMATCH"
                                            : "ERROR");
    if (json) {
        FILE *fp = fopen(json, "w");
        if (!fp) {
            fail("cannot write %s: %s", json, strerror(errno));
            free(res);
            return EXIT_ERROR;
        }
        fprintf(fp, "{\"program\": \"cnn_int\", \"arch_id\": %d, \"window_samples\": %d, ",
                ARCH_ID, WIN);
        fprintf(fp, "\"passed\": %s, \"sets\": [", worst == EXIT_EXACT ? "true" : "false");
        for (int i = 0; i < n; i++) {
            set_result_t *s = &res[i];
            fprintf(fp, "%s{\"set\": ", i ? ", " : "");
            json_string(fp, s->path);
            fprintf(fp, ", \"status\": \"%s\", \"profile_id\": %" PRIu32
                        ", \"n_channels\": %d, \"windows\": %ld, ",
                    s->status == EXIT_EXACT ? "exact" : s->status == EXIT_MISMATCH ? "mismatch"
                                                                                  : "error",
                    s->profile_id, s->n_ch, s->windows);
            fprintf(fp, "\"exact\": {\"y16\": %ld, \"x8\": %ld, \"layers\": %ld, \"score\": %ld}, ",
                    s->exact[0], s->exact[1], s->exact[2], s->exact[3]);
            fprintf(fp, "\"first_mismatch\": ");
            if (s->first[0])
                json_string(fp, s->first);
            else
                fputs("null", fp);
            fputc('}', fp);
        }
        fputs("]}\n", fp);
        if (fclose(fp)) {
            fail("cannot write %s", json);
            worst = EXIT_ERROR;
        }
    }
    free(res);
    return worst;
}

/* ------------------------------------------------------------------- bench */

#if defined(__VERSION__)
#define COMPILER __VERSION__
#else
#define COMPILER "unknown"
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define NEON 1
#else
#define NEON 0
#endif

static int64_t clock_ns(clockid_t id)
{
    struct timespec ts;
    clock_gettime(id, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static int parse_count(const char *s, long *out)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || *end || v < 0)
        return -1;
    *out = v;
    return 0;
}

static void json_array(FILE *fp, const char *name, const int64_t *v, long n)
{
    fprintf(fp, ", \"%s\": [", name);
    for (long i = 0; i < n; i++)
        fprintf(fp, "%s%" PRId64, i ? ", " : "", v[i]);
    fputc(']', fp);
}

/* The options of bench and soak; -1 where not given. Returns the index of the first
   operand, or -1 on a bad option. */
static int parse_options(int argc, char **argv, long *windows, long *warmup, long *seconds,
                         long *cpu)
{
    int i = 0;
    *windows = *warmup = *seconds = *cpu = -1;
    for (; i + 1 < argc && strncmp(argv[i], "--", 2) == 0; i += 2) {
        long *dst = strcmp(argv[i], "--windows") == 0  ? windows
                    : strcmp(argv[i], "--warmup") == 0 ? warmup
                    : strcmp(argv[i], "--seconds") == 0 ? seconds
                    : strcmp(argv[i], "--cpu") == 0    ? cpu
                                                       : NULL;
        if (!dst || parse_count(argv[i + 1], dst)) {
            fail("bad option %s %s", argv[i], argv[i + 1]);
            return -1;
        }
    }
    return i;
}

/* Pins this thread to one core (Linux); returns 1 if pinned, 0 if not asked, -1 on error. */
static int pin_cpu(long cpu)
{
    if (cpu < 0)
        return 0;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((int)cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set)) {
        fail("cannot pin to CPU %ld: %s", cpu, strerror(errno));
        return -1;
    }
    return 1;
#else
    return 0; /* no affinity call here: the JSON says "pinned": false */
#endif
}

/* The profile and the windows of an input file, as int16 [window][t][channel]. */
typedef struct {
    profile_t *p;
    int16_t *x16;
    long n_in;
} job_t;

static void free_job(job_t *job)
{
    free(job->p);
    free(job->x16);
}

static int load_job(const char *profile_path, const char *input_path, job_t *job)
{
    file_t in;
    job->x16 = NULL;
    job->p = malloc(sizeof *job->p);
    if (!job->p || load_profile(profile_path, job->p)) {
        free(job->p);
        job->p = NULL;
        return -1;
    }
    if (read_file(input_path, &in)) {
        free_job(job);
        return -1;
    }
    const int n_ch = job->p->n_ch, in_words = WORDS(WIN * n_ch, 2);
    job->n_in = (long)(in.size / (4u * (size_t)in_words));
    if (job->n_in < 1 || in.size != (size_t)job->n_in * 4u * (size_t)in_words) {
        fail("%s does not hold whole windows of %d channels", input_path, n_ch);
        free(in.data);
        free_job(job);
        return -1;
    }
    job->x16 = malloc(sizeof(int16_t) * (size_t)job->n_in * WIN * (size_t)n_ch);
    if (!job->x16) {
        fail("out of memory");
        free(in.data);
        free_job(job);
        return -1;
    }
    for (size_t j = 0; j < (size_t)job->n_in * WIN * (size_t)n_ch; j++)
        job->x16[j] = (int16_t)lane16(le32(in.data + 4u * (j / 2)), (int)(j % 2));
    free(in.data);
    return 0;
}

static int cmd_bench(int argc, char **argv)
{
    long windows, warmup, seconds, cpu;
    int i = parse_options(argc, argv, &windows, &warmup, &seconds, &cpu);
    if (i < 0 || argc - i != 2 || windows < 1 || warmup < 0 || seconds >= 0) {
        fail("usage: cnn_int bench --windows N --warmup N [--cpu K] PROFILE INPUT");
        return EXIT_ERROR;
    }
    job_t job;
    if (load_job(argv[i], argv[i + 1], &job))
        return EXIT_ERROR;
    int pinned = pin_cpu(cpu);
    if (pinned < 0) {
        free_job(&job);
        return EXIT_ERROR;
    }
    const profile_t *p = job.p;
    const int16_t *x16 = job.x16;
    const int n_ch = p->n_ch;
    const long n_in = job.n_in;
    int16_t *y16 = malloc(sizeof(int16_t) * WIN * MAX_CH);
    fstate_t *st = calloc(1, sizeof *st);
    result_t *r = malloc(sizeof *r);
    scratch_t *sc = malloc(sizeof *sc);
    int64_t *wall = malloc(sizeof(int64_t) * (size_t)windows);
    int64_t *cpu_ns = malloc(sizeof(int64_t) * (size_t)windows);
    int64_t *filt = malloc(sizeof(int64_t) * (size_t)windows);
    int64_t *cnn = malloc(sizeof(int64_t) * (size_t)windows);
    int status = EXIT_ERROR;
    if (!y16 || !st || !r || !sc || !wall || !cpu_ns || !filt || !cnn) {
        fail("out of memory");
        goto out;
    }
    int64_t score_sum = 0;
    for (long k = 0; k < warmup + windows; k++) {
        const int16_t *x = x16 + (size_t)(k % n_in) * WIN * (size_t)n_ch;
        int64_t t0 = clock_ns(CLOCK_MONOTONIC), c0 = clock_ns(CLOCK_THREAD_CPUTIME_ID);
        if (filter_window(p, st, x, y16)) {
            fail("window %ld: a filter state reached 2^%d (decisions D37)", k, 61 - COEF_FRAC);
            goto out;
        }
        int64_t t1 = clock_ns(CLOCK_MONOTONIC);
        if (cnn_window(p, y16, r, sc)) {
            fail("window %ld: an accumulator or logit left int32 (N7)", k);
            goto out;
        }
        int64_t t2 = clock_ns(CLOCK_MONOTONIC), c2 = clock_ns(CLOCK_THREAD_CPUTIME_ID);
        score_sum += r->score;
        if (k >= warmup) {
            wall[k - warmup] = t2 - t0;
            cpu_ns[k - warmup] = c2 - c0;
            filt[k - warmup] = t1 - t0;
            cnn[k - warmup] = t2 - t1;
        }
    }
    printf("{\"program\": \"cnn_int\", \"arch_id\": %d, \"window_samples\": %d, "
           "\"profile_id\": %" PRIu32 ", \"n_channels\": %d, \"input_windows\": %ld, "
           "\"warmup\": %ld, \"windows\": %ld, \"cpu\": ",
           ARCH_ID, WIN, p->profile_id, n_ch, n_in, warmup, windows);
    if (cpu >= 0)
        printf("%ld", cpu);
    else
        printf("null");
    printf(", \"pinned\": %s, \"clock\": \"CLOCK_MONOTONIC\", \"compiler\": ",
           pinned ? "true" : "false");
    json_string(stdout, COMPILER);
    printf(", \"neon\": %s, \"score_sum\": %" PRId64, NEON ? "true" : "false", score_sum);
    json_array(stdout, "wall_ns", wall, windows);
    json_array(stdout, "cpu_ns", cpu_ns, windows);
    json_array(stdout, "filter_ns", filt, windows);
    json_array(stdout, "cnn_ns", cnn, windows);
    printf("}\n");
    status = EXIT_EXACT;
out:
    free(y16);
    free(st);
    free(r);
    free(sc);
    free(wall);
    free(cpu_ns);
    free(filt);
    free(cnn);
    free_job(&job);
    return status;
}

static int cmd_soak(int argc, char **argv)
{
    long windows, warmup, seconds, cpu;
    int i = parse_options(argc, argv, &windows, &warmup, &seconds, &cpu);
    if (i < 0 || argc - i != 2 || seconds < 1 || windows >= 0 || warmup >= 0) {
        fail("usage: cnn_int soak --seconds S [--cpu K] PROFILE INPUT");
        return EXIT_ERROR;
    }
    job_t job;
    if (load_job(argv[i], argv[i + 1], &job))
        return EXIT_ERROR;
    int pinned = pin_cpu(cpu);
    fstate_t *st = calloc(1, sizeof *st);
    result_t *r = malloc(sizeof *r);
    scratch_t *sc = malloc(sizeof *sc);
    int16_t *y16 = malloc(sizeof(int16_t) * WIN * MAX_CH);
    int status = EXIT_ERROR;
    if (pinned < 0 || !st || !r || !sc || !y16) {
        if (pinned >= 0)
            fail("out of memory");
        goto out;
    }
    const int n_ch = job.p->n_ch;
    const int64_t start = clock_ns(CLOCK_MONOTONIC), end = start + seconds * 1000000000LL;
    int64_t now = start;
    long k = 0;
    while (now < end) {
        const int16_t *x = job.x16 + (size_t)(k % job.n_in) * WIN * (size_t)n_ch;
        if (filter_window(job.p, st, x, y16) || cnn_window(job.p, y16, r, sc)) {
            fail("window %ld: out of range (decisions D37, N7)", k);
            goto out;
        }
        k++;
        now = clock_ns(CLOCK_MONOTONIC);
    }
    printf("{\"program\": \"cnn_int\", \"mode\": \"soak\", \"profile_id\": %" PRIu32
           ", \"n_channels\": %d, \"cpu\": ",
           job.p->profile_id, n_ch);
    if (cpu >= 0)
        printf("%ld", cpu);
    else
        printf("null");
    printf(", \"pinned\": %s, \"windows\": %ld, \"seconds\": %.6f, \"windows_per_s\": %.3f}\n",
           pinned > 0 ? "true" : "false", k, (double)(now - start) / 1e9,
           (double)k * 1e9 / (double)(now - start));
    status = EXIT_EXACT;
out:
    free(st);
    free(r);
    free(sc);
    free(y16);
    free_job(&job);
    return status;
}

/* --------------------------------------------------------------------- main */

static int cmd_crc(int argc, char **argv)
{
    file_t f;
    if (argc != 1) {
        fail("usage: cnn_int crc FILE");
        return EXIT_ERROR;
    }
    if (read_file(argv[0], &f))
        return EXIT_ERROR;
    printf("0x%08" PRIX32 "\n", crc32_bytes(f.data, f.size));
    free(f.data);
    return EXIT_EXACT;
}

int main(int argc, char **argv)
{
    if (!shift_is_arithmetic()) {
        fail("this compiler's >> on negative integers is not arithmetic; N1 needs it");
        return EXIT_ERROR;
    }
    if (argc >= 2 && strcmp(argv[1], "test") == 0)
        return cmd_test(argc - 2, argv + 2);
    if (argc >= 2 && strcmp(argv[1], "bench") == 0)
        return cmd_bench(argc - 2, argv + 2);
    if (argc >= 2 && strcmp(argv[1], "soak") == 0)
        return cmd_soak(argc - 2, argv + 2);
    if (argc >= 2 && strcmp(argv[1], "crc") == 0)
        return cmd_crc(argc - 2, argv + 2);
    fail("usage: cnn_int test [--json FILE] SET_DIR... | bench --windows N --warmup N "
         "[--cpu K] PROFILE INPUT | soak --seconds S [--cpu K] PROFILE INPUT | crc FILE");
    return EXIT_ERROR;
}
