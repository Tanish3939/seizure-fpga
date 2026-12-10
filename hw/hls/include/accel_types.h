/* Types, constants and internal interfaces of the seizure_accel IP (SPEC.md, Tasks 7.2-7.6).
 *
 * The numbers come from accel_params.h, which hw/scripts/gen_params.py writes from the
 * config (Task 7.1). The arithmetic follows the numeric contract (N1-N7) and the streams,
 * registers and blob follow the hardware interface contract (H1-H6) exactly: the golden
 * model in src/seizure/golden/ is the truth (R8).
 *
 * Activation buffers (H5): two ping-pong buffers of ACT_BYTES bytes, each PAR lanes of
 * BANK_DEPTH bytes, so that a convolution reads PAR weights and writes PAR outputs per cycle:
 *   - x8, the CNN input, is [c][t]: flat index c*WIN + t, lane flat % PAR, row flat / PAR
 *     (Task 7.5);
 *   - output channel o of a layer, at time t, is in lane o % PAR, row (o / PAR) * L + t,
 *     where L is the tensor's length (Task 7.6).
 */
#ifndef ACCEL_TYPES_H
#define ACCEL_TYPES_H

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>

#include "accel_params.h"

/* ---- Task 7.2: types ------------------------------------------------------------------ */

typedef ap_int<16> sample_t;          /* int16 samples and y16 (N2, N4) */
typedef ap_int<8> x8_t;               /* the CNN input, int8 (N4) */
typedef ap_uint<8> act_t;             /* uint8 activations (N5); the buffers hold x8 as its byte */
typedef ap_int<8> weight_t;           /* int8 weights in [-127, 127] (N5) */
typedef ap_int<32> acc_t;             /* accumulators, biases and logits (N5-N7) */
typedef ap_int<COEF_BITS> coef_t;     /* Q2.24 filter coefficients (N3) */
typedef ap_int<STATE_BITS> fstate_t;  /* filter state, saturating (N3) */
typedef ap_int<FPROD_BITS> fprod_t;   /* filter products and sums (N3) */
typedef ap_axiu<32, 0, 0, 0> word_t;  /* one AXI4-Stream word */
typedef hls::stream<word_t> stream_t;

/* ---- H2 modes, H1 flags and status bits, H6 error codes ------------------------------- */

const int MODE_LOAD_PROFILE = 0;
const int MODE_INFER = 1;
const int MODE_FEATURES = 2;
const int MODE_DEBUG_TAP = 3;
const int MODE_DEBUG_LAYERS = 4;
const int MODE_FILTER_ONLY = 5;

const int FLAG_RESET_FILTER = 1;   /* bit0: zero all filter state first */
const int FLAG_BYPASS_FILTER = 2;  /* bit1: input words are y16; the filter is skipped */

const int STATUS_LOADED = 1;       /* bit0: a profile is active */
const int STATUS_FAILED = 2;       /* bit1: the last call failed */
const int STATUS_ALERT = 4;        /* bit2: the last score > alert_thresh */
const int STATUS_SETTLED = 8;      /* bit3: SETTLE_SAMPLES filtered since the last reset */
const int STATUS_ERROR_SHIFT = 8;  /* bits 15:8: the error code */

const int ERR_OK = 0;
const int ERR_MAGIC = 1;
const int ERR_VERSION = 2;
const int ERR_LENGTH = 3;
const int ERR_ARCH = 4;
const int ERR_CHANNELS = 5;
const int ERR_CRC = 6;
const int ERR_NO_PROFILE = 7;
const int ERR_MODE = 8;
const int ERR_STREAM = 9;

/* ---- H4 profile blob ------------------------------------------------------------------ */

const unsigned BLOB_MAGIC = 0x31505A53u; /* the bytes "SZP1" */
const unsigned BLOB_VERSION = 1;
const int BLOB_HEADER_WORDS = 9;
const int FILTER_SECTIONS = 3;
const int FILTER_TERMS = 5; /* b0, b1, b2, a1, a2 */
const int BLOB_FILTER_WORDS = FILTER_SECTIONS * FILTER_TERMS;
const int BLOB_MIN_WORDS = BLOB_HEADER_WORDS + BLOB_FILTER_WORDS + 1;

/* Words holding n int8 values packed four per word, zero-padded. */
inline int packed_words(int n) { return (n + 3) / 4; }

/* Length of the blob of a profile with n_channels channels (H4): 2,155 words for v1 at 4. */
inline int blob_words(int n_channels) {
  return BLOB_HEADER_WORDS + BLOB_FILTER_WORDS                    /* header, filter */
         + packed_words(L1_COUT * n_channels * L1_K) + L1_COUT   /* conv1 */
         + packed_words(L2_COUT * L2_CIN * L2_K) + L2_COUT       /* conv2 */
         + packed_words(L3_COUT * L3_CIN * L3_K) + L3_COUT       /* conv3 */
         + packed_words(N_CLASSES * HEAD_CH) + N_CLASSES         /* fc */
         + 1;                                                    /* CRC */
}

/* ---- Tensor sizes ---------------------------------------------------------------------- */

const int L1_LP = L1_LOUT / L1_POOL; /* lengths after pooling */
const int L2_LP = L2_LOUT / L2_POOL;
const int L3_LP = L3_LOUT / L3_POOL;
/* DEBUG_LAYERS data words: each tensor channel-major, four per word, on a new word (H2, D51). */
const int L1_DEBUG_WORDS = (L1_COUT * L1_LP + 3) / 4;
const int L2_DEBUG_WORDS = (L2_COUT * L2_LP + 3) / 4;
const int L3_DEBUG_WORDS = (L3_COUT * L3_LP + 3) / 4;
const int G_WORDS = (HEAD_CH + 3) / 4;
const int LAYER_DEBUG_WORDS = L1_DEBUG_WORDS + L2_DEBUG_WORDS + L3_DEBUG_WORDS + G_WORDS;

/* ---- N1: rounding and saturation -------------------------------------------------------- */

/* rshift_round(v, s): (v + 2^(s-1)) >> s for s > 0 and v for s == 0, rounding half up with
   an arithmetic shift. One extra bit keeps the rounding term from overflowing; the result
   always fits W bits. */
template <int W>
inline ap_int<W> rshift_round(ap_int<W> v, ap_uint<6> s) {
  ap_int<W + 1> t = v;
  if (s != 0) {
    const ap_uint<6> below = s - 1;
    const ap_int<W + 1> half = ap_int<W + 1>(1) << below;
    t = (t + half) >> s;
  }
  return ap_int<W>(t);
}

/* sat(v, B, signed=True) for a W-bit value, W > B. */
template <int B, int W>
inline ap_int<B> sat_s(ap_int<W> v) {
  const ap_int<W> hi = (ap_int<W>(1) << (B - 1)) - 1;
  const ap_int<W> lo = -(ap_int<W>(1) << (B - 1));
  return v > hi ? ap_int<B>(hi) : (v < lo ? ap_int<B>(lo) : ap_int<B>(v));
}

/* sat(v, B, signed=False) for a W-bit value, W > B + 1. */
template <int B, int W>
inline ap_uint<B> sat_u(ap_int<W> v) {
  const ap_int<W> hi = (ap_int<W>(1) << B) - 1;
  return v < 0 ? ap_uint<B>(0) : (v > hi ? ap_uint<B>(hi) : ap_uint<B>(v));
}

/* ---- Streams ------------------------------------------------------------------------- */

/* Write one output word; `last` sets TLAST. */
inline void put_word(stream_t &s, ap_uint<32> data, bool last) {
  word_t w;
  w.data = data;
  w.keep = -1;
  w.strb = -1;
  w.last = last ? 1 : 0;
  s.write(w);
}

/* Read and discard words up to and including the one with TLAST. */
inline void drain(stream_t &s) {
  bool last = false;
DRAIN:
  while (!last) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 4096
    word_t w = s.read();
    last = w.last;
  }
}

/* ---- Internal interfaces ---------------------------------------------------------------- */

/* Task 7.4 (loader.cpp): read one blob up to TLAST into weight bank `bank` and check it as
   blob.unpack does (H4); return its H6 code. Only ERR_OK makes the bank usable. */
ap_uint<8> load_profile(stream_t &s_in, ap_uint<1> bank, ap_uint<32> prof_id[2],
                        ap_uint<4> prof_nch[2], ap_uint<4> prof_ishift[2],
                        ap_uint<5> prof_shift[2][3],
                        coef_t coef[2][FILTER_SECTIONS][FILTER_TERMS],
                        weight_t w1[2][L1_COUT][L1_CIN][L1_K], acc_t b1[2][L1_COUT],
                        weight_t w2[2][L2_COUT][L2_CIN][L2_K], acc_t b2[2][L2_COUT],
                        weight_t w3[2][L3_COUT][L3_CIN][L3_K], acc_t b3[2][L3_COUT],
                        weight_t wfc[2][N_CLASSES][HEAD_CH], acc_t bfc[2][N_CLASSES]);

/* zlib's CRC-32 register after one more byte (table-driven, reflected 0xEDB88320). The
   register starts at 0xFFFFFFFF; the CRC is its complement. */
ap_uint<32> crc32_byte(ap_uint<32> crc, ap_uint<8> byte);

/* Task 7.5 (filter.cpp): read one window (H3), filter it (N3) unless `bypass`, and write
   x8 (N4) into `buf`. DEBUG_TAP's x8 words and FILTER_ONLY's y16 words go to s_out as they
   are made, all but the last y16 word, which comes back in `last_y16` (with `have_last`)
   for the caller to send with TLAST. Returns ERR_OK, or ERR_STREAM for an early or a
   missing TLAST; after a missing TLAST it reads on up to TLAST. */
ap_uint<8> filter_window(stream_t &s_in, stream_t &s_out, ap_uint<4> n_ch, bool bypass,
                         bool emit_x8, bool emit_y16, ap_uint<4> input_shift,
                         coef_t coef[2][FILTER_SECTIONS][FILTER_TERMS], ap_uint<1> bank,
                         fstate_t state[MAX_CH][FILTER_SECTIONS][2], act_t buf[PAR][BANK_DEPTH],
                         ap_uint<32> &last_y16, bool &have_last);

/* Task 7.6 (cnn.cpp): run the three layers on the x8 window in bufA (N5), streaming each
   layer's output and g in DEBUG_LAYERS mode, then GAP and the FC layer (N6). Fills g and
   returns the score. */
acc_t cnn_window(stream_t &s_out, bool emit_layers, ap_uint<1> bank, ap_uint<4> n_ch,
                 ap_uint<5> shift1, ap_uint<5> shift2, ap_uint<5> shift3,
                 act_t bufA[PAR][BANK_DEPTH], act_t bufB[PAR][BANK_DEPTH],
                 weight_t w1[2][L1_COUT][L1_CIN][L1_K], acc_t b1[2][L1_COUT],
                 weight_t w2[2][L2_COUT][L2_CIN][L2_K], acc_t b2[2][L2_COUT],
                 weight_t w3[2][L3_COUT][L3_CIN][L3_K], acc_t b3[2][L3_COUT],
                 weight_t wfc[2][N_CLASSES][HEAD_CH], acc_t bfc[2][N_CLASSES],
                 act_t g[HEAD_CH]);

/* Task 7.3 (seizure_accel.cpp): the top function. `timestamp` is the free-running counter
   of hw/rtl/cycle_counter.v (Task 7.7); it is read more than once per call, so it is a
   volatile reference rather than the spec's by-value argument (decisions). */
void seizure_accel(stream_t &s_in, stream_t &s_out, ap_uint<3> mode, ap_uint<8> flags,
                   ap_uint<4> n_channels, ap_int<32> alert_thresh, ap_uint<32> &status,
                   ap_int<32> &score, ap_uint<32> &cycles_compute, ap_uint<32> &cycles_total,
                   ap_uint<32> &profile_id, ap_uint<32> &hw_version,
                   volatile ap_uint<64> &timestamp);

#endif /* ACCEL_TYPES_H */
