/* CNN engine (SPEC.md, Task 7.6; N5, N6, N9).
 *
 * conv_layer computes PAR output channels per cycle: for each output position t, group of
 * PAR output channels, input channel and tap, it broadcasts one input value to PAR
 * multipliers fed by one wide weight word. The t, group, channel and tap loops are written
 * as one flattened loop with II = 1, so the pipeline fills once per layer, not once per
 * (t, group): the cycle count stays within a few hundred cycles of N9. Each accumulator
 * starts from its bias on the first (channel, tap) and is requantised on the last:
 *     acc = b + sum w a          (inputs outside [0, LIN) read as 0)
 *     q   = sat_u8(rshift_round(acc, s))
 * Max-pooling runs in place in a second short pass and drops any remainder. Then the head
 * (N6): g = sat_u8(rshift_round(sum_t a3, 5)), z = b_fc + W g, score = sat32(z1 - z0).
 *
 * Accumulators are 32 bits and wrap: N7 guarantees every final accumulator and logit fits
 * int32, and wrapping sums are exact modulo 2^32, so the result is the golden one.
 *
 * Buffers: input -> A, conv1 -> B, conv2 -> A, conv3 -> B (Task 7.6). In DEBUG_LAYERS mode
 * each tensor is streamed as soon as it is complete, before the next layer overwrites the
 * buffer it came from.
 */
#include "accel_types.h"

#if N_CLASSES != 2
#error "the score is z1 - z0 (N6): the head needs exactly two classes"
#endif

template <int CIN, int COUT, int K, int S, int D, int PAD, int LIN, int LOUT, bool X8_IN>
static void conv_layer(act_t in[PAR][BANK_DEPTH], act_t out[PAR][BANK_DEPTH],
                       weight_t w[2][COUT][CIN][K], acc_t b[2][COUT], ap_uint<1> bank,
                       int cin_runtime, ap_uint<5> shift) {
#pragma HLS INLINE off
  const int G = COUT / PAR;
  /* The first layer's input channels are the profile's (2 to MAX_CH); later layers' are fixed. */
  const int cin = X8_IN ? cin_runtime : CIN;
  const int trip_min = LOUT * G * (X8_IN ? 2 : CIN) * K;
  const int trip_max = LOUT * G * CIN * K;
  (void)trip_min; /* read only by the LOOP_TRIPCOUNT pragma */
  (void)trip_max;
  const int n = LOUT * G * cin * K;
  acc_t acc[PAR];
#pragma HLS ARRAY_PARTITION variable = acc type = complete
  int t = 0, g = 0, c = 0, k = 0;
CONV_MAC:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = trip_min max = trip_max
    const int idx = t * S + k * D - PAD;
    ap_int<9> a = 0; /* int8 x8 or uint8 activation */
    if (idx >= 0 && idx < LIN) {
      if (X8_IN) {
        const int flat = c * WIN + idx;
        const x8_t v = in[flat % PAR][flat / PAR];
        a = v;
      } else {
        a = in[c % PAR][(c / PAR) * LIN + idx];
      }
    }
    const bool first = c == 0 && k == 0;
    const bool last = c == cin - 1 && k == K - 1;
  LANES:
    for (int p = 0; p < PAR; p++) {
#pragma HLS UNROLL
      const ap_int<17> prod = w[bank][g * PAR + p][c][k] * a;
      acc[p] = (first ? b[bank][g * PAR + p] : acc[p]) + prod;
    }
    if (last) {
    REQUANT:
      for (int p = 0; p < PAR; p++) {
#pragma HLS UNROLL
        out[p][g * LOUT + t] = sat_u<8>(rshift_round(acc[p], shift));
      }
    }
    if (k == K - 1) {
      k = 0;
      if (c == cin - 1) {
        c = 0;
        if (g == G - 1) {
          g = 0;
          t++;
        } else {
          g++;
        }
      } else {
        c++;
      }
    } else {
      k++;
    }
  }
}

/* Max-pool in place: channel o, position j takes the largest of positions POOL j to
   POOL j + POOL - 1. Each write lands at or below every row still to be read. */
template <int COUT, int LOUT, int POOL>
static void max_pool(act_t buf[PAR][BANK_DEPTH]) {
#pragma HLS INLINE off
  const int G = COUT / PAR;
  const int LP = LOUT / POOL;
  act_t m[PAR];
#pragma HLS ARRAY_PARTITION variable = m type = complete
  int g = 0, s = 0, r = 0, j = 0;
POOL_PASS:
  for (int i = 0; i < G * LP * POOL; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = buf type = inter dependent = false
#pragma HLS DEPENDENCE variable = buf type = intra dependent = false
    for (int p = 0; p < PAR; p++) {
#pragma HLS UNROLL
      const act_t v = buf[p][g * LOUT + s];
      m[p] = (r == 0 || v > m[p]) ? v : m[p];
    }
    if (r == POOL - 1) {
      for (int p = 0; p < PAR; p++) {
#pragma HLS UNROLL
        buf[p][g * LP + j] = m[p];
      }
    }
    if (s == LP * POOL - 1) {
      s = 0;
      r = 0;
      j = 0;
      g++;
    } else {
      s++;
      if (r == POOL - 1) {
        r = 0;
        j++;
      } else {
        r++;
      }
    }
  }
}

/* Stream a [C][L] tensor channel-major, four uint8 values per word with the first in bits
   7:0, zero-padded to a word (H2 DEBUG_LAYERS, D51). */
template <int C, int L>
static void stream_tensor(stream_t &s_out, act_t buf[PAR][BANK_DEPTH]) {
#pragma HLS INLINE off
  ap_uint<32> word = 0;
  int c = 0, t = 0, j = 0;
STREAM_TENSOR:
  for (int i = 0; i < C * L; i++) {
#pragma HLS PIPELINE II = 1
    word.range(8 * j + 7, 8 * j) = buf[c % PAR][(c / PAR) * L + t];
    if (j == 3) {
      put_word(s_out, word, false);
      word = 0;
      j = 0;
    } else {
      j++;
    }
    if (t == L - 1) {
      t = 0;
      c++;
    } else {
      t++;
    }
  }
  if (j != 0) put_word(s_out, word, false);
}

/* GAP and the FC layer (N6); fills g and returns the score. */
static acc_t head(act_t buf[PAR][BANK_DEPTH], weight_t wfc[2][N_CLASSES][HEAD_CH],
                  acc_t bfc[2][N_CLASSES], ap_uint<1> bank, act_t g[HEAD_CH]) {
#pragma HLS INLINE off
  acc_t sum[HEAD_CH];
#pragma HLS ARRAY_PARTITION variable = sum type = complete
GAP_CLEAR:
  for (int c = 0; c < HEAD_CH; c++) {
#pragma HLS UNROLL
    sum[c] = 0;
  }
GAP_GROUPS:
  for (int gr = 0; gr < HEAD_CH / PAR; gr++) {
  GAP:
    for (int t = 0; t < HEAD_LEN; t++) {
#pragma HLS PIPELINE II = 1
      for (int p = 0; p < PAR; p++) {
#pragma HLS UNROLL
        sum[gr * PAR + p] += buf[p][gr * HEAD_LEN + t];
      }
    }
  }
GAP_SCALE:
  for (int c = 0; c < HEAD_CH; c++) {
#pragma HLS UNROLL
    g[c] = sat_u<8>(rshift_round(sum[c], HEAD_SHIFT));
  }
  acc_t z0 = bfc[bank][0];
  acc_t z1 = bfc[bank][1];
FC:
  for (int c = 0; c < HEAD_CH; c++) {
#pragma HLS PIPELINE II = 1
    const ap_int<9> gv = g[c];
    z0 += wfc[bank][0][c] * gv;
    z1 += wfc[bank][1][c] * gv;
  }
  const ap_int<33> diff = ap_int<33>(z1) - ap_int<33>(z0);
  return sat_s<32>(diff);
}

acc_t cnn_window(stream_t &s_out, bool emit_layers, ap_uint<1> bank, ap_uint<4> n_ch,
                 ap_uint<5> shift1, ap_uint<5> shift2, ap_uint<5> shift3,
                 act_t bufA[PAR][BANK_DEPTH], act_t bufB[PAR][BANK_DEPTH],
                 weight_t w1[2][L1_COUT][L1_CIN][L1_K], acc_t b1[2][L1_COUT],
                 weight_t w2[2][L2_COUT][L2_CIN][L2_K], acc_t b2[2][L2_COUT],
                 weight_t w3[2][L3_COUT][L3_CIN][L3_K], acc_t b3[2][L3_COUT],
                 weight_t wfc[2][N_CLASSES][HEAD_CH], acc_t bfc[2][N_CLASSES],
                 act_t g[HEAD_CH]) {
#pragma HLS INLINE off
  conv_layer<L1_CIN, L1_COUT, L1_K, L1_S, L1_D, L1_PAD, L1_LIN, L1_LOUT, true>(
      bufA, bufB, w1, b1, bank, n_ch, shift1);
  if (L1_POOL > 1) max_pool<L1_COUT, L1_LOUT, L1_POOL>(bufB);
  if (emit_layers) stream_tensor<L1_COUT, L1_LP>(s_out, bufB);

  conv_layer<L2_CIN, L2_COUT, L2_K, L2_S, L2_D, L2_PAD, L2_LIN, L2_LOUT, false>(
      bufB, bufA, w2, b2, bank, L2_CIN, shift2);
  if (L2_POOL > 1) max_pool<L2_COUT, L2_LOUT, L2_POOL>(bufA);
  if (emit_layers) stream_tensor<L2_COUT, L2_LP>(s_out, bufA);

  conv_layer<L3_CIN, L3_COUT, L3_K, L3_S, L3_D, L3_PAD, L3_LIN, L3_LOUT, false>(
      bufA, bufB, w3, b3, bank, L3_CIN, shift3);
  if (L3_POOL > 1) max_pool<L3_COUT, L3_LOUT, L3_POOL>(bufB);
  if (emit_layers) stream_tensor<L3_COUT, L3_LP>(s_out, bufB);

  const acc_t score = head(bufB, wfc, bfc, bank, g);
  if (emit_layers) {
    ap_uint<32> word = 0;
  G_WORDS_OUT:
    for (int c = 0; c < HEAD_CH; c++) {
#pragma HLS PIPELINE II = 1
      word.range(8 * (c % 4) + 7, 8 * (c % 4)) = g[c];
      if (c % 4 == 3 || c == HEAD_CH - 1) {
        put_word(s_out, word, false);
        word = 0;
      }
    }
  }
  return score;
}
