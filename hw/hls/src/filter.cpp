/* Per-channel filter and CNN input (SPEC.md, Task 7.5; N3, N4, H3).
 *
 * The loop runs over t and then over MAX_CH channel slots, one slot every 8 cycles; slots at
 * or above n_channels do nothing. A channel's state therefore comes round every MAX_CH
 * iterations, and the DEPENDENCE pragma tells the scheduler so: the three sections' long
 * recursion (four products deep) gets MAX_CH x 8 cycles instead of 8, and II = 8 lets the
 * sections share a few multipliers. Each input word holds two channels of one t, since
 * n_channels is even (H3).
 *
 * Per section, with R(p) = (p + 2^23) >> 24 (N1, N3):
 *     y  = sat40(R(b0 x) + s1)
 *     s1 = sat40(R(b1 x - a1 y) + s2)
 *     s2 = sat40(R(b2 x - a2 y))
 * and y feeds the next section. Then y16 = sat16(rshift_round(y, 16)) and
 * x8 = sat8(rshift_round(y16, input_shift)) (N4). With BYPASS_FILTER the input is y16 and
 * the state is left alone (D58).
 */
#include "accel_types.h"

/* R(p) of N3: rshift_round by the coefficient fraction. */
static fprod_t round_coef(fprod_t p) {
#pragma HLS INLINE
  const fprod_t half = fprod_t(1) << (COEF_FRAC - 1);
  return (p + half) >> COEF_FRAC;
}

ap_uint<8> filter_window(stream_t &s_in, stream_t &s_out, ap_uint<4> n_ch, bool bypass,
                         bool emit_x8, bool emit_y16, ap_uint<4> input_shift,
                         coef_t coef[2][FILTER_SECTIONS][FILTER_TERMS], ap_uint<1> bank,
                         fstate_t state[MAX_CH][FILTER_SECTIONS][2], act_t buf[PAR][BANK_DEPTH],
                         ap_uint<32> &last_y16, bool &have_last) {
#pragma HLS INLINE off
  coef_t cf[FILTER_SECTIONS][FILTER_TERMS];
#pragma HLS ARRAY_PARTITION variable = cf type = complete dim = 0
COEFS:
  for (int k = 0; k < FILTER_SECTIONS; k++) {
    for (int j = 0; j < FILTER_TERMS; j++) {
#pragma HLS PIPELINE II = 1
      cf[k][j] = coef[bank][k][j];
    }
  }

  const int n_words = int(n_ch) * WIN / 2; /* H3: two samples per word */
  int words = 0;
  ap_uint<32> in_word = 0;
  ap_uint<32> x8_word = 0;
  int x8_count = 0;
  ap_uint<16> y16_low = 0;
  bool early = false;   /* TLAST before the window's last word */
  bool missing = false; /* no TLAST on the window's last word */
  have_last = false;
  last_y16 = 0;

FILTER:
  for (int i = 0; i < WIN * MAX_CH; i++) {
#pragma HLS PIPELINE II = 8
#pragma HLS DEPENDENCE variable = state type = inter direction = RAW distance = MAX_CH dependent = true
    const int t = i / MAX_CH;
    const int ch = i % MAX_CH;
    if (ch < n_ch) {
      if ((ch & 1) == 0) {
        const word_t w = s_in.read();
        words++;
        in_word = w.data;
        const bool final_word = words == n_words;
        early = w.last && !final_word;
        missing = !w.last && final_word;
      }
      if (early) break;

      const ap_uint<16> raw = (ch & 1) ? in_word.range(31, 16) : in_word.range(15, 0);
      const sample_t x16 = raw;
      sample_t y16;
      if (bypass) {
        y16 = x16;
      } else {
        fstate_t x = fstate_t(x16) << STATE_FRAC;
      SECTIONS:
        for (int k = 0; k < FILTER_SECTIONS; k++) {
          const fstate_t s1 = state[ch][k][0];
          const fstate_t s2 = state[ch][k][1];
          const fprod_t yv = round_coef(cf[k][0] * x) + s1;
          const fstate_t y = sat_s<STATE_BITS>(yv);
          const fprod_t n1 = round_coef(cf[k][1] * x - cf[k][3] * y) + s2;
          const fprod_t n2 = round_coef(cf[k][2] * x - cf[k][4] * y);
          state[ch][k][0] = sat_s<STATE_BITS>(n1);
          state[ch][k][1] = sat_s<STATE_BITS>(n2);
          x = y;
        }
        y16 = sat_s<16>(rshift_round(x, STATE_FRAC));
      }
      const x8_t x8 = sat_s<8>(rshift_round(y16, input_shift));
      const int flat = ch * WIN + t; /* x8 is [c][t] (Task 7.5) */
      buf[flat % PAR][flat / PAR] = act_t(x8);

      if (emit_x8) { /* DEBUG_TAP: time-major, channel-minor, four per word */
        x8_word.range(8 * x8_count + 7, 8 * x8_count) = act_t(x8);
        if (x8_count == 3) {
          put_word(s_out, x8_word, false);
          x8_count = 0;
        } else {
          x8_count++;
        }
      }
      if (emit_y16) { /* FILTER_ONLY: as the input, two per word */
        const ap_uint<16> bits = y16;
        if ((ch & 1) == 0) {
          y16_low = bits;
        } else {
          const ap_uint<32> pair = (ap_uint<32>(bits) << 16) | ap_uint<32>(y16_low);
          if (t == WIN - 1 && ch == n_ch - 1) {
            last_y16 = pair; /* the caller sends it with TLAST */
            have_last = true;
          } else {
            put_word(s_out, pair, false);
          }
        }
      }
    }
  }
  if (early) return ERR_STREAM;
  if (missing) {
    drain(s_in);
    return ERR_STREAM;
  }
  return ERR_OK;
}
