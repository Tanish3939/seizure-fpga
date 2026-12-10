/* seizure_accel: the top function of the IP (SPEC.md, Task 7.3; H1-H6).
 *
 * One call is one transaction in one mode (H2). State lives in static storage across calls:
 * two weight banks with their profiles' header fields (H5), the active-bank index, the
 * profile-loaded flag, the filter state, the samples-since-reset counter, the alert bit and
 * the last score. A load writes the inactive bank and flips only when every check passes
 * (H4).
 *
 * Every call ends with exactly one word carrying TLAST, written in the last protocol region
 * below. On success it is the mode's last word (H2). On any error it is the status word,
 * after whatever data words the mode had already streamed, so the output never exceeds the
 * mode's length and the DMA always completes. Errors 5 and 7 read the input up to TLAST
 * first; error 8 reads nothing. A window with an early or missing TLAST is error 9 (H3).
 */
#include "accel_types.h"

static ap_uint<32> status_word(bool loaded, bool failed, bool alert, bool settled,
                               ap_uint<8> err) {
#pragma HLS INLINE
  ap_uint<32> s = 0;
  s[0] = loaded;
  s[1] = failed;
  s[2] = alert;
  s[3] = settled;
  s.range(15, STATUS_ERROR_SHIFT) = err;
  return s;
}

void seizure_accel(stream_t &s_in, stream_t &s_out, ap_uint<3> mode, ap_uint<8> flags,
                   ap_uint<4> n_channels, ap_int<32> alert_thresh, ap_uint<32> &status,
                   ap_int<32> &score, ap_uint<32> &cycles_compute, ap_uint<32> &cycles_total,
                   ap_uint<32> &profile_id, ap_uint<32> &hw_version,
                   volatile ap_uint<64> &timestamp) {
#pragma HLS INTERFACE mode = axis port = s_in
#pragma HLS INTERFACE mode = axis port = s_out
#pragma HLS INTERFACE mode = s_axilite port = mode bundle = control
#pragma HLS INTERFACE mode = s_axilite port = flags bundle = control
#pragma HLS INTERFACE mode = s_axilite port = n_channels bundle = control
#pragma HLS INTERFACE mode = s_axilite port = alert_thresh bundle = control
#pragma HLS INTERFACE mode = s_axilite port = status bundle = control
#pragma HLS INTERFACE mode = s_axilite port = score bundle = control
#pragma HLS INTERFACE mode = s_axilite port = cycles_compute bundle = control
#pragma HLS INTERFACE mode = s_axilite port = cycles_total bundle = control
#pragma HLS INTERFACE mode = s_axilite port = profile_id bundle = control
#pragma HLS INTERFACE mode = s_axilite port = hw_version bundle = control
#pragma HLS INTERFACE mode = s_axilite port = return bundle = control
#pragma HLS INTERFACE mode = ap_none port = timestamp

  /* H5: two weight banks, each one whole profile with its header fields (Task 7.4). */
  static ap_uint<32> prof_id[2];
  static ap_uint<4> prof_nch[2];
  static ap_uint<4> prof_ishift[2];
  static ap_uint<5> prof_shift[2][3];
  static coef_t coef[2][FILTER_SECTIONS][FILTER_TERMS];
  static weight_t w1[2][L1_COUT][L1_CIN][L1_K];
  static acc_t b1[2][L1_COUT];
  static weight_t w2[2][L2_COUT][L2_CIN][L2_K];
  static acc_t b2[2][L2_COUT];
  static weight_t w3[2][L3_COUT][L3_CIN][L3_K];
  static acc_t b3[2][L3_COUT];
  static weight_t wfc[2][N_CLASSES][HEAD_CH];
  static acc_t bfc[2][N_CLASSES];
  /* H5: the activation ping-pong buffers, ACT_BYTES each (Task 7.6). */
  static act_t bufA[PAR][BANK_DEPTH];
  static act_t bufB[PAR][BANK_DEPTH];
  /* H5: filter state per channel, 3 sections x (s1, s2) x 40 bits. */
  static fstate_t fstate[MAX_CH][FILTER_SECTIONS][2];
  /* Control state (Task 7.3). */
  static ap_uint<1> active = 0;
  static bool loaded = false;
  static ap_uint<32> settle = 0; /* samples filtered since the last reset, up to SETTLE_SAMPLES */
  static bool alert = false;
  static acc_t last_score = 0;
  static ap_uint<32> last_compute = 0;

  /* PAR weights per cycle: one wide word per (bank, group, input channel, tap). */
#pragma HLS ARRAY_RESHAPE variable = w1 type = cyclic factor = PAR dim = 2
#pragma HLS ARRAY_RESHAPE variable = w2 type = cyclic factor = PAR dim = 2
#pragma HLS ARRAY_RESHAPE variable = w3 type = cyclic factor = PAR dim = 2
#pragma HLS ARRAY_PARTITION variable = b1 type = cyclic factor = PAR dim = 2
#pragma HLS ARRAY_PARTITION variable = b2 type = cyclic factor = PAR dim = 2
#pragma HLS ARRAY_PARTITION variable = b3 type = cyclic factor = PAR dim = 2
#pragma HLS ARRAY_PARTITION variable = wfc type = complete dim = 2
#pragma HLS ARRAY_PARTITION variable = bfc type = complete dim = 2
#pragma HLS ARRAY_PARTITION variable = coef type = complete dim = 2
#pragma HLS ARRAY_PARTITION variable = coef type = complete dim = 3
#pragma HLS ARRAY_PARTITION variable = prof_shift type = complete dim = 2
  /* PAR activations per cycle: one wide word per row. */
#pragma HLS ARRAY_RESHAPE variable = bufA type = complete dim = 1
#pragma HLS ARRAY_RESHAPE variable = bufB type = complete dim = 1
  /* One small memory per (section, term), indexed by channel, so that the filter's
     DEPENDENCE distance applies to it. */
#pragma HLS ARRAY_PARTITION variable = fstate type = complete dim = 2
#pragma HLS ARRAY_PARTITION variable = fstate type = complete dim = 3
#pragma HLS BIND_STORAGE variable = fstate type = ram_2p impl = lutram

  ap_uint<64> t_start;
  {
#pragma HLS PROTOCOL fixed
    t_start = timestamp;
  }

  ap_uint<8> err = ERR_OK;
  ap_uint<32> final_word = 0; /* the call's last output word, sent with TLAST below */
  bool final_is_status = true;

  if (mode == MODE_LOAD_PROFILE) {
    const ap_uint<1> target = active ^ 1;
    err = load_profile(s_in, target, prof_id, prof_nch, prof_ishift, prof_shift, coef, w1, b1,
                       w2, b2, w3, b3, wfc, bfc);
    if (err == ERR_OK) {
      active = target;
      loaded = true;
      alert = false;
    }
  } else if (mode > MODE_FILTER_ONLY) {
    err = ERR_MODE;
  } else if (!loaded) {
    drain(s_in);
    err = ERR_NO_PROFILE;
  } else if (n_channels != prof_nch[active]) {
    drain(s_in);
    err = ERR_CHANNELS;
  } else {
    if (flags[0]) { /* RESET_FILTER */
    RESET_STATE:
      for (int c = 0; c < MAX_CH; c++) {
#pragma HLS PIPELINE II = 1
        for (int k = 0; k < FILTER_SECTIONS; k++) {
          fstate[c][k][0] = 0;
          fstate[c][k][1] = 0;
        }
      }
      settle = 0;
    }
    const bool bypass = flags[1]; /* BYPASS_FILTER */
    ap_uint<32> last_y16 = 0;
    bool have_last = false;
    err = filter_window(s_in, s_out, n_channels, bypass, mode == MODE_DEBUG_TAP,
                        mode == MODE_FILTER_ONLY, prof_ishift[active], coef, active, fstate,
                        bufA, last_y16, have_last);
    if (err != ERR_OK) {
      settle = 0; /* the signal broke: not settled until SETTLE_SAMPLES more */
    } else if (!bypass) {
      const ap_uint<32> next = settle + WIN;
      settle = next >= SETTLE_SAMPLES ? ap_uint<32>(SETTLE_SAMPLES) : next;
    }

    if (mode == MODE_FILTER_ONLY) {
      if (have_last) {
        final_word = last_y16;
        final_is_status = false;
      }
    } else if (err == ERR_OK) {
      act_t g[HEAD_CH];
#pragma HLS ARRAY_PARTITION variable = g type = complete
      ap_uint<64> c_start, c_end;
      {
#pragma HLS PROTOCOL fixed
        c_start = timestamp;
      }
      const acc_t z = cnn_window(s_out, mode == MODE_DEBUG_LAYERS, active, n_channels,
                                 prof_shift[active][0], prof_shift[active][1],
                                 prof_shift[active][2], bufA, bufB, w1, b1, w2, b2, w3, b3,
                                 wfc, bfc, g);
      {
#pragma HLS PROTOCOL fixed
        c_end = timestamp;
      }
      last_score = z;
      last_compute = c_end - c_start;
      alert = z > alert_thresh;

      if (mode == MODE_FEATURES) { /* g, four per word, then score and cycles */
        ap_uint<32> word = 0;
      FEATURES:
        for (int c = 0; c < HEAD_CH; c++) {
#pragma HLS PIPELINE II = 1
          word.range(8 * (c % 4) + 7, 8 * (c % 4)) = g[c];
          if (c % 4 == 3 || c == HEAD_CH - 1) {
            put_word(s_out, word, false);
            word = 0;
          }
        }
      }
      if (mode == MODE_INFER || mode == MODE_FEATURES) {
        put_word(s_out, ap_uint<32>(z), false);
        final_word = last_compute;
      } else { /* DEBUG_TAP and DEBUG_LAYERS end with the score */
        final_word = ap_uint<32>(z);
      }
      final_is_status = false;
    }
  }

  const bool settled = settle >= SETTLE_SAMPLES;
  const ap_uint<32> st = status_word(loaded, err != ERR_OK, alert, settled, err);
  if (final_is_status) final_word = st;
  ap_uint<64> t_end;
  {
#pragma HLS PROTOCOL fixed
    put_word(s_out, final_word, true);
    t_end = timestamp;
  }

  status = st;
  score = last_score;
  cycles_compute = last_compute;
  cycles_total = t_end - t_start;
  profile_id = loaded ? prof_id[active] : ap_uint<32>(0);
  hw_version = HW_VERSION;
}
