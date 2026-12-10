/* Testbench of seizure_accel (SPEC.md, Task 7.8), for C simulation, RTL co-simulation and
 * the host C check (`make hls-host`).
 *
 *     tb_seizure_accel SET_DIR [SET_DIR ...]
 *
 * Each SET_DIR is a golden vector set (src/seizure/golden/vectors.py). Its window count,
 * channel count and profile come from the files themselves, so no JSON is parsed. In order:
 *
 *  1. Before any load, with the first set: INFER and FILTER_ONLY give error 7 and read the
 *     window up to TLAST; modes 6 and 7 give error 8 and read nothing.
 *  2. For each set: load its profile. For the first set, every loader error (H6 codes 1-6,
 *     the CRC case being one flipped byte) must leave the profile active; then error 5 (a
 *     channel count other than the profile's) and error 9 (an early and a missing TLAST).
 *  3. Five passes over every window, each starting with RESET_FILTER: INFER (scores), DEBUG_TAP
 *     (x8), DEBUG_LAYERS (every layer and g), FILTER_ONLY (y16), and a mixed pass that
 *     rotates through INFER, FEATURES, DEBUG_TAP, DEBUG_LAYERS and FILTER_ONLY, so the filter
 *     state must carry across modes (H2).
 *  4. Swap tests: the profile with its FC bias 1 raised by 1,000 under a new profile_id,
 *     10 windows (every score up by 1,000), back to the profile, 10 windows; and between
 *     consecutive sets, set k then set k+1, 10 windows each.
 *
 * Every call also checks the registers (status bits, score, profile_id, hw_version), that
 * TLAST is on the last output word only and that the input was read to its end. The
 * cycle registers are printed: the timestamp input is constant here, so they read 0.
 * Returns 0 only if everything is exact; the first mismatches are printed with set, pass,
 * window, tensor, index, expected and actual.
 */
#include <stdint.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "accel_types.h"

namespace {

typedef std::vector<uint32_t> Words;

const int REPORT_LIMIT = 10;
const int SWAP_WINDOWS = 10;
const int32_t SWAP_DELTA = 1000;
const int MIXED_MODES[5] = {MODE_INFER, MODE_FEATURES, MODE_DEBUG_TAP, MODE_DEBUG_LAYERS,
                            MODE_FILTER_ONLY};

long g_checks = 0;
long g_failures = 0;
int g_reported = 0;
ap_uint<64> g_timestamp = 0; /* the cycle counter, frozen in simulation */
uint32_t g_cycles_compute = 0;
uint32_t g_cycles_total = 0;

struct Set {
  std::string dir, name;
  Words blob, input, flags, y16, x8, layers;
  std::vector<int32_t> score;
  int n_ch;
  long windows;
  long in_words; /* per window: the H3 input, and FILTER_ONLY's output */
  long x8_words; /* per window: DEBUG_TAP's data words */
  uint32_t profile_id;
};

/* The IP's control state as the contract says it should be (H1). */
struct Model {
  bool loaded;
  uint32_t profile_id;
  bool alert;
  long settle;
  int32_t score;
};

struct Call {
  Words out;
  bool framing_ok; /* TLAST on the last output word and no other */
  bool consumed;   /* the input stream was read to its end */
  uint32_t status, cycles_compute, cycles_total, profile_id, hw_version;
  int32_t score;
};

std::string at_window(const std::string &set, const std::string &pass, long i) {
  char buf[256];
  std::snprintf(buf, sizeof buf, "%s %s window %ld", set.c_str(), pass.c_str(), i);
  return buf;
}

void report(const std::string &where, const std::string &what, long long expected,
            long long actual) {
  g_failures++;
  if (g_reported < REPORT_LIMIT) {
    std::printf("MISMATCH %s, %s: expected %lld (0x%llX), actual %lld (0x%llX)\n", where.c_str(),
                what.c_str(), expected, (unsigned long long)expected & 0xFFFFFFFFull, actual,
                (unsigned long long)actual & 0xFFFFFFFFull);
    if (++g_reported == REPORT_LIMIT) std::printf("(later mismatches are counted only)\n");
  }
}

void check(bool ok, const std::string &where, const std::string &what, long long expected,
           long long actual) {
  g_checks++;
  if (!ok) report(where, what, expected, actual);
}

void check_eq(const std::string &where, const std::string &what, long long expected,
              long long actual) {
  check(expected == actual, where, what, expected, actual);
}

/* ---- files ------------------------------------------------------------------------------ */

bool read_words(const std::string &path, Words &out) {
  std::ifstream f(path.c_str(), std::ios::binary);
  if (!f) {
    std::printf("ERROR: cannot read %s\n", path.c_str());
    return false;
  }
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (bytes.size() % 4 != 0) {
    std::printf("ERROR: %s is not a whole number of 32-bit words\n", path.c_str());
    return false;
  }
  out.resize(bytes.size() / 4);
  for (size_t i = 0; i < out.size(); i++) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(&bytes[4 * i]);
    out[i] = uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
  }
  return true;
}

uint32_t crc32(const Words &w, size_t n_words) { /* zlib's CRC-32, bit by bit */
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < n_words; i++) {
    for (int j = 0; j < 4; j++) {
      crc ^= (w[i] >> (8 * j)) & 0xFFu;
      for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
  }
  return ~crc;
}

bool sized(const std::string &dir, const char *file, const Words &w, long expected) {
  if (long(w.size()) == expected) return true;
  std::printf("ERROR: %s/%s holds %ld words, expected %ld\n", dir.c_str(), file, long(w.size()),
              expected);
  return false;
}

bool read_set(const std::string &dir, Set &s) {
  s.dir = dir;
  const size_t cut = dir.find_last_not_of('/');
  const std::string trimmed = dir.substr(0, cut + 1);
  s.name = trimmed.substr(trimmed.find_last_of('/') + 1);
  Words score_words;
  if (!read_words(dir + "/profile.bin", s.blob) || !read_words(dir + "/input.bin", s.input) ||
      !read_words(dir + "/flags.bin", s.flags) ||
      !read_words(dir + "/expected_y16.bin", s.y16) ||
      !read_words(dir + "/expected_x8.bin", s.x8) ||
      !read_words(dir + "/expected_layers.bin", s.layers) ||
      !read_words(dir + "/expected_score.bin", score_words))
    return false;
  if (long(s.blob.size()) < BLOB_MIN_WORDS || s.blob[0] != BLOB_MAGIC) {
    std::printf("ERROR: %s/profile.bin is not a profile blob\n", dir.c_str());
    return false;
  }
  if (s.blob[5] != ARCH_ID) {
    std::printf("ERROR: %s holds arch_id %u; this IP is built for arch_id %d\n", dir.c_str(),
                s.blob[5], ARCH_ID);
    return false;
  }
  if (crc32(s.blob, s.blob.size() - 1) != s.blob.back()) {
    std::printf("ERROR: %s/profile.bin fails the testbench's own CRC\n", dir.c_str());
    return false;
  }
  s.n_ch = int(s.blob[4]);
  s.profile_id = s.blob[3];
  if (s.n_ch < 2 || s.n_ch > MAX_CH || s.n_ch % 2 != 0) {
    std::printf("ERROR: %s has %d channels\n", dir.c_str(), s.n_ch);
    return false;
  }
  s.windows = long(s.flags.size());
  s.in_words = long(s.n_ch) * WIN / 2;
  s.x8_words = long(s.n_ch) * WIN / 4;
  if (s.windows < 1 || !sized(dir, "input.bin", s.input, s.windows * s.in_words) ||
      !sized(dir, "expected_y16.bin", s.y16, s.windows * s.in_words) ||
      !sized(dir, "expected_x8.bin", s.x8, s.windows * s.x8_words) ||
      !sized(dir, "expected_layers.bin", s.layers, s.windows * LAYER_DEBUG_WORDS) ||
      !sized(dir, "expected_score.bin", score_words, s.windows))
    return false;
  s.score.resize(score_words.size());
  for (size_t i = 0; i < score_words.size(); i++) s.score[i] = int32_t(score_words[i]);
  return true;
}

Words slice(const Words &w, long start, long count) {
  return Words(w.begin() + start, w.begin() + start + count);
}

/* ---- calls -------------------------------------------------------------------------------- */

/* One transaction: `in` goes to the input stream with TLAST on word `tlast_at` (none if
   it is out of range). */
Call run(int mode, int flags, int n_ch, int32_t thresh, const Words &in, long tlast_at) {
  stream_t s_in, s_out;
  for (size_t i = 0; i < in.size(); i++) {
    word_t w;
    w.data = in[i];
    w.keep = -1;
    w.strb = -1;
    w.last = long(i) == tlast_at ? 1 : 0;
    s_in.write(w);
  }
  ap_uint<32> status = 0, cycles_compute = 0, cycles_total = 0, profile_id = 0, hw_version = 0;
  ap_int<32> score = 0;
  seizure_accel(s_in, s_out, mode, flags, n_ch, thresh, status, score, cycles_compute,
                cycles_total, profile_id, hw_version, g_timestamp);
  Call c;
  c.consumed = s_in.empty();
  while (!s_in.empty()) s_in.read();
  c.framing_ok = !s_out.empty();
  while (!s_out.empty()) {
    const word_t w = s_out.read();
    c.out.push_back(w.data.to_uint());
    if ((w.last == 1) != s_out.empty()) c.framing_ok = false;
  }
  c.status = status.to_uint();
  c.score = score.to_int();
  c.cycles_compute = cycles_compute.to_uint();
  c.cycles_total = cycles_total.to_uint();
  c.profile_id = profile_id.to_uint();
  c.hw_version = hw_version.to_uint();
  return c;
}

uint32_t expected_status(const Model &m, int err) {
  uint32_t s = uint32_t(err) << STATUS_ERROR_SHIFT;
  if (m.loaded) s |= STATUS_LOADED;
  if (err != ERR_OK) s |= STATUS_FAILED;
  if (m.alert) s |= STATUS_ALERT;
  if (m.settle >= SETTLE_SAMPLES) s |= STATUS_SETTLED;
  return s;
}

void check_registers(const Call &c, const Model &m, int err, const std::string &where) {
  check_eq(where, "status register", expected_status(m, err), c.status);
  check_eq(where, "score register", m.score, c.score);
  check_eq(where, "profile_id register", m.loaded ? m.profile_id : 0, c.profile_id);
  check_eq(where, "hw_version register", HW_VERSION, c.hw_version);
  check(c.framing_ok, where, "TLAST on the last output word only", 1, 0);
  check(c.consumed, where, "input read to its end", 1, 0);
}

/* What output word `i` of a call in `mode` holds, for mismatch reports. */
std::string describe(int mode, long i, int n_ch) {
  char buf[160];
  if (mode == MODE_DEBUG_TAP && i < long(n_ch) * WIN / 4) {
    std::snprintf(buf, sizeof buf, "x8 word %ld (t %ld, channel %ld)", i, 4 * i / n_ch,
                  4 * i % n_ch);
  } else if (mode == MODE_FILTER_ONLY && i < long(n_ch) * WIN / 2) {
    std::snprintf(buf, sizeof buf, "y16 word %ld (t %ld, channel %ld)", i, 2 * i / n_ch,
                  2 * i % n_ch);
  } else if (mode == MODE_DEBUG_LAYERS && i < LAYER_DEBUG_WORDS) {
    const char *names[4] = {"conv1", "conv2", "conv3", "g"};
    const long words[4] = {L1_DEBUG_WORDS, L2_DEBUG_WORDS, L3_DEBUG_WORDS, G_WORDS};
    const long lengths[4] = {L1_LP, L2_LP, L3_LP, HEAD_CH};
    long k = 0, j = i;
    while (j >= words[k]) j -= words[k++];
    std::snprintf(buf, sizeof buf, "%s word %ld (channel %ld, t %ld)", names[k], j,
                  4 * j / lengths[k], 4 * j % lengths[k]);
  } else if (mode == MODE_FEATURES && i < G_WORDS) {
    std::snprintf(buf, sizeof buf, "g word %ld (g[%ld] to g[%ld])", i, 4 * i, 4 * i + 3);
  } else {
    std::snprintf(buf, sizeof buf, "word %ld (score, cycles_compute or status)", i);
  }
  return buf;
}

void compare(const Words &want, const Call &c, int mode, int n_ch, const std::string &where) {
  check_eq(where, "output word count", long(want.size()), long(c.out.size()));
  const size_t n = want.size() < c.out.size() ? want.size() : c.out.size();
  bool first = true;
  for (size_t i = 0; i < n; i++) {
    g_checks++;
    if (want[i] != c.out[i]) {
      if (first) report(where, describe(mode, long(i), n_ch), want[i], c.out[i]);
      else g_failures++;
      first = false;
    }
  }
}

void load(const Words &blob, uint32_t id, int expect_err, Model &m, const std::string &where) {
  const Call c = run(MODE_LOAD_PROFILE, 0, 0, 0, blob, long(blob.size()) - 1);
  if (expect_err == ERR_OK) {
    m.loaded = true;
    m.profile_id = id;
    m.alert = false;
  }
  compare(Words(1, expected_status(m, expect_err)), c, MODE_LOAD_PROFILE, 0, where);
  check_registers(c, m, expect_err, where);
}

/* One window in `mode`; `delta` is added to the expected score (the swap test). */
void window(const Set &s, Model &m, int mode, long i, int flags, const std::string &pass,
            int32_t delta = 0) {
  const std::string where = at_window(s.name, pass, i);
  const int32_t expected = s.score[i] + delta;
  /* Even windows sit one below the score (alert), odd ones at it (no alert): the bit must
     follow score > alert_thresh exactly. */
  const int32_t thresh = (i % 2 == 0 && expected > INT32_MIN) ? expected - 1 : expected;
  const Call c = run(mode, flags, s.n_ch, thresh, slice(s.input, i * s.in_words, s.in_words),
                     s.in_words - 1);
  if (flags & FLAG_RESET_FILTER) m.settle = 0;
  if (!(flags & FLAG_BYPASS_FILTER))
    m.settle = m.settle + WIN >= SETTLE_SAMPLES ? long(SETTLE_SAMPLES) : m.settle + WIN;
  Words want;
  if (mode == MODE_FEATURES) {
    const Words g = slice(s.layers, (i + 1) * LAYER_DEBUG_WORDS - G_WORDS, G_WORDS);
    want.insert(want.end(), g.begin(), g.end());
  } else if (mode == MODE_DEBUG_TAP) {
    want = slice(s.x8, i * s.x8_words, s.x8_words);
  } else if (mode == MODE_DEBUG_LAYERS) {
    want = slice(s.layers, i * LAYER_DEBUG_WORDS, LAYER_DEBUG_WORDS);
  } else if (mode == MODE_FILTER_ONLY) {
    want = slice(s.y16, i * s.in_words, s.in_words);
  }
  if (mode != MODE_FILTER_ONLY) {
    m.score = expected;
    m.alert = expected > thresh;
    want.push_back(uint32_t(expected));
    if (mode == MODE_INFER || mode == MODE_FEATURES) want.push_back(c.cycles_compute);
    g_cycles_compute = c.cycles_compute;
    g_cycles_total = c.cycles_total;
  }
  compare(want, c, mode, s.n_ch, where);
  check_registers(c, m, ERR_OK, where);
}

void pass(const Set &s, Model &m, const char *name, int mode /* -1: mixed */) {
  const long before = g_failures;
  for (long i = 0; i < s.windows; i++) {
    const int flags = int(s.flags[i]) | (i == 0 ? FLAG_RESET_FILTER : 0);
    window(s, m, mode >= 0 ? mode : MIXED_MODES[i % 5], i, flags, name);
  }
  std::printf("%-8s %-13s %4ld windows  %s\n", s.name.c_str(), name, s.windows,
              g_failures == before ? "exact" : "MISMATCH");
}

/* ---- negative tests and swaps ----------------------------------------------------------- */

void error_call(const Set &s, Model &m, int mode, int flags, int n_ch, const Words &in,
                long tlast_at, int err, const Words &data_before, const std::string &where) {
  const Call c = run(mode, flags, n_ch, 0, in, tlast_at);
  Words want = data_before;
  want.push_back(expected_status(m, err));
  compare(want, c, mode, s.n_ch, where);
  check_registers(c, m, err, where);
}

void before_load(const Set &s, Model &m) {
  const long before = g_failures;
  const Words win = slice(s.input, 0, s.in_words);
  error_call(s, m, MODE_INFER, FLAG_RESET_FILTER, s.n_ch, win, s.in_words - 1, ERR_NO_PROFILE,
             Words(), "INFER before any load");
  error_call(s, m, MODE_FILTER_ONLY, 0, s.n_ch, win, s.in_words - 1, ERR_NO_PROFILE, Words(),
             "FILTER_ONLY before any load");
  error_call(s, m, 6, 0, s.n_ch, Words(), -1, ERR_MODE, Words(), "mode 6");
  error_call(s, m, 7, 0, s.n_ch, Words(), -1, ERR_MODE, Words(), "mode 7");
  std::printf("%-8s %-13s %s\n", s.name.c_str(), "before load",
              g_failures == before ? "errors 7 and 8 as expected" : "MISMATCH");
}

/* The set's profile is still the active one: two windows from a reset. */
void still_active(const Set &s, Model &m, const std::string &after) {
  const long n = s.windows < 2 ? s.windows : 2;
  for (long i = 0; i < n; i++)
    window(s, m, MODE_INFER, i, int(s.flags[i]) | (i == 0 ? FLAG_RESET_FILTER : 0),
           "after " + after);
}

void after_load(const Set &s, Model &m) {
  const long before = g_failures;
  struct Bad {
    const char *name;
    Words blob;
    int err;
  };
  std::vector<Bad> bad;
  Words b = s.blob;
  b[0] ^= 0x100u;
  bad.push_back(Bad{"bad magic", b, ERR_MAGIC});
  bad.push_back(Bad{"one zero word", Words(1, 0u), ERR_MAGIC});
  bad.push_back(Bad{"magic alone", Words(1, BLOB_MAGIC), ERR_LENGTH});
  b = s.blob;
  b[1] = 2;
  bad.push_back(Bad{"bad version", b, ERR_VERSION});
  b = s.blob;
  b.pop_back();
  bad.push_back(Bad{"one word short", b, ERR_LENGTH});
  b = s.blob;
  b.push_back(0);
  bad.push_back(Bad{"one word long", b, ERR_LENGTH});
  b = s.blob;
  b[5] = ARCH_ID + 1;
  bad.push_back(Bad{"other arch_id", b, ERR_ARCH});
  b = s.blob;
  b[4] = 3;
  bad.push_back(Bad{"3 channels", b, ERR_CHANNELS});
  b = s.blob;
  b[4] = s.n_ch == 4 ? 8 : 4;
  bad.push_back(Bad{"channels that do not fit total_words", b, ERR_LENGTH});
  b = s.blob;
  b[100] ^= 0x00FF0000u; /* one byte of the body, every bit flipped */
  bad.push_back(Bad{"one flipped byte", b, ERR_CRC});
  for (size_t k = 0; k < bad.size(); k++) {
    load(bad[k].blob, 0, bad[k].err, m, std::string("load with ") + bad[k].name);
    still_active(s, m, bad[k].name);
  }

  const Words win = slice(s.input, 0, s.in_words);
  const int wrong = s.n_ch == 2 ? 4 : s.n_ch - 2;
  error_call(s, m, MODE_INFER, FLAG_RESET_FILTER, wrong, win, s.in_words - 1, ERR_CHANNELS,
             Words(), "INFER with the wrong n_channels");

  /* Stream errors: the filter ran (and reset), so the settle count restarts. */
  const int flags0 = int(s.flags[0]) | FLAG_RESET_FILTER;
  m.settle = 0;
  error_call(s, m, MODE_INFER, flags0, s.n_ch, slice(win, 0, 10), 9, ERR_STREAM, Words(),
             "INFER with TLAST on word 9");
  Words longer = win;
  longer.push_back(0);
  longer.push_back(0);
  error_call(s, m, MODE_INFER, flags0, s.n_ch, longer, long(longer.size()) - 1, ERR_STREAM,
             Words(), "INFER with no TLAST on the last word");
  /* DEBUG_TAP streams x8 as it goes: the words of the 19 whole input words, then status. */
  error_call(s, m, MODE_DEBUG_TAP, flags0, s.n_ch, slice(win, 0, 20), 19, ERR_STREAM,
             slice(s.x8, 0, 19 * 2 / 4), "DEBUG_TAP with TLAST on word 19");
  /* FILTER_ONLY with no TLAST: the whole y16 window, the last word with TLAST, error 9. */
  {
    const std::string where = "FILTER_ONLY with no TLAST on the last word";
    const Call c = run(MODE_FILTER_ONLY, flags0, s.n_ch, 0, longer, long(longer.size()) - 1);
    compare(slice(s.y16, 0, s.in_words), c, MODE_FILTER_ONLY, s.n_ch, where);
    check_registers(c, m, ERR_STREAM, where);
  }
  std::printf("%-8s %-13s %s\n", s.name.c_str(), "error tests",
              g_failures == before ? "errors 1-6, 5 and 9 as expected; profile kept"
                                   : "MISMATCH");
}

void swap_derived(const Set &s, Model &m) {
  const long before = g_failures;
  const long n = s.windows < SWAP_WINDOWS ? s.windows : SWAP_WINDOWS;
  for (long i = 0; i < n; i++) { /* a score of +-2^30 or more could saturate */
    if (s.score[i] >= (1L << 30) || s.score[i] <= -(1L << 30)) {
      report(s.name + " swap", "a score the swap test can shift exactly", 0, s.score[i]);
      return;
    }
  }
  Words b = s.blob;
  const size_t bias1 = b.size() - 2; /* fc biases are the two words before the CRC (H4) */
  b[bias1] = uint32_t(int32_t(b[bias1]) + SWAP_DELTA);
  b[3] = s.profile_id ^ 0x80000000u;
  b.back() = crc32(b, b.size() - 1);
  load(b, b[3], ERR_OK, m, s.name + " load of the shifted profile");
  for (long i = 0; i < n; i++)
    window(s, m, MODE_INFER, i, int(s.flags[i]) | (i == 0 ? FLAG_RESET_FILTER : 0),
           "shifted profile", SWAP_DELTA);
  load(s.blob, s.profile_id, ERR_OK, m, s.name + " reload");
  for (long i = 0; i < n; i++)
    window(s, m, MODE_INFER, i, int(s.flags[i]) | (i == 0 ? FLAG_RESET_FILTER : 0),
           "after the swap back");
  std::printf("%-8s %-13s %4ld windows each way  %s\n", s.name.c_str(), "swap", n,
              g_failures == before ? "exact" : "MISMATCH");
}

void swap_sets(const Set &a, const Set &b, Model &m) {
  const long before = g_failures;
  const Set *sets[2] = {&a, &b};
  for (int k = 0; k < 2; k++) {
    const Set &s = *sets[k];
    load(s.blob, s.profile_id, ERR_OK, m, "swap: load " + s.name);
    const long n = s.windows < SWAP_WINDOWS ? s.windows : SWAP_WINDOWS;
    for (long i = 0; i < n; i++)
      window(s, m, MODE_INFER, i, int(s.flags[i]) | (i == 0 ? FLAG_RESET_FILTER : 0), "swap");
  }
  std::printf("%-8s %-13s %s -> %s  %s\n", b.name.c_str(), "swap", a.name.c_str(),
              b.name.c_str(), g_failures == before ? "exact" : "MISMATCH");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: %s SET_DIR [SET_DIR ...]\n", argv[0]);
    return 2;
  }
  std::vector<Set> sets(argc - 1);
  for (int k = 1; k < argc; k++)
    if (!read_set(argv[k], sets[k - 1])) return 2;

  Model m = {false, 0, false, 0, 0};
  before_load(sets[0], m);
  for (size_t k = 0; k < sets.size(); k++) {
    const Set &s = sets[k];
    if (k > 0) swap_sets(sets[k - 1], s, m);
    load(s.blob, s.profile_id, ERR_OK, m, s.name + " load");
    if (k == 0) after_load(s, m);
    pass(s, m, "INFER", MODE_INFER);
    pass(s, m, "DEBUG_TAP", MODE_DEBUG_TAP);
    pass(s, m, "DEBUG_LAYERS", MODE_DEBUG_LAYERS);
    pass(s, m, "FILTER_ONLY", MODE_FILTER_ONLY);
    pass(s, m, "mixed modes", -1);
    swap_derived(s, m);
  }
  std::printf("cycles_compute %u, cycles_total %u (the timestamp is constant in simulation)\n",
              g_cycles_compute, g_cycles_total);
  std::printf("%ld checks, %ld mismatches: %s\n", g_checks, g_failures,
              g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
