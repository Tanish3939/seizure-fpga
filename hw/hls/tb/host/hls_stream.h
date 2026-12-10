/* Host stand-in for Vitis HLS's hls_stream.h, for `make hls-host` on machines without
 * Vitis (decisions). It has only what the seizure_accel sources and testbench use. Reading
 * an empty stream is where the RTL would hang, so it stops the run. Vitis builds use the
 * real header: run_hls.tcl never adds this directory to the include path.
 */
#ifndef SEIZURE_HOST_HLS_STREAM_H
#define SEIZURE_HOST_HLS_STREAM_H

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>

namespace hls {

template <typename T>
class stream {
 public:
  stream() : name_("stream") {}
  explicit stream(const char *name) : name_(name) {}

  void write(const T &v) { q_.push_back(v); }
  T read() {
    if (q_.empty()) {
      std::fprintf(stderr, "hls::stream %s: read while empty; the RTL would hang here\n",
                   name_.c_str());
      std::abort();
    }
    T v = q_.front();
    q_.pop_front();
    return v;
  }
  bool read_nb(T &v) {
    if (q_.empty()) return false;
    v = read();
    return true;
  }
  bool empty() const { return q_.empty(); }
  bool full() const { return false; }
  std::size_t size() const { return q_.size(); }
  void operator<<(const T &v) { write(v); }
  void operator>>(T &v) { v = read(); }

 private:
  stream(const stream &);            /* not copyable, as in Vitis */
  stream &operator=(const stream &);
  std::string name_;
  std::deque<T> q_;
};

}  // namespace hls

#endif /* SEIZURE_HOST_HLS_STREAM_H */
