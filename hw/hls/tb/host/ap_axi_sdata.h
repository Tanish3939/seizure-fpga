/* Host stand-in for Vitis HLS's ap_axi_sdata.h, for `make hls-host` (decisions): an
 * AXI4-Stream word with TDATA, TKEEP, TSTRB and TLAST and no side channels, the only kind
 * the seizure_accel IP uses. Vitis builds use the real header.
 */
#ifndef SEIZURE_HOST_AP_AXI_SDATA_H
#define SEIZURE_HOST_AP_AXI_SDATA_H

#include <ap_int.h>

template <int D, int U, int TI, int TD>
struct ap_axiu {
  static_assert(U == 0 && TI == 0 && TD == 0, "the host stand-in has no TUSER, TID or TDEST");
  ap_uint<D> data;
  ap_uint<(D + 7) / 8> keep;
  ap_uint<(D + 7) / 8> strb;
  ap_uint<1> last;
};

#endif /* SEIZURE_HOST_AP_AXI_SDATA_H */
