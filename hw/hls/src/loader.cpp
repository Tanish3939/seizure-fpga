/* Profile loader (SPEC.md, Task 7.4; H4, H6).
 *
 * Reads one blob up to TLAST into the inactive weight bank, updating a table-driven CRC-32
 * word by word, and checks it in the order blob.unpack does: magic (1), version (2), length
 * (3), arch_id against the compiled ARCH_ID (4), n_channels in {2, 4, 6, 8} (5), total_words
 * against the layout (3), then the CRC (6). The caller flips the active bank only on ERR_OK,
 * so a bad blob never disturbs the running profile. Like the golden unpack, the loader does
 * not range-check input_shift, the layer shifts or the coefficients: only a broken packer
 * makes those wrong, and blob.validate catches it on the host.
 */
#include "accel_types.h"

/* zlib's CRC-32 table: reflected polynomial 0xEDB88320. */
static const unsigned CRC_TABLE[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu,
    0xE963A535u, 0x9E6495A3u, 0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u,
    0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u, 0x1DB71064u, 0x6AB020F2u,
    0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u,
    0xFA0F3D63u, 0x8D080DF5u, 0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u,
    0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu, 0x35B5A8FAu, 0x42B2986Cu,
    0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u,
    0xCFBA9599u, 0xB8BDA50Fu, 0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u,
    0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du, 0x76DC4190u, 0x01DB7106u,
    0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du,
    0x91646C97u, 0xE6635C01u, 0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu,
    0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u, 0x65B0D9C6u, 0x12B7E950u,
    0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u,
    0xA4D1C46Du, 0xD3D6F4FBu, 0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u,
    0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u, 0x5005713Cu, 0x270241AAu,
    0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u,
    0xB7BD5C3Bu, 0xC0BA6CADu, 0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au,
    0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u, 0xE3630B12u, 0x94643B84u,
    0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu,
    0x196C3671u, 0x6E6B06E7u, 0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu,
    0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u, 0xD6D6A3E8u, 0xA1D1937Eu,
    0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u,
    0x316E8EEFu, 0x4669BE79u, 0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u,
    0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu, 0xC5BA3BBEu, 0xB2BD0B28u,
    0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu,
    0x72076785u, 0x05005713u, 0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u,
    0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u, 0x86D3D2D4u, 0xF1D4E242u,
    0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u,
    0x616BFFD3u, 0x166CCF45u, 0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u,
    0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu, 0xAED16A4Au, 0xD9D65ADCu,
    0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u,
    0x54DE5729u, 0x23D967BFu, 0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u,
    0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};

ap_uint<32> crc32_byte(ap_uint<32> crc, ap_uint<8> byte) {
#pragma HLS INLINE
  const ap_uint<8> low = crc;
  const ap_uint<8> index = low ^ byte;
  return ap_uint<32>(CRC_TABLE[index]) ^ (crc >> 8);
}

static bool allowed_channels(ap_uint<32> n) { return n == 2 || n == 4 || n == 6 || n == 8; }

/* Body sections after the header and filter, in blob order (H4). */
const int SEC_W1 = 0, SEC_B1 = 1, SEC_W2 = 2, SEC_B2 = 3, SEC_W3 = 4, SEC_B3 = 5;
const int SEC_WFC = 6, SEC_BFC = 7, SEC_DONE = 8;

ap_uint<8> load_profile(stream_t &s_in, ap_uint<1> bank, ap_uint<32> prof_id[2],
                        ap_uint<4> prof_nch[2], ap_uint<4> prof_ishift[2],
                        ap_uint<5> prof_shift[2][3],
                        coef_t coef[2][FILTER_SECTIONS][FILTER_TERMS],
                        weight_t w1[2][L1_COUT][L1_CIN][L1_K], acc_t b1[2][L1_COUT],
                        weight_t w2[2][L2_COUT][L2_CIN][L2_K], acc_t b2[2][L2_COUT],
                        weight_t w3[2][L3_COUT][L3_CIN][L3_K], acc_t b3[2][L3_COUT],
                        weight_t wfc[2][N_CLASSES][HEAD_CH], acc_t bfc[2][N_CLASSES]) {
#pragma HLS INLINE off
  ap_uint<32> crc = 0xFFFFFFFFu;
  ap_uint<32> prev = 0; /* the latest word: in the CRC once a later word shows it was not last */
  ap_uint<32> magic = 0, version = 0, total = 0, n_ch = 0, arch = 0;
  ap_uint<4> nch4 = 0;  /* n_ch's low bits: enough whenever body_ok */
  int n = 0;            /* words received */
  bool last = false;
  bool body_ok = false; /* arch_id and n_channels fix the layout, so the body can be stored */
  int fs = 0, ft = 0;   /* filter section and term of the next coefficient word */
  int sec = SEC_W1;     /* body section */
  int pos = 0;          /* word within the section */
  int sec_words = 0;    /* words in the section */
  int sec_values = 0;   /* int8 values in a weight section; the rest of its last word is padding */
  int sec_cin = 0, sec_k = 0;
  int v = 0;            /* value within a weight section */
  int o = 0, c = 0, k = 0;

LOAD:
  while (!last) {
#pragma HLS PIPELINE II = 4
#pragma HLS LOOP_TRIPCOUNT min = BLOB_MIN_WORDS max = BLOB_MAX_WORDS
    const word_t w = s_in.read();
    const ap_uint<32> d = w.data;
    last = w.last;
    if (n > 0) {
    CRC:
      for (int j = 0; j < 4; j++) crc = crc32_byte(crc, prev.range(8 * j + 7, 8 * j));
    }
    prev = d;

    if (n == 0) {
      magic = d;
    } else if (n == 1) {
      version = d;
    } else if (n == 2) {
      total = d;
    } else if (n == 3) {
      prof_id[bank] = d;
    } else if (n == 4) {
      n_ch = d;
      nch4 = d;
      prof_nch[bank] = d;
    } else if (n == 5) {
      arch = d;
      body_ok = d == ARCH_ID && allowed_channels(n_ch);
      sec_values = L1_COUT * int(nch4) * L1_K;
      sec_words = packed_words(sec_values);
      sec_cin = nch4;
      sec_k = L1_K;
    } else if (n == 6) {
      prof_ishift[bank] = d;
    } else if (n == 7) {
      prof_shift[bank][0] = d.range(4, 0);
      prof_shift[bank][1] = d.range(12, 8);
      prof_shift[bank][2] = d.range(20, 16);
    } else if (n == 8) {
      /* default_alert_thresh is for the driver */
    } else if (n < BLOB_HEADER_WORDS + BLOB_FILTER_WORDS) {
      coef[bank][fs][ft] = d; /* int32 Q2.24 into 26 bits (N3) */
      if (ft == FILTER_TERMS - 1) {
        ft = 0;
        fs++;
      } else {
        ft++;
      }
    } else if (body_ok && sec != SEC_DONE) {
      if ((sec & 1) == 0) { /* weights: int8 [out][in][k], four per word, first in bits 7:0 */
      BYTES:
        for (int j = 0; j < 4; j++) {
          const weight_t byte = d.range(8 * j + 7, 8 * j);
          if (v < sec_values) {
            if (sec == SEC_W1) w1[bank][o][c][k] = byte;
            else if (sec == SEC_W2) w2[bank][o][c][k] = byte;
            else if (sec == SEC_W3) w3[bank][o][c][k] = byte;
            else wfc[bank][o][c] = byte;
            if (k == sec_k - 1) {
              k = 0;
              if (c == sec_cin - 1) {
                c = 0;
                o++;
              } else {
                c++;
              }
            } else {
              k++;
            }
          }
          v++;
        }
      } else { /* int32 biases */
        if (sec == SEC_B1) b1[bank][pos] = d;
        else if (sec == SEC_B2) b2[bank][pos] = d;
        else if (sec == SEC_B3) b3[bank][pos] = d;
        else bfc[bank][pos] = d;
      }
      if (pos == sec_words - 1) { /* next section */
        pos = 0;
        v = 0;
        o = 0;
        c = 0;
        k = 0;
        sec++;
        if (sec == SEC_B1) {
          sec_words = L1_COUT;
        } else if (sec == SEC_W2) {
          sec_values = L2_COUT * L2_CIN * L2_K;
          sec_words = packed_words(sec_values);
          sec_cin = L2_CIN;
          sec_k = L2_K;
        } else if (sec == SEC_B2) {
          sec_words = L2_COUT;
        } else if (sec == SEC_W3) {
          sec_values = L3_COUT * L3_CIN * L3_K;
          sec_words = packed_words(sec_values);
          sec_cin = L3_CIN;
          sec_k = L3_K;
        } else if (sec == SEC_B3) {
          sec_words = L3_COUT;
        } else if (sec == SEC_WFC) {
          sec_values = N_CLASSES * HEAD_CH;
          sec_words = packed_words(sec_values);
          sec_cin = HEAD_CH;
          sec_k = 1;
        } else if (sec == SEC_BFC) {
          sec_words = N_CLASSES;
        }
      } else {
        pos++;
      }
    }
    n++;
  }

  /* The checks, in blob.unpack's order. At least one word was read, so the empty blob of
     unpack's first check cannot arrive here. */
  const ap_uint<32> computed = ~crc; /* over every word but the last */
  if (magic != BLOB_MAGIC) return ERR_MAGIC;
  if (n < 2) return ERR_LENGTH;
  if (version != BLOB_VERSION) return ERR_VERSION;
  if (n < BLOB_MIN_WORDS) return ERR_LENGTH;
  if (total != ap_uint<32>(n)) return ERR_LENGTH;
  if (arch != ARCH_ID) return ERR_ARCH;
  if (!allowed_channels(n_ch)) return ERR_CHANNELS;
  if (total != ap_uint<32>(blob_words(int(nch4)))) return ERR_LENGTH;
  if (computed != prev) return ERR_CRC;
  return ERR_OK;
}
