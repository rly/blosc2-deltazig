/*********************************************************************
  Delta along the first axis of each block, optionally a transform across each row, then zigzag
  (local prototype, not a registered Blosc filter).
  License: BSD 3-Clause (see LICENSE).

  For a block of shape (n0, n1, ..., nk) stored in C order, a row is the `stride` = n1 * ... * nk elements that share
  one index along the first axis. Each element is replaced by its difference from the element one row earlier; the
  first row is kept as is. Arithmetic wraps modulo 2^(8 * typesize), so the transform is exactly invertible for any
  input.

  `meta` selects what follows the difference:
    0  nothing.
    1  an integer Haar transform (the S-transform, a lifting scheme) across each row of differences, repeated on the
       low-pass half until one value is left. For a (time, channels) block, a signal shared by neighboring channels
       goes into a few low-pass values, and the other values hold differences between neighboring channels.
    2  a mean reference across each row of differences: element j of the row (j >= 1) is replaced by its difference
       from the mean of elements 0 to 2^m - 1, 2^m being the largest power of two that is at most j (the sum shifted
       right by m, which rounds toward minus infinity); element 0 is kept. For a (time, channels) block, this removes
       a signal shared by all channels, and adds to channel j at most 1 / (2^m) of the independent noise of the
       others, with 2^m > j / 2. The mean is computed only at powers of two, so the decoder needs no division.
    3  as 2, with a separate mean for each of 12 groups of elements, element j belonging to group (j mod 24) / 2
       and its index within the group taking the place of j. For a Neuropixels 1.0 probe whose 384 channels are
       stored in channel order, a group holds the 32 channels that are sampled at the same moment, which share noise
       picked up at that moment.
  Other values are rejected, so that data written by a later version with a new mode is not decoded wrongly.

  Finally every value is zigzag-encoded, so that small negative and positive values both become small unsigned values
  with zero high bytes, which a following byte shuffle and entropy coder store compactly.

  The block shape is read from the "b2nd" metalayer of the super-chunk. Without it, the filter fails: the stride
  is not stored in the chunk itself, so a chunk taken out of its B2ND array cannot be decoded correctly.
  Supported typesizes: 1, 2, 4, 8.

  Layout of a row after the Haar transform: a level of length n pairs elements (2j, 2j + 1) for j < m = n / 2 into a
  low value l = e + (h >> 1) and a high value h = o - e (e even, o odd, >> an arithmetic shift). High values go to
  positions [n - m, n), low values to [0, m), and an unpaired last element (n odd) to position m. The next level
  transforms the first m + (n & 1) positions.
**********************************************************************/

#include "deltazig.h"
#include "b2nd.h"

#include <stdlib.h>
#include <string.h>

enum { DELTAZIG_TIME = 0, DELTAZIG_TIME_HAAR = 1, DELTAZIG_TIME_MEAN = 2, DELTAZIG_TIME_SLOT_MEAN = 3 };
enum { SLOT_GROUPS = 12 };

/* Elements per row of a block, from the "b2nd" metalayer, or -1 if there is none. */
static int32_t block_stride(blosc2_schunk *schunk) {
  if (schunk == NULL) {
    return -1;
  }
  uint8_t *smeta;
  int32_t smeta_len;
  if (blosc2_meta_get(schunk, "b2nd", &smeta, &smeta_len) < 0) {
    return -1;
  }
  int8_t ndim;
  int64_t shape[B2ND_MAX_DIM];
  int32_t chunkshape[B2ND_MAX_DIM];
  int32_t blockshape[B2ND_MAX_DIM];
  int rc = b2nd_deserialize_meta(smeta, smeta_len, &ndim, shape, chunkshape, blockshape, NULL, NULL);
  free(smeta);
  if (rc < 0 || ndim < 1) {
    return -1;
  }
  int32_t stride = 1;
  for (int i = 1; i < ndim; ++i) {
    stride *= blockshape[i];
  }
  return stride;
}

/* Lengths of the Haar levels of a row of s elements; returns their number. */
static int haar_levels(int64_t s, int64_t *ns) {
  int L = 0;
  for (int64_t n = s; n >= 2; n = n / 2 + (n & 1)) {
    ns[L++] = n;
  }
  return L;
}

/* Time difference without Haar. Forward: zigzag(x[i] - x[i - s]); the first s items are zigzag(x[i]). Backward:
   running sums along the first axis. Stride 1 keeps the running sum in a register; other strides process one row of
   s items at a time, so the inner loop has no loop-carried dependency and can be vectorized.

   With Haar, each level is a separate function with restrict pointers to distinct buffers, so that the compiler can
   vectorize it with interleaving loads and stores. The forward transform fuses the time difference into the first
   level and writes zigzagged high values straight to the output; the backward transform unzigzags high values as it
   reads them and fuses the running sum into the last level. Low values pass between levels in two scratch buffers
   of s / 2 + 1 items. */
#define DELTAZIG_IMPL(U, S, BITS)                                                                       \
  static inline U zz_##BITS(U v) { return (U) ((v << 1) ^ (U) -(v >> (BITS - 1))); }                \
  static inline U unzz_##BITS(U u) { return (U) ((u >> 1) ^ (U) -(u & 1)); }                         \
  /* Arithmetic shift right by one, on the two's complement value held in U. */                     \
  static inline U asr1_##BITS(U v) { return (U) ((v >> 1) | (v & ((U) 1 << (BITS - 1)))); }          \
  static void fwd_##BITS(const uint8_t *in, uint8_t *out, int64_t n, int64_t s) {                    \
    const U *restrict x = (const U *) in;                                                            \
    U *restrict u = (U *) out;                                                                       \
    int64_t head = s < n ? s : n;                                                                    \
    for (int64_t i = 0; i < head; ++i) u[i] = zz_##BITS(x[i]);                                       \
    for (int64_t i = head; i < n; ++i) u[i] = zz_##BITS((U) (x[i] - x[i - s]));                      \
  }                                                                                                  \
  static void bwd_##BITS(const uint8_t *in, uint8_t *out, int64_t n, int64_t s) {                    \
    const U *restrict u = (const U *) in;                                                            \
    U *restrict x = (U *) out;                                                                       \
    if (s == 1) {                                                                                    \
      U acc = 0;                                                                                     \
      for (int64_t i = 0; i < n; ++i) { acc = (U) (acc + unzz_##BITS(u[i])); x[i] = acc; }           \
      return;                                                                                        \
    }                                                                                                \
    int64_t head = s < n ? s : n;                                                                    \
    for (int64_t i = 0; i < head; ++i) x[i] = unzz_##BITS(u[i]);                                     \
    int64_t r = head;                                                                                \
    for (; r + s <= n; r += s) {                                                                     \
      const U *restrict prev = x + r - s;                                                            \
      U *restrict cur = x + r;                                                                       \
      const U *restrict uu = u + r;                                                                  \
      for (int64_t j = 0; j < s; ++j) cur[j] = (U) (prev[j] + unzz_##BITS(uu[j]));                    \
    }                                                                                                \
    for (int64_t i = r; i < n; ++i) x[i] = (U) (x[i - s] + unzz_##BITS(u[i]));                       \
  }                                                                                                  \
  /* First forward level, on the difference of row x from row p (p NULL: from zero). */              \
  static void hfwd0_##BITS(const U *restrict x, const U *restrict p, U *restrict lo,                 \
                           U *restrict hi, int64_t m) {                                              \
    if (p) {                                                                                         \
      for (int64_t j = 0; j < m; ++j) {                                                              \
        U e = (U) (x[2 * j] - p[2 * j]), h = (U) (x[2 * j + 1] - p[2 * j + 1] - e);                  \
        hi[j] = zz_##BITS(h);                                                                        \
        lo[j] = (U) (e + asr1_##BITS(h));                                                            \
      }                                                                                              \
    } else {                                                                                         \
      for (int64_t j = 0; j < m; ++j) {                                                              \
        U e = x[2 * j], h = (U) (x[2 * j + 1] - e);                                                  \
        hi[j] = zz_##BITS(h);                                                                        \
        lo[j] = (U) (e + asr1_##BITS(h));                                                            \
      }                                                                                              \
    }                                                                                                \
  }                                                                                                  \
  static void hfwd_##BITS(const U *restrict a, U *restrict lo, U *restrict hi, int64_t m) {          \
    for (int64_t j = 0; j < m; ++j) {                                                                \
      U e = a[2 * j], h = (U) (a[2 * j + 1] - e);                                                    \
      hi[j] = zz_##BITS(h);                                                                          \
      lo[j] = (U) (e + asr1_##BITS(h));                                                              \
    }                                                                                                \
  }                                                                                                  \
  static void hbwd_##BITS(const U *restrict lo, const U *restrict hi, U *restrict a, int64_t m) {    \
    for (int64_t j = 0; j < m; ++j) {                                                                \
      U h = unzz_##BITS(hi[j]), e = (U) (lo[j] - asr1_##BITS(h));                                    \
      a[2 * j] = e;                                                                                  \
      a[2 * j + 1] = (U) (h + e);                                                                    \
    }                                                                                                \
  }                                                                                                  \
  /* Last backward level, adding row p (p NULL: nothing). */                                         \
  static void hbwd0_##BITS(const U *restrict lo, const U *restrict hi, const U *restrict p,          \
                           U *restrict x, int64_t m) {                                               \
    if (p) {                                                                                         \
      for (int64_t j = 0; j < m; ++j) {                                                              \
        U h = unzz_##BITS(hi[j]), e = (U) (lo[j] - asr1_##BITS(h));                                  \
        x[2 * j] = (U) (e + p[2 * j]);                                                               \
        x[2 * j + 1] = (U) (h + e + p[2 * j + 1]);                                                   \
      }                                                                                              \
    } else {                                                                                         \
      hbwd_##BITS(lo, hi, x, m);                                                                     \
    }                                                                                                \
  }                                                                                                  \
  static void hfwd_rows_##BITS(const uint8_t *in, uint8_t *out, int64_t rows, int64_t s, U *buf) {   \
    const U *x = (const U *) in;                                                                     \
    U *u = (U *) out;                                                                                \
    int64_t half = s / 2 + 1;                                                                        \
    for (int64_t r = 0; r < rows; ++r) {                                                             \
      const U *xr = x + r * s, *p = r ? xr - s : NULL;                                               \
      U *o = u + r * s, *lo = buf, *nx = buf + half;                                                 \
      int64_t n = s, m = n / 2;                                                                      \
      hfwd0_##BITS(xr, p, lo, o + (n - m), m);                                                       \
      if (n & 1) lo[m] = (U) (xr[n - 1] - (p ? p[n - 1] : 0));                                       \
      for (n = m + (n & 1); n >= 2; n = m + (n & 1)) {                                               \
        m = n / 2;                                                                                   \
        hfwd_##BITS(lo, nx, o + (n - m), m);                                                         \
        if (n & 1) nx[m] = lo[n - 1];                                                                \
        U *t = lo; lo = nx; nx = t;                                                                  \
      }                                                                                              \
      o[0] = zz_##BITS(lo[0]);                                                                       \
    }                                                                                                \
  }                                                                                                  \
  static void hbwd_rows_##BITS(const uint8_t *in, uint8_t *out, int64_t rows, int64_t s, U *buf) {   \
    const U *u = (const U *) in;                                                                     \
    U *x = (U *) out;                                                                                \
    int64_t half = s / 2 + 1, ns[64];                                                                \
    int L = haar_levels(s, ns);                                                                      \
    for (int64_t r = 0; r < rows; ++r) {                                                             \
      const U *ur = u + r * s;                                                                       \
      U *xr = x + r * s, *p = r ? xr - s : NULL, *lo = buf, *nx = buf + half;                        \
      lo[0] = unzz_##BITS(ur[0]);                                                                    \
      for (int k = L - 1; k >= 1; --k) {                                                             \
        int64_t n = ns[k], m = n / 2;                                                                \
        hbwd_##BITS(lo, ur + (n - m), nx, m);                                                        \
        if (n & 1) nx[n - 1] = lo[m];                                                                \
        U *t = lo; lo = nx; nx = t;                                                                  \
      }                                                                                              \
      int64_t n = ns[0], m = n / 2;                                                                  \
      hbwd0_##BITS(lo, ur + (n - m), p, xr, m);                                                      \
      if (n & 1) xr[n - 1] = (U) (lo[m] + (p ? p[n - 1] : 0));                                       \
    }                                                                                                \
  }                                                                                                  \
  /* Mean reference. The row is processed in tiles of P elements, element j of a tile being in group (j mod P) / W, \
     so a tile holds W elements of each group, and the element with index t * P + i is the (t * W + i mod W)-th of  \
     its group. In each group, the predictor of the k-th element is 0 for k = 0, and otherwise the sum of the       \
     group's first 2^m differences shifted right by m, 2^m being the largest power of two that is at most k. The    \
     first tile follows this rule element by element. From the second tile on, every group has received a multiple  \
     of W elements, W being a power of two, so the predictors change only after tiles that bring the count of each  \
     group to a power of two, and in between each tile is a loop without dependencies between its elements.         \
     Sums wrap like the data and are read as signed for the shift, so that encoder and decoder agree on any input. */\
  static void mean_row_##BITS(const U *restrict in, const U *restrict p, U *restrict out, int64_t s, int P, int W,  \
                              int forward, int64_t *restrict acc, U *restrict patt) {                               \
    int G = P / W;                                                                                                  \
    int64_t sum[SLOT_GROUPS] = {0};                                                                                 \
    U pred[SLOT_GROUPS] = {0};                                                                                      \
    int64_t head = s < P ? s : P;                                                                                   \
    for (int64_t j = 0; j < head; ++j) {                                                                            \
      int g = (int) (j / W);                                                                                        \
      U d;                                                                                                          \
      if (forward) {                                                                                                \
        d = (U) (in[j] - (p ? p[j] : 0));                                                                           \
        out[j] = zz_##BITS((U) (d - pred[g]));                                                                      \
      } else {                                                                                                      \
        d = (U) (unzz_##BITS(in[j]) + pred[g]);                                                                     \
        out[j] = (U) (d + (p ? p[j] : 0));                                                                          \
      }                                                                                                             \
      sum[g] = (int64_t) ((uint64_t) sum[g] + (uint64_t) (int64_t) (S) d);                                          \
      int64_t c = j % W + 1;                                                                                        \
      if ((c & (c - 1)) == 0) {                                                                                     \
        int e = 0;                                                                                                  \
        while (((int64_t) 1 << e) < c) ++e;                                                                         \
        pred[g] = (U) (sum[g] >> e);                                                                                \
      }                                                                                                             \
    }                                                                                                               \
    if (s <= P) return;                                                                                             \
    /* Every group now holds W = 2^(shift - 1) elements, and its next update comes when it holds 2W. */             \
    int shift = 1;                                                                                                  \
    while ((1 << (shift - 1)) < W) ++shift;                                                                         \
    for (int i = 0; i < P; ++i) { acc[i] = 0; patt[i] = pred[i / W]; }                                              \
    int64_t tiles = (s + P - 1) / P;                                                                                \
    for (int64_t t = 1; t < tiles; ++t) {                                                                           \
      int64_t j0 = t * P;                                                                                           \
      int len = s - j0 < P ? (int) (s - j0) : P;                                                                    \
      const U *restrict a = in + j0;                                                                                \
      U *restrict o = out + j0;                                                                                     \
      if (forward) {                                                                                                \
        if (p) {                                                                                                    \
          const U *restrict q = p + j0;                                                                             \
          for (int i = 0; i < len; ++i) {                                                                           \
            U d = (U) (a[i] - q[i]);                                                                                \
            o[i] = zz_##BITS((U) (d - patt[i]));                                                                    \
            acc[i] += (int64_t) (S) d;                                                                              \
          }                                                                                                         \
        } else {                                                                                                    \
          for (int i = 0; i < len; ++i) {                                                                           \
            o[i] = zz_##BITS((U) (a[i] - patt[i]));                                                                 \
            acc[i] += (int64_t) (S) a[i];                                                                           \
          }                                                                                                         \
        }                                                                                                           \
      } else {                                                                                                      \
        if (p) {                                                                                                    \
          const U *restrict q = p + j0;                                                                             \
          for (int i = 0; i < len; ++i) {                                                                           \
            U d = (U) (unzz_##BITS(a[i]) + patt[i]);                                                                \
            o[i] = (U) (d + q[i]);                                                                                  \
            acc[i] += (int64_t) (S) d;                                                                              \
          }                                                                                                         \
        } else {                                                                                                    \
          for (int i = 0; i < len; ++i) {                                                                           \
            U d = (U) (unzz_##BITS(a[i]) + patt[i]);                                                                \
            o[i] = d;                                                                                               \
            acc[i] += (int64_t) (S) d;                                                                              \
          }                                                                                                         \
        }                                                                                                           \
      }                                                                                                             \
      int64_t c = t + 1;                                                                                            \
      if (len == P && (c & (c - 1)) == 0) {                                                                         \
        for (int g = 0; g < G; ++g) {                                                                               \
          uint64_t tot = (uint64_t) sum[g];                                                                         \
          for (int i = g * W; i < (g + 1) * W; ++i) tot += (uint64_t) acc[i];                                       \
          pred[g] = (U) ((int64_t) tot >> shift);                                                                   \
        }                                                                                                           \
        ++shift;                                                                                                    \
        for (int i = 0; i < P; ++i) patt[i] = pred[i / W];                                                          \
      }                                                                                                             \
    }                                                                                                               \
  }

DELTAZIG_IMPL(uint8_t, int8_t, 8)
DELTAZIG_IMPL(uint16_t, int16_t, 16)
DELTAZIG_IMPL(uint32_t, int32_t, 32)
DELTAZIG_IMPL(uint64_t, int64_t, 64)

static int run(const uint8_t *input, uint8_t *output, int32_t length, int32_t typesize, int32_t stride,
               uint8_t mode, int forward) {
  if (typesize != 1 && typesize != 2 && typesize != 4 && typesize != 8) {
    BLOSC_TRACE_ERROR("deltazig supports typesizes 1, 2, 4 and 8, not %d", typesize);
    return BLOSC2_ERROR_FAILURE;
  }
  if (stride < 1) {
    BLOSC_TRACE_ERROR("deltazig needs the block shape from the b2nd metalayer of a super-chunk");
    return BLOSC2_ERROR_FAILURE;
  }
  if (mode > DELTAZIG_TIME_SLOT_MEAN) {
    BLOSC_TRACE_ERROR("deltazig mode %d is not supported by this version", mode);
    return BLOSC2_ERROR_FAILURE;
  }
  int64_t n = length / typesize;
  int64_t rows = n / stride;
  /* B2ND blocks always hold whole rows. A buffer that does not (which the filter only sees outside B2ND) is
     differenced without a transform across rows, in both directions alike. */
  if (mode == DELTAZIG_TIME || stride < 2 || rows == 0 || n % stride != 0) {
    switch (typesize) {
      case 1: (forward ? fwd_8 : bwd_8)(input, output, n, stride); break;
      case 2: (forward ? fwd_16 : bwd_16)(input, output, n, stride); break;
      case 4: (forward ? fwd_32 : bwd_32)(input, output, n, stride); break;
      default: (forward ? fwd_64 : bwd_64)(input, output, n, stride); break;
    }
  } else if (mode == DELTAZIG_TIME_MEAN || mode == DELTAZIG_TIME_SLOT_MEAN) {
    /* Tiles of 32 elements of one group, or of 24 elements holding 2 of each of the 12 slot groups. */
    int P = mode == DELTAZIG_TIME_MEAN ? 32 : 24, W = mode == DELTAZIG_TIME_MEAN ? 32 : 2;
    void *acc = malloc((size_t) P * (sizeof(int64_t) + 8));
    if (acc == NULL) {
      return BLOSC2_ERROR_MEMORY_ALLOC;
    }
    void *patt = (int64_t *) acc + P;
    for (int64_t r = 0; r < rows; ++r) {
      const uint8_t *in = input + r * stride * typesize;
      const uint8_t *prev = r ? (forward ? input : output) + (r - 1) * stride * typesize : NULL;
      uint8_t *out = output + r * stride * typesize;
      switch (typesize) {
        case 1: mean_row_8((const uint8_t *) in, (const uint8_t *) prev, (uint8_t *) out, stride, P, W, forward,
                           acc, patt); break;
        case 2: mean_row_16((const uint16_t *) in, (const uint16_t *) prev, (uint16_t *) out, stride, P, W, forward,
                            acc, patt); break;
        case 4: mean_row_32((const uint32_t *) in, (const uint32_t *) prev, (uint32_t *) out, stride, P, W, forward,
                            acc, patt); break;
        default: mean_row_64((const uint64_t *) in, (const uint64_t *) prev, (uint64_t *) out, stride, P, W, forward,
                             acc, patt); break;
      }
    }
    free(acc);
  } else {
    void *buf = malloc((size_t) (stride / 2 + 1) * 2 * typesize);
    if (buf == NULL) {
      return BLOSC2_ERROR_MEMORY_ALLOC;
    }
    switch (typesize) {
      case 1: (forward ? hfwd_rows_8 : hbwd_rows_8)(input, output, rows, stride, buf); break;
      case 2: (forward ? hfwd_rows_16 : hbwd_rows_16)(input, output, rows, stride, buf); break;
      case 4: (forward ? hfwd_rows_32 : hbwd_rows_32)(input, output, rows, stride, buf); break;
      default: (forward ? hfwd_rows_64 : hbwd_rows_64)(input, output, rows, stride, buf); break;
    }
    free(buf);
  }
  // Trailing bytes that do not form a whole item are copied unchanged.
  int32_t rest = length - (int32_t) (n * typesize);
  if (rest > 0) {
    memcpy(output + n * typesize, input + n * typesize, rest);
  }
  return BLOSC2_ERROR_SUCCESS;
}

int deltazig_forward(const uint8_t *input, uint8_t *output, int32_t length, uint8_t meta,
                    blosc2_cparams *cparams, uint8_t id) {
  BLOSC_UNUSED_PARAM(id);
  return run(input, output, length, cparams->typesize, block_stride(cparams->schunk), meta, 1);
}

int deltazig_backward(const uint8_t *input, uint8_t *output, int32_t length, uint8_t meta,
                     blosc2_dparams *dparams, uint8_t id) {
  BLOSC_UNUSED_PARAM(id);
  return run(input, output, length, dparams->typesize, block_stride(dparams->schunk), meta, 0);
}
