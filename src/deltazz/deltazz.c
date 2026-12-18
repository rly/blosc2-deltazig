/*********************************************************************
  Delta along the first axis of each block, then zigzag (local prototype, not a registered Blosc filter).
  License: BSD 3-Clause (see LICENSE).

  For a block of shape (n0, n1, ..., nk) stored in C order, each element is replaced by its difference from the
  element one step back along the first axis, `stride` = n1 * ... * nk elements earlier; the first row is kept as
  is. The signed difference is then zigzag-encoded so that small negative and positive differences both become
  small unsigned values with zero high bytes, which a following byte shuffle and entropy coder store compactly.
  Arithmetic wraps modulo 2^(8 * typesize), so the transform is exactly invertible for any input.

  The block shape is read from the "b2nd" metalayer; without it, the stride is 1 (delta along the whole block).
  `meta` is unused. Supported typesizes: 1, 2, 4, 8.
**********************************************************************/

#include "deltazz.h"
#include "b2nd.h"

#include <stdlib.h>
#include <string.h>

static int32_t block_stride(blosc2_schunk *schunk) {
  if (schunk == NULL) {
    return 1;
  }
  uint8_t *smeta;
  int32_t smeta_len;
  if (blosc2_meta_get(schunk, "b2nd", &smeta, &smeta_len) < 0) {
    return 1;
  }
  int8_t ndim;
  int64_t shape[B2ND_MAX_DIM];
  int32_t chunkshape[B2ND_MAX_DIM];
  int32_t blockshape[B2ND_MAX_DIM];
  int rc = b2nd_deserialize_meta(smeta, smeta_len, &ndim, shape, chunkshape, blockshape, NULL, NULL);
  free(smeta);
  if (rc < 0 || ndim < 1) {
    return 1;
  }
  int32_t stride = 1;
  for (int i = 1; i < ndim; ++i) {
    stride *= blockshape[i];
  }
  return stride;
}

/* Forward: zigzag(x[i] - x[i - s]); the first s items are zigzag(x[i]). Backward: running sums along the first
   axis. Stride 1 keeps the running sum in a register; other strides process one row of s items at a time, so the
   inner loop has no loop-carried dependency and can be vectorized. */
#define DELTAZZ_IMPL(U, BITS)                                                                       \
  static inline U zz_##BITS(U v) { return (U) ((v << 1) ^ (U) -(v >> (BITS - 1))); }                \
  static inline U unzz_##BITS(U u) { return (U) ((u >> 1) ^ (U) -(u & 1)); }                         \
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
  }

DELTAZZ_IMPL(uint8_t, 8)
DELTAZZ_IMPL(uint16_t, 16)
DELTAZZ_IMPL(uint32_t, 32)
DELTAZZ_IMPL(uint64_t, 64)

static int run(const uint8_t *input, uint8_t *output, int32_t length, int32_t typesize, int32_t stride,
               int forward) {
  if (typesize != 1 && typesize != 2 && typesize != 4 && typesize != 8) {
    BLOSC_TRACE_ERROR("deltazz supports typesizes 1, 2, 4 and 8, not %d", typesize);
    return BLOSC2_ERROR_FAILURE;
  }
  int64_t n = length / typesize;
  switch (typesize) {
    case 1: (forward ? fwd_8 : bwd_8)(input, output, n, stride); break;
    case 2: (forward ? fwd_16 : bwd_16)(input, output, n, stride); break;
    case 4: (forward ? fwd_32 : bwd_32)(input, output, n, stride); break;
    default: (forward ? fwd_64 : bwd_64)(input, output, n, stride); break;
  }
  // Trailing bytes that do not form a whole item are copied unchanged.
  int32_t rest = length - (int32_t) (n * typesize);
  if (rest > 0) {
    memcpy(output + n * typesize, input + n * typesize, rest);
  }
  return BLOSC2_ERROR_SUCCESS;
}

int deltazz_forward(const uint8_t *input, uint8_t *output, int32_t length, uint8_t meta,
                    blosc2_cparams *cparams, uint8_t id) {
  BLOSC_UNUSED_PARAM(meta);
  BLOSC_UNUSED_PARAM(id);
  return run(input, output, length, cparams->typesize, block_stride(cparams->schunk), 1);
}

int deltazz_backward(const uint8_t *input, uint8_t *output, int32_t length, uint8_t meta,
                     blosc2_dparams *dparams, uint8_t id) {
  BLOSC_UNUSED_PARAM(meta);
  BLOSC_UNUSED_PARAM(id);
  blosc2_schunk *schunk = dparams->schunk;
  int32_t typesize = schunk != NULL ? schunk->typesize : 2;
  return run(input, output, length, typesize, block_stride(schunk), 0);
}
