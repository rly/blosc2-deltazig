/* Compress one chunk into a B2ND cframe with a chosen block shape and filter pipeline, as the HDF5-Blosc2
   filter's compression path does but with the block shape and filters given by the caller. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "blosc2.h"
#include "b2nd.h"

static int initialized = 0;

int64_t b2enc(const void *src, int64_t nbytes, int8_t ndim, const int64_t *shape, const int32_t *blockshape,
              int32_t typesize, const uint8_t *filters, const uint8_t *filters_meta, uint8_t compcode,
              uint8_t clevel, uint8_t **out) {
  if (!initialized) {
    blosc2_init();
    initialized = 1;
  }
  blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
  cparams.compcode = compcode;
  cparams.clevel = clevel;
  cparams.typesize = typesize;
  cparams.nthreads = 1;
  int32_t blocknitems = 1;
  int32_t chunkshape[B2ND_MAX_DIM];
  for (int i = 0; i < ndim; ++i) {
    blocknitems *= blockshape[i];
    chunkshape[i] = (int32_t) shape[i];
  }
  cparams.blocksize = blocknitems * typesize;
  for (int i = 0; i < BLOSC2_MAX_FILTERS; ++i) {
    cparams.filters[i] = filters[i];
    cparams.filters_meta[i] = filters_meta[i];
  }
  blosc2_storage storage = {.cparams = &cparams, .contiguous = false};
  char dtype[32];  /* opaque NumPy dtype of typesize bytes, as the HDF5-Blosc2 filter writes */
  snprintf(dtype, sizeof(dtype), "|V%d", typesize);
  b2nd_context_t *ctx = b2nd_create_ctx(&storage, ndim, shape, chunkshape, blockshape, dtype,
                                        DTYPE_NUMPY_FORMAT, NULL, 0);
  if (ctx == NULL) return -1;
  b2nd_array_t *array = NULL;
  int64_t len = -1;
  if (b2nd_from_cbuffer(ctx, &array, src, nbytes) >= 0) {
    bool needs_free;
    if (b2nd_to_cframe(array, out, &len, &needs_free) < 0 || !needs_free) len = -1;
  }
  if (array) b2nd_free(array);
  b2nd_free_ctx(ctx);
  return len;
}

void b2enc_free(uint8_t *p) { free(p); }
