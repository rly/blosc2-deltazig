/* Compress and decompress one chunk in the B2ND frame form that the HDF5-Blosc2 filter stores.

   b2enc compresses with a block shape and filter pipeline chosen by the caller. b2dec decompresses through the
   same calls as the filter's read path. b2default_blocks returns the block shape that the filter chooses when it
   compresses a chunk itself, and b2blocks the block shape stored in a frame. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "blosc2.h"
#include "b2nd.h"

static int initialized = 0;

static void init_once(void) {
  if (!initialized) {
    blosc2_init();
    initialized = 1;
  }
}

int64_t b2enc(const void *src, int64_t nbytes, int8_t ndim, const int64_t *shape, const int32_t *blockshape,
              int32_t typesize, const uint8_t *filters, const uint8_t *filters_meta, uint8_t compcode,
              uint8_t clevel, uint8_t **out) {
  init_once();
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

/* Decompress a B2ND frame into dst (dst_size bytes), as the HDF5-Blosc2 filter does. Returns the number of bytes
   written, or -1. */
int64_t b2dec(const uint8_t *src, int64_t nbytes, void *dst, int64_t dst_size) {
  init_once();
  blosc2_schunk *schunk = blosc2_schunk_from_buffer((uint8_t *) src, nbytes, false);
  if (schunk == NULL) return -1;
  b2nd_array_t *array = NULL;
  if (b2nd_from_schunk(schunk, &array) < 0) {
    blosc2_schunk_free(schunk);
    return -1;
  }
  int64_t start[B2ND_MAX_DIM], stop[B2ND_MAX_DIM], size = array->sc->typesize;
  for (int i = 0; i < array->ndim; ++i) {
    start[i] = 0;
    stop[i] = array->shape[i];
    size *= array->shape[i];
  }
  int64_t ret = -1;
  if (size <= dst_size && b2nd_get_slice_cbuffer(array, start, stop, dst, stop, dst_size) >= 0) ret = size;
  b2nd_free(array);
  return ret;
}

/* The block shape stored in a B2ND frame. Returns the rank, or -1. */
int b2blocks(const uint8_t *src, int64_t nbytes, int32_t *blockshape) {
  init_once();
  blosc2_schunk *schunk = blosc2_schunk_from_buffer((uint8_t *) src, nbytes, false);
  if (schunk == NULL) return -1;
  b2nd_array_t *array = NULL;
  if (b2nd_from_schunk(schunk, &array) < 0) {
    blosc2_schunk_free(schunk);
    return -1;
  }
  int ndim = array->ndim;
  for (int i = 0; i < ndim; ++i) blockshape[i] = array->blockshape[i];
  b2nd_free(array);
  return ndim;
}

/* The block shape the HDF5-Blosc2 filter chooses for a chunk when no block size is set, following
   compute_blosc2_blocksize and compute_b2nd_block_shape in HDF5-Blosc2's blosc2_filter.c. Returns 0, or -1. */
int b2default_blocks(int ndim, const int32_t *chunkshape, int32_t typesize, int clevel, int compcode,
                     int32_t *blockshape) {
  init_once();
  int64_t chunksize = typesize;
  for (int i = 0; i < ndim; ++i) chunksize *= chunkshape[i];
  static uint8_t zeros[BLOSC2_MAX_OVERHEAD];
  blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
  cparams.compcode = compcode;
  cparams.clevel = clevel;
  cparams.typesize = typesize;
  if (blosc2_chunk_zeros(cparams, (int32_t) chunksize, zeros, BLOSC2_MAX_OVERHEAD) < 0) return -1;
  int32_t block_size = -1;
  if (blosc2_cbuffer_sizes(zeros, NULL, NULL, &block_size) < 0) return -1;
  size_t nitems = (size_t) block_size / (size_t) typesize, nitems_new = 1;
  for (int i = 0; i < ndim; ++i) {
    blockshape[i] = chunkshape[i] == 1 ? 1 : 2;
    nitems_new *= blockshape[i];
  }
  /* Double block dimensions (bound by chunk dimensions) from right to left while the block is under nitems. */
  while (nitems_new < nitems) {
    size_t nitems_prev = nitems_new;
    for (int i = ndim - 1; i >= 0; --i) {
      if (blockshape[i] * 2 <= chunkshape[i]) {
        if (nitems_new * 2 <= nitems) {
          nitems_new *= 2;
          blockshape[i] *= 2;
        }
      } else if (blockshape[i] < chunkshape[i]) {
        size_t ext = (nitems_new / blockshape[i]) * chunkshape[i];
        if (ext <= nitems) {
          nitems_new = ext;
          blockshape[i] = chunkshape[i];
        }
      }
    }
    if (nitems_new == nitems_prev) break;
  }
  return 0;
}
