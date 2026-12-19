/*********************************************************************
  Delta along the first axis of each block, optionally a transform across each row, then zigzag
  (local prototype, not a registered Blosc filter).
  License: BSD 3-Clause (see LICENSE).
**********************************************************************/

#ifndef BLOSC_PLUGINS_FILTERS_DELTAZIG_DELTAZIG_H
#define BLOSC_PLUGINS_FILTERS_DELTAZIG_DELTAZIG_H

#include "blosc2.h"

int deltazig_forward(const uint8_t *input, uint8_t *output, int32_t length, uint8_t meta,
                    blosc2_cparams *cparams, uint8_t id);
int deltazig_backward(const uint8_t *input, uint8_t *output, int32_t length, uint8_t meta,
                     blosc2_dparams *dparams, uint8_t id);

#endif
