//===- pack.h - DDR staging and tail handling ---------------------*- C -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_BDL_PACK_H
#define BUDDY_BDL_PACK_H

#include "tiles.h"
#include <stdint.h>
#include <string.h>

// Unpacked buffers only need element alignment. All four DMA buffers
// are distinct, 32-byte aligned regions of the reserved DDR workspace.
struct staging {
  int8_t *a, *b;
  uint32_t *c, *d;
};

// Each panel is contiguous in DDR. The last rows and columns of a
// partial panel remain zero. This snapshots inputs before any external
// output is modified, including when C and D share a buffer.
static void pack_panel_grid(int8_t *dst, const int8_t *src, uintptr_t rows,
                            uintptr_t height, uintptr_t row_step,
                            uintptr_t k_step) {
  for (uintptr_t i = 0; i < rows; ++i)
    for (uintptr_t k = 0; k < BDL_K; ++k) {
      uintptr_t tile = i / height * BDL_PANELS + k / BDL_TK;
      uintptr_t row = tile * height + i % height;
      dst[row * BDL_TK + k % BDL_TK] = src[i * row_step + k * k_step];
    }
}

static uintptr_t cd_index(uintptr_t m, uintptr_t n) {
  uintptr_t tile = m / BDL_TM * BDL_N_TILES + n / BDL_TN;
  return (tile * BDL_TM + m % BDL_TM) * BDL_TN + n % BDL_TN;
}

static void pack_inputs(struct staging s, const int8_t *a, const int8_t *b,
                        const uint32_t *c) {
  if (!BDL_M || !BDL_N)
    return;
  if (BDL_A_ROWS)
    memset(s.a, 0, BDL_A_ROWS * BDL_TK);
  if (BDL_B_ROWS)
    memset(s.b, 0, BDL_B_ROWS * BDL_TK);
  if (!BDL_DIRECT_CD)
    memset(s.c, 0, BDL_CD_BYTES);
  pack_panel_grid(s.a, a, BDL_M, BDL_TM, BDL_K, 1);
  pack_panel_grid(s.b, b, BDL_N, BDL_TN, BDL_NK ? BDL_K : 1,
                  BDL_NK ? 1 : BDL_N);
  // Direct descriptors always use row-major DDR, including when an
  // external buffer needed an aligned staging copy.
  if (BDL_DIRECT_CD) {
    if (s.c != c)
      memcpy(s.c, c, BDL_CD_BYTES);
    return;
  }
  if (BDL_INIT)
    for (uintptr_t i = 0; i < BDL_M; ++i)
      for (uintptr_t j = 0; j < BDL_N; ++j)
        s.c[cd_index(i, j)] = c[i * BDL_N + j];
}

static void unpack_result(uint32_t *dst, struct staging s) {
  if (BDL_DIRECT_CD) {
    if (s.d != dst)
      memcpy(dst, s.d, BDL_CD_BYTES);
    return;
  }
  for (uintptr_t i = 0; i < BDL_M; ++i)
    for (uintptr_t j = 0; j < BDL_N; ++j)
      dst[i * BDL_N + j] = s.d[cd_index(i, j)];
}

#endif
