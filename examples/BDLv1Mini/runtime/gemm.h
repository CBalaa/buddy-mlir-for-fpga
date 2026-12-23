//===- gemm.h - Checked single-core GEMM invocation ---------------*- C -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_BDL_GEMM_H
#define BUDDY_BDL_GEMM_H

// Include the generated kernel.c before this header. The board adapter
// provides the uncached DDR range, descriptor installation and issue timer.
#include "board.h"
#include "pack.h"
#include <stdbool.h>

struct bdl_range {
  uintptr_t address, bytes;
};

// The caller owns all regions. A raw pointer need only be element-aligned.
// Check address + size without wraparound before selecting DMA buffers.
static bool bdl_contains(struct bdl_range r, uintptr_t alignment) {
  return !r.bytes ||
         (r.address >= DDR_BEGIN && r.address < DDR_END &&
          r.bytes <= DDR_END - r.address && !(r.address % alignment));
}

static bool bdl_overlaps(struct bdl_range x, struct bdl_range y) {
  return x.bytes && y.bytes && x.address < y.address + y.bytes &&
         y.address < x.address + x.bytes;
}

static bool bdl_valid_arguments(struct staging s, const int8_t *a,
                                const int8_t *b, const uint32_t *c,
                                const uint32_t *d) {
  const uintptr_t bytes = 4UL * BDL_M * BDL_N;
  const struct bdl_range regions[] = {
      {(uintptr_t)a, (uintptr_t)BDL_M * BDL_K},
      {(uintptr_t)b, (uintptr_t)BDL_N * BDL_K},
      {(uintptr_t)c, BDL_INIT ? bytes : 0},
      {(uintptr_t)d, bytes},
      {(uintptr_t)s.a, BDL_A_ROWS * BDL_TK},
      {(uintptr_t)s.b, BDL_B_ROWS * BDL_TK},
      {(uintptr_t)s.c, BDL_CD_BYTES},
      {(uintptr_t)s.d, BDL_CD_BYTES},
  };
  if (BDL_INPLACE && c != d)
    return false;
  for (unsigned i = 0; i < 8; ++i) {
    if (!bdl_contains(regions[i], i < 2 ? 1 : (i < 4 ? 4 : 32)))
      return false;
    // Read-only A, B and C may alias. The only permitted write alias is
    // the identical C/D argument of an in-place entry.
    if (i < 3)
      continue;
    for (unsigned j = 0; j < i; ++j)
      if (!(BDL_INPLACE && i == 3 && j == 2) &&
          bdl_overlaps(regions[i], regions[j]))
        return false;
  }
  return true;
}

struct bdl_result {
  bool ok;
  uint64_t cycles;
};

// Call setup_board() once before use. The packed workspace must have the
// sizes checked above. Invalid calls leave all output and scratch untouched.
static struct bdl_result bdl_gemm(struct staging s, const int8_t *a,
                                  const int8_t *b, const uint32_t *c,
                                  uint32_t *d) {
  if (!BDL_M || !BDL_N) {
    // Retain the emitted empty entry for inspection, with no descriptor
    // installation or device accesses.
    bdl_program();
    return (struct bdl_result){true, 0};
  }
  if (!bdl_valid_arguments(s, a, b, c, d))
    return (struct bdl_result){false, 0};
  // D has been proved disjoint from every input and staging buffer.
  // A and B are snapshotted before any DMA. The C descriptor is read
  // only. Unaligned C and D independently retain their aligned fallback.
  if (BDL_DIRECT_CD) {
    if ((uintptr_t)c % 128 == 0)
      s.c = (uint32_t *)c;
    if ((uintptr_t)d % 128 == 0)
      s.d = d;
  }
  pack_inputs(s, a, b, c);
  install(0, s.a, BDL_A_ROWS, BDL_TK, 1);
  install(1, s.b, BDL_B_ROWS, BDL_TK, 1);
  install(2, s.c, BDL_CD_ROWS, BDL_CD_COLS, 4);
  install(3, s.d, BDL_CD_ROWS, BDL_CD_COLS, 4);
  uint64_t elapsed = execute();
  unpack_result(d, s);
  return (struct bdl_result){true, elapsed};
}

#endif
