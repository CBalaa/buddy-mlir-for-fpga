//===- tiles.h - BDLv1-mini padded tile geometry -----------------*- C -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_BDL_TILES_H
#define BUDDY_BDL_TILES_H

#define BDL_CEIL(n, d) (((n) + ((d) - 1UL)) / (d))
#define BDL_M_TILES BDL_CEIL(BDL_M, BDL_TM)
#define BDL_N_TILES BDL_CEIL(BDL_N, BDL_TN)
#define BDL_PANELS ((BDL_M && BDL_N) ? BDL_CEIL(BDL_K, BDL_TK) : 0UL)
#define BDL_A_ROWS (BDL_M_TILES * BDL_PANELS * BDL_TM)
#define BDL_B_ROWS (BDL_N_TILES * BDL_PANELS * BDL_TN)

// DMA coordinates are in elements. A direct C/D descriptor describes
// the entire external matrix. Its SPM box is still tightly packed.
#ifndef BDL_DIRECT_CD
#define BDL_DIRECT_CD 0
#endif
#if BDL_DIRECT_CD
_Static_assert(BDL_INIT && !BDL_INPLACE && !BDL_RELU && BDL_M > 0 &&
                   BDL_M <= 65536 && BDL_M % BDL_TM == 0 && BDL_N > 0 &&
                   BDL_N <= 65536 && BDL_N % BDL_TN == 0 &&
                   (BDL_TN == 32 || BDL_TN == 64) && BDL_PANELS == 1,
               "direct C/D requires full output tiles and a separate C input");
#define BDL_CD_ROWS BDL_M
#define BDL_CD_COLS BDL_N
#define BDL_CD_ROW(m, n) ((m) * BDL_TM)
#define BDL_CD_COL(n) ((n) * BDL_TN)
#else
#define BDL_CD_ROWS (BDL_M_TILES * BDL_N_TILES * BDL_TM)
#define BDL_CD_COLS BDL_TN
#define BDL_CD_ROW(m, n) (((m) * BDL_N_TILES + (n)) * BDL_TM)
#define BDL_CD_COL(n) 0
#endif
#define BDL_CD_BYTES (4UL * BDL_CD_ROWS * BDL_CD_COLS)

// DMA coordinates are 16-bit. Large tensors add a third coordinate
// with a <= 1 MiB slice stride. Every tile lies in one slice.
#define BDL_SLICE_ROWS 4096UL
#define BDL_COORD_ROW(row, rows)                                               \
  ((rows) > 65536 ? (row) % BDL_SLICE_ROWS : (row))
#define BDL_COORD_SLICE(row, rows) ((rows) > 65536 ? (row) / BDL_SLICE_ROWS : 0)

// Lower tile ordinals to DMA descriptor coordinates. The issuing
// HAL defines BDL_DMA_BOX, DMA_DIR_LOAD and DMA_DIR_STORE at expansion time.
#define bdl_dma_a(desc, id, spm, m, p)                                         \
  BDL_DMA_BOX(DMA_DIR_LOAD, desc, id, spm, ((m) * BDL_PANELS + (p)) * BDL_TM,  \
              0, BDL_A_ROWS, BDL_TM, BDL_TK)
#define bdl_dma_b(desc, id, spm, n, p)                                         \
  BDL_DMA_BOX(DMA_DIR_LOAD, desc, id, spm, ((n) * BDL_PANELS + (p)) * BDL_TN,  \
              0, BDL_B_ROWS, BDL_TN, BDL_TK)
#define bdl_dma_c(desc, id, spm, m, n)                                         \
  BDL_DMA_BOX(DMA_DIR_LOAD, desc, id, spm, BDL_CD_ROW(m, n), BDL_CD_COL(n),    \
              BDL_CD_ROWS, BDL_TM, BDL_TN)
#define bdl_dma_d(desc, id, spm, m, n)                                         \
  BDL_DMA_BOX(DMA_DIR_STORE, desc, id, spm, BDL_CD_ROW(m, n), BDL_CD_COL(n),   \
              BDL_CD_ROWS, BDL_TM, BDL_TN)

#endif
