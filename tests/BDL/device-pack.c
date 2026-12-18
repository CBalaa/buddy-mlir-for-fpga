// RUN: cc -std=c11 -O2 -DBDL_NK=0 -DBDL_INIT=1 %s -o %t.kn && %t.kn
// RUN: cc -std=c11 -O2 -DBDL_NK=1 -DBDL_INIT=1 %s -o %t.nk && %t.nk
// RUN: cc -std=c11 -O2 -DBDL_NK=0 -DBDL_INIT=0 %s -o %t.zero && %t.zero
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.

#include <assert.h>

#define BDL_M 33
#define BDL_N 19
#define BDL_K 65
#define BDL_TM 32
#define BDL_TN 16
#define BDL_TK 32
#include "../../examples/BDLv1Mini/runtime/pack.h"

int main(void) {
  int8_t a[33][65], b[19 * 65];
  uint32_t c[33][19], d[33 * 19 + 2];
  int8_t pa[2][3][32][32], pb[2][3][16][32];
  uint32_t pc[2][2][32][16], pd[2][2][32][16];
  struct staging s = {&pa[0][0][0][0], &pb[0][0][0][0], &pc[0][0][0][0],
                      &pd[0][0][0][0]};
  memset(pa, 0xa5, sizeof(pa));
  memset(pb, 0xa5, sizeof(pb));
  memset(pc, 0xa5, sizeof(pc));
  memset(d, 0xa5, sizeof(d));
  for (int i = 0; i < 33; ++i)
    for (int k = 0; k < 65; ++k)
      a[i][k] = i - k;
  for (int j = 0; j < 19; ++j)
    for (int k = 0; k < 65; ++k)
      b[BDL_NK ? j * 65 + k : k * 19 + j] = k - j;
  for (int i = 0; i < 33; ++i)
    for (int j = 0; j < 19; ++j)
      c[i][j] = 1 + 19 * i + j;

  pack_inputs(s, &a[0][0], b, &c[0][0]);
  for (int i = 0; i < 64; ++i) {
    for (int k = 0; k < 96; ++k)
      assert(pa[i / 32][k / 32][i % 32][k % 32] ==
             (i < 33 && k < 65 ? i - k : 0));
    for (int j = 0; j < 32; ++j) {
      assert(pc[i / 32][j / 16][i % 32][j % 16] ==
             (BDL_INIT && i < 33 && j < 19 ? c[i][j] : 0));
      pd[i / 32][j / 16][i % 32][j % 16] = 1 + 19 * i + j;
    }
  }
  for (int j = 0; j < 32; ++j)
    for (int k = 0; k < 96; ++k)
      assert(pb[j / 16][k / 32][j % 16][k % 32] ==
             (j < 19 && k < 65 ? k - j : 0));
  unpack_result(d + 1, s);
  assert(d[0] == 0xa5a5a5a5 && d[33 * 19 + 1] == 0xa5a5a5a5);
  assert(memcmp(d + 1, c, sizeof(c)) == 0);
  assert(BDL_COORD_ROW(65504, 65536) == 65504);
  assert(BDL_COORD_ROW(65536, 65568) == 0);
  assert(BDL_COORD_SLICE(65536, 65568) == 16);
}

#undef BDL_M
#undef BDL_N
#undef BDL_K
#define BDL_M 0
#define BDL_N 2147483647
#define BDL_K 8192
_Static_assert(BDL_A_ROWS == 0 && BDL_B_ROWS == 0,
               "an empty output must not allocate input panels");
_Static_assert(BDL_CEIL(BDL_N, 32) == 67108864, "tile count must not overflow");
