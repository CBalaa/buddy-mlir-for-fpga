// clang-format off
// RUN: cc -std=c11 -Wall -Wextra -Werror -I%S/../../examples/BDLv1Mini/runtime %s -o %t && %t
// RUN: cc -std=c11 -Wall -Wextra -Werror -DBDL_INPLACE=1 -I%S/../../examples/BDLv1Mini/runtime %s -o %t.inplace && %t.inplace
// clang-format on
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.

#include <assert.h>
#include <stdint.h>

#define BDL_M 3
#define BDL_N 4
#define BDL_K 16
#define BDL_TM 16
#define BDL_TN 16
#define BDL_TK 32
#define BDL_NK 0
#define BDL_INIT 1
#ifndef BDL_INPLACE
#define BDL_INPLACE 0
#endif

#define BUDDY_BDL_BOARD_H
static _Alignas(32) unsigned char ddr[4096];
#define DDR_BEGIN ((uintptr_t)ddr)
#define DDR_END (DDR_BEGIN + sizeof(ddr))
#define install(...) assert(0)
#define execute() (assert(0), 0)
#define bdl_program() assert(0)
#include "gemm.h"

int main(void) {
  struct staging s = {(int8_t *)ddr, (int8_t *)ddr + 512,
                      (uint32_t *)(ddr + 1024), (uint32_t *)(ddr + 2048)};
  const int8_t *a = (int8_t *)ddr + 3201, *b = a + 128;
  uint32_t *d = (uint32_t *)(ddr + 3604);
  const uint32_t *c = BDL_INPLACE ? d : d + 16;
  assert(bdl_valid_arguments(s, a, b, c, d));
  assert(bdl_valid_arguments(s, a, a, c, d)); // read-only alias
  assert(!bdl_valid_arguments(s, (int8_t *)d - 1, b, c, d));
  assert(!bdl_valid_arguments(s, a, (int8_t *)d + 1, c, d));
  assert(!bdl_valid_arguments(s, a, b, d + 1, d));
  assert(!bdl_valid_arguments(s, s.a, b, c, d));
  assert(!bdl_valid_arguments(s, (int8_t *)(UINTPTR_MAX - 7), b, c, d));
  assert(!bdl_valid_arguments(s, a, (int8_t *)(DDR_END - 1), c, d));
  struct staging bad = s;
  bad.b = s.a + 32;
  assert(!bdl_valid_arguments(bad, a, b, c, d));
  bad.b = s.b + 1;
  d[0] = 0x1234;
  assert(!bdl_gemm(bad, a, b, c, d).ok);
  assert(d[0] == 0x1234);
}
