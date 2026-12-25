//===- selftest.c - Bare-metal GEMM differential test -------------*- C -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>

// Compile the emitted program and its shape-specialized ABI together.
__attribute__((noipa)) void bdl_program(void);
#include "kernel.c"
// These helpers consume the generated dimensions and HAL primitives.
#include "gemm.h"

#define GUARD 64
#define POISON 0xa5

struct buffer {
  uint8_t *data;
  uintptr_t size;
};

static uintptr_t cursor = DDR_BEGIN;

static struct buffer reserve(uintptr_t size, uintptr_t skew) {
  // Align DMA staging to 128 B even on patch6, which only requires 32 B.
  uintptr_t start = ((cursor + GUARD + 127) & ~127UL) + skew;
  if (start + GUARD > DDR_END || size > DDR_END - start - GUARD)
    fail(0x30);
  struct buffer b = {(uint8_t *)start, size};
  memset(b.data - GUARD, POISON, GUARD);
  memset(b.data + size, POISON, GUARD);
  cursor = start + size + GUARD;
  return b;
}

static void check(struct buffer b, unsigned id) {
#ifdef BDL_PATCH15
  // Progress is outside the timed region. Flush before inspecting each
  // buffer so incomplete serial captures identify the last region reached.
  uart_puts("guard ");
  uart_put_dec32(id);
  uart_puts(" ");
  uart_put_hex64((uintptr_t)b.data);
  uart_puts(" ");
  uart_put_hex64(b.size);
  uart_puts("\n");
  uart_flush();
#endif
  const volatile uint8_t *p = b.data;
  for (int i = 0; i < GUARD; ++i)
    if (p[i - GUARD] != POISON || p[b.size + i] != POISON)
      fail(0x40 + id);
}

static int32_t seed(uintptr_t i) {
  if (!BDL_INIT)
    return 0;
  switch (i % 4) {
  case 0:
    return INT32_MAX;
  case 1:
    return INT32_MIN;
  default:
    return (int32_t)(i % 997) - 498;
  }
}

// First two columns exercise both overflow directions when C is present.
// Remaining rows and columns use distinct signed patterns.
static void initialize(int8_t *a, int8_t *b, uint32_t *c, uint32_t *d) {
  for (uintptr_t i = 0; i < BDL_M; ++i)
    for (uintptr_t k = 0; k < BDL_K; ++k)
      a[i * BDL_K + k] =
          i == 0 ? -128 : (int)((i * 53 + k * 19 + 3) % 256) - 128;
  for (uintptr_t j = 0; j < BDL_N; ++j)
    for (uintptr_t k = 0; k < BDL_K; ++k) {
      uintptr_t pos = BDL_NK ? j * BDL_K + k : k * BDL_N + j;
      b[pos] = j == 0   ? -128
               : j == 1 ? 127
                        : (int)((j * 29 + k * 71 + 11) % 256) - 128;
    }
  for (uintptr_t i = 0; i < (uintptr_t)BDL_M * BDL_N; ++i) {
    d[i] = 0xa5a5a5a5;
    c[i] = BDL_INIT ? (uint32_t)seed(i) : 0x12345678;
  }
}

// Independent scalar reference on the original, unpadded matrices.
// Recreate C even if D overwrote it. Cast to u32 before signed ReLU.
static void verify(const int8_t *a, const int8_t *b, const uint32_t *d) {
  for (uintptr_t i = 0; i < BDL_M; ++i)
    for (uintptr_t j = 0; j < BDL_N; ++j) {
      uintptr_t pos = i * BDL_N + j;
      int64_t sum = seed(pos);
      for (uintptr_t k = 0; k < BDL_K; ++k)
        sum += (int)a[i * BDL_K + k] *
               (int)b[BDL_NK ? j * BDL_K + k : k * BDL_N + j];
      uint32_t expected = (uint32_t)sum;
      if (BDL_RELU && (expected >> 31))
        expected = 0;
      if (expected != d[pos]) {
        uart_puts("BDL mismatch index=");
        uart_put_dec32(pos);
        uart_puts(" expected=0x");
        uart_put_hex32(expected);
        uart_puts(" got=0x");
        uart_put_hex32(d[pos]);
        uart_puts("\n");
        fail(0x50);
      }
    }
}

void boot_main(void) {
  setup_board();
  // Exercise the direct path when requested. Packed inputs deliberately
  // violate DMA alignment. The host can also force the C/D fallback.
#ifndef BDL_CD_SKEW
#define BDL_CD_SKEW (BDL_DIRECT_CD ? 0 : 4)
#endif
  const int empty = !BDL_M || !BDL_N;
  const uintptr_t cd_bytes = 4UL * BDL_M * BDL_N;
  struct buffer raw_a = reserve(empty ? 0 : (uintptr_t)BDL_M * BDL_K, 1);
  struct buffer raw_b = reserve(empty ? 0 : (uintptr_t)BDL_N * BDL_K, 1);
  struct buffer raw_c = reserve(cd_bytes, BDL_CD_SKEW);
  struct buffer raw_d = BDL_INPLACE ? raw_c : reserve(cd_bytes, BDL_CD_SKEW);
  int8_t *a = (int8_t *)raw_a.data, *b = (int8_t *)raw_b.data;
  uint32_t *c = (uint32_t *)raw_c.data, *d = (uint32_t *)raw_d.data;
  struct buffer pa = reserve(BDL_A_ROWS * BDL_TK, 0);
  struct buffer pb = reserve(BDL_B_ROWS * BDL_TK, 0);
  struct buffer pc = reserve(BDL_CD_BYTES, 0);
  struct buffer pd = reserve(pc.size, 0);
  struct staging s = {(int8_t *)pa.data, (int8_t *)pb.data, (uint32_t *)pc.data,
                      (uint32_t *)pd.data};

  if (!empty)
    initialize(a, b, c, d);
  memset(s.d, POISON, pd.size);
  struct bdl_result result = bdl_gemm(s, a, b, c, d);
  if (!result.ok)
    fail(0x31);
  const struct buffer regions[] = {raw_a, raw_b, raw_c, raw_d, pa, pb, pc, pd};
  for (unsigned i = 0; i < sizeof(regions) / sizeof(regions[0]); ++i)
    check(regions[i], i);
#ifdef BDL_PATCH15
  uart_puts("verify\n");
  uart_flush();
#ifdef __riscv
  // Slot 7 was uncached throughout DMA execution and guard inspection; enable
  // D-cache line fills for read-only scalar reference verification so 256^3
  // self-tests complete well within the board's 30s UART capture window.
  __asm__ volatile("csrs 0xbc0, %0" ::"r"(UINT64_C(3) << 56) : "memory");
  bdl_fence();
#endif
#endif
  if (!empty)
    verify(a, b, d);
  uart_puts("BDL PASS matched=");
  uart_put_dec32(BDL_M * BDL_N);
  uart_puts(" guards=pass cycles=0x");
  uart_put_hex64(result.cycles);
  uart_puts("\n");
  park();
}
