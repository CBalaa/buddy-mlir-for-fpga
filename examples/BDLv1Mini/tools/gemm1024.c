//===- gemm1024.c - Timed SystemC calls with host-preloaded DDR -----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>

__attribute__((noipa)) void bdl_program(void);
#ifdef OFFICIAL
#define BDL_RVV_EVENTS 1
#define BDL_RELU 0
#include "bdl.h"
// The official case_invoke wraps the kernel in its original mcycle pair.
extern uint64_t case_invoke(void);
#else
#include "kernel.c"
_Static_assert(BDL_M == 1024 && BDL_N == 1024 && BDL_K == 1024 && BDL_NK &&
                   BDL_INIT && !BDL_RELU && !BDL_INPLACE,
               "expected D = C + A * B.T with separate C and D");
#endif
#include "board.h"

#ifndef OFFICIAL
__attribute__((noipa)) void bdl_full_call(void) { execute(); }

__attribute__((noipa)) uint64_t case_invoke(void) {
  uint64_t begin = cycle();
  bdl_full_call();
  return cycle() - begin;
}
#endif

static void install_output(void *dest) {
#ifdef OFFICIAL
  install(3, dest, 1024, 1024, 4);
#else
  install(3, dest, BDL_CD_ROWS, BDL_CD_COLS, 4);
#endif
  bdl_fence();
}

static uint64_t run(void) {
  uint64_t elapsed = case_invoke();
  if (!elapsed || *(volatile uint32_t *)0x00c30198UL ||
      (*(volatile uint32_t *)RA_SPM_APB_BASE & 0xe) ||
      (*(volatile uint32_t *)(RA_RVV_DEBUG_BASE + 0x29c) & 0xf))
    fail(0x30);
  return elapsed;
}

void boot_main(void) {
  setup_board();
  uintptr_t prefetch;
  __asm__ volatile("csrr %0, 0x7c5" : "=r"(prefetch));
  if (!(prefetch & (1UL << 19)))
    fail(0x31);
#ifdef OFFICIAL
  install(0, (void *)ADDR_A, 1024, 1024, 1);
  install(1, (void *)ADDR_B, 1024, 1024, 1);
  install(2, (void *)ADDR_C, 1024, 1024, 4);
#else
  install(0, (void *)ADDR_A, BDL_A_ROWS, BDL_TK, 1);
  install(1, (void *)ADDR_B, BDL_B_ROWS, BDL_TK, 1);
  install(2, (void *)ADDR_C, BDL_CD_ROWS, BDL_CD_COLS, 4);
#endif
  // Disjoint poisoned destinations let the host validate both calls. An
  // omitted or short final store cannot pass by leaving warmup bytes intact.
  install_output((void *)ADDR_WARM);
  run();
  install_output((void *)ADDR_D);
  uint64_t elapsed = run();
  uart_puts("BDL DONE cycles=0x");
  uart_put_hex64(elapsed);
  uart_puts("\n");
  park();
}
