//===- board.h - BDLv1-mini boot, DMA descriptors and UART --------*- C -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_BDL_BOARD_H
#define BUDDY_BDL_BOARD_H

#include "ra_mini.h"
#include "uart.h"
#include <string.h>

#define DDR_BEGIN 0x80200000UL
#define DDR_END 0x90000000UL

// The reference startup image enters in M mode with interrupts masked.
extern int scale_configure_pages(void);

static __attribute__((noreturn)) void park(void) {
  uart_flush();
  for (;;)
    __asm__ volatile("wfi");
}

static __attribute__((noreturn)) void fail(unsigned reason) {
  uart_puts("BDL FAIL reason=0x");
  uart_put_hex32(reason);
  uart_puts("\n");
  park();
}

void trap_panic(void) {
  uintptr_t cause, epc, tval;
  __asm__ volatile("csrr %0, mcause\n\tcsrr %1, mepc\n\tcsrr %2, mtval"
                   : "=r"(cause), "=r"(epc), "=r"(tval));
  uart_puts("BDL TRAP cause=0x");
  uart_put_hex64(cause);
  uart_puts(" epc=0x");
  uart_put_hex64(epc);
  uart_puts(" tval=0x");
  uart_put_hex64(tval);
  uart_puts("\n");
  park();
}

void ppmu_capture_isr(void) { fail(1); }

static dma_status_t apb(void *ctx, bool write, uint32_t offset,
                        uint32_t *value) {
  (void)ctx;
  // Manual §7.5. The generic driver allows 256 slots but the mini implements
  // only 64. APB offsets from 0x1000 through 0x3fff would fault.
  _Static_assert(DMA_DESC_SIZE_BYTES == 64, "unexpected DMA descriptor ABI");
  if (!value || offset % 4 || offset >= 64u * DMA_DESC_SIZE_BYTES)
    return DMA_ERR_PARAM;
  volatile uint32_t *reg = (volatile uint32_t *)(0x00c50000UL + offset);
  if (write)
    *reg = *value;
  else
    *value = *reg;
  return DMA_OK;
}

static dma_status_t sync_dma(void *ctx, bool before) {
  (void)ctx;
  (void)before;
  bdl_fence();
  return DMA_OK;
}

static void setup_board(void) {
  // Only the first MiB of code/stack DDR is cached. The entire shared data
  // window is non-cacheable, including the padded DMA snapshots.
#define PMP(num, base, bytes)                                                  \
  __asm__ volatile("csrw pmpaddr" #num                                         \
                   ", %0" ::"r"(((base) >> 2) | ((bytes) / 8 - 1))             \
                   : "memory")
  PMP(0, RA_DDR_BASE, RA_DDR_PMP_SIZE);
  PMP(1, RA_UART_BASE, RA_UART_SIZE);
  PMP(2, RA_RA_CFG_BASE, RA_RA_CFG_SIZE);
  PMP(3, RA_SYSCTRL_BASE, RA_SYSCTRL_SIZE);
  PMP(4, RA_CLIC_BASE, RA_CLIC_SIZE);
  PMP(5, RA_SPM_BASE, RA_SPM_SIZE);
  PMP(6, BDL_SPM_BASE, RA_SPM_ENGINE_SIZE);
  PMP(7, RA_DDR_BASE, 1UL << 28);
#undef PMP
  __asm__ volatile(
      "csrwi 0xbc0, 3\n\tcsrw pmpcfg0, %0" ::"r"(UINT64_C(0x1b1b1b1b1b1b1b1f))
      : "memory");
  bdl_fence();
  uart_init();
  uart_puts("BDL BOOT\n");

  // Match paging.S and all emitted engine accesses.
  _Static_assert(
      (BDL_SPM_BASE == RA_SPM_BASE || BDL_SPM_BASE == RA_SPM_ENGINE_BASE) &&
          RA_SPM_ENGINE_SIZE == 262144,
      "BDL planner and paging.S require a 256 KiB engine window");
  volatile uint32_t *spm = (volatile uint32_t *)RA_SPM_APB_BASE;
  // Manual §7.1. The first data request freezes the address window. A
  // warm restart may already have our window, but cannot rewrite it.
  if (!(spm[0] & 1)) {
    spm[3] = BDL_SPM_CTRL & ~1u;
    spm[4] = BDL_SPM_BASE;
    spm[5] = 0;
    spm[6] = BDL_SPM_BASE + RA_SPM_ENGINE_SIZE - 1;
    spm[7] = 0;
    spm[3] = BDL_SPM_CTRL;
    bdl_fence();
  }
  if ((spm[3] & 3) != BDL_SPM_CTRL || spm[4] != BDL_SPM_BASE || spm[5] ||
      spm[6] != BDL_SPM_BASE + RA_SPM_ENGINE_SIZE - 1 || spm[7] ||
      (spm[0] & 0xe))
    fail(4);
  if (scale_configure_pages())
    fail(2);
  const dma_port_t port = {
      .insn = dma_riscv_insn, .apb = apb, .sync = sync_dma};
  if (dma_bind_port(&port) != DMA_OK)
    fail(3);
  if (BDL_RELU || BDL_RVV_EVENTS)
    // §5.2. The panel pipeline acknowledges RVV memory requests at decode
    // so the scalar core can keep issuing matrix work. Its RVV completion
    // event still gates DMA writeback. Other paths acknowledge at LSU
    // retirement and ReLU keeps its fence before DMA writeback.
    __asm__ volatile("csrs mstatus, %0\n\t"
                     "csrwi 0x802, 0\n\t"
                     "csrwi 0x803, 0\n\t"
#if BDL_PANEL_PIPELINE
                     "csrwi 0x804, 0"
#else
                     "csrwi 0x804, 1"
#endif
                     ::"r"(3UL << 9)
                     : "memory");
}

// One immutable descriptor per operand, independent of buffer depth.
// A 3D descriptor is used only when a 16-bit row coordinate would overflow.
// Tiles never straddle a slice. The final slice can be partially occupied.
static void install(unsigned id, void *data, unsigned rows, unsigned cols,
                    unsigned elem) {
  if (!rows)
    return;
  const bool sliced = rows > 65536;
  const dma_desc_t d = {
      .tile_data_type = elem == 1 ? DMA_DT_INT8 : DMA_DT_INT32,
      .tensor_rank = sliced ? 3 : 2,
      .desc_id = id,
      .global_address = (uintptr_t)data,
      .global_dim = {cols, sliced ? BDL_SLICE_ROWS : rows,
                     sliced ? BDL_CEIL(rows, BDL_SLICE_ROWS) : 0},
      .element_stride = {1, 1, 1, 1, 1},
      .global_stride = {cols * elem, sliced ? cols * elem * BDL_SLICE_ROWS : 0},
  };
  uint8_t packed[DMA_DESC_SIZE_BYTES], readback[DMA_DESC_SIZE_BYTES];
  if (dma_desc_pack(&d, packed) != DMA_OK ||
      dma_desc_buffer_write(id, packed) != DMA_OK ||
      dma_desc_buffer_read(id, readback) != DMA_OK ||
      memcmp(packed, readback, sizeof(packed)))
    fail(0x10 + id);
}

static uint64_t cycle(void) {
  uint64_t value;
  __asm__ volatile("csrr %0, mcycle" : "=r"(value)::"memory");
  return value;
}

// A full-call benchmark times the setup, final fence and status checks in
// its caller. Keep the self-test's inner timer out of that measurement.
#ifdef BDL_EXTERNAL_TIMER
static void execute(void) {
#else
static uint64_t execute(void) {
#endif
  BDL_WRITE(0, (DMA_OP_CSRC << 6) | DMA_STATUS, DMA_STATUS_W1C_MASK);
  BDL_WRITE(0, DMA_SPM_ADDR_H, 0);
  BDL_WRITE(0, DMA_COOR_H, 0);
  BDL_WRITE(0, DMA_BOXDIM_M, 0x10001);
  BDL_WRITE(0, DMA_BOXDIM_H, 1);
  BDL_WRITE(0, DMA_GROUP_CFG, 0);
  BDL_WRITE(0, DMA_BYPASS_CFG, 0);
  __asm__ volatile("csrwi 0x800, 0" ::: "memory");
  bdl_fence();
#ifndef BDL_EXTERNAL_TIMER
  uint64_t start = cycle();
#endif
  bdl_program();
  bdl_fence();
#ifndef BDL_EXTERNAL_TIMER
  uint64_t elapsed = cycle() - start;
#endif
  uintptr_t ame, dma;
  __asm__ volatile("csrr %0, 0x800" : "=r"(ame)::"memory");
  __asm__ volatile(".insn i 0x0b, 0, %0, x0, %1"
                   : "=r"(dma)
                   : "i"((DMA_OP_CSRR << 6) | DMA_STATUS)
                   : "memory");
  if ((ame & 1) || *(volatile uint32_t *)0x00c30198UL)
    fail(0x20);
  if (dma & (DMA_STATUS_CH0_ERROR | DMA_STATUS_CH1_ERROR |
             DMA_STATUS_CH0_EVT_TIMEOUT | DMA_STATUS_CH1_EVT_TIMEOUT))
    fail(0x21);
  // STATUS[3:1] latches protocol, uncorrectable ECC and window errors.
  if (*(volatile uint32_t *)RA_SPM_APB_BASE & 0xe)
    fail(0x22);
  // Vector MEM_IRQ_STATUS[3:0] retains LSU failures after queue retirement.
  if ((BDL_RELU || BDL_RVV_EVENTS) &&
      (*(volatile uint32_t *)(RA_RVV_DEBUG_BASE + 0x29c) & 0xf))
    fail(0x23);
#ifndef BDL_EXTERNAL_TIMER
  return elapsed;
#endif
}

#endif
