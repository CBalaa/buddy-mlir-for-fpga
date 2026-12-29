// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
// Run the actual emitted C loops, packing, DMA coordinate macros, unpacking,
// guards and scalar checker. Only the board and instruction primitives are
// mocked. The Python simulator separately exercises asynchronous hazards.
// Reserve the board's DDR window in zero-initialized storage. Only pages
// corresponding to the selected dimensions are touched.

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BDL_HOST_DEVICE
#define BUDDY_BDL_BOARD_H
static _Alignas(128) unsigned char ddr[254 * 1024 * 1024], spm[256 * 1024];
#define DDR_BEGIN ((uintptr_t)ddr)
#define DDR_END (DDR_BEGIN + sizeof(ddr))
static unsigned char *buffers[4];
static unsigned heights[4], widths[4], bytes[4], arrivals[64];
enum phase { FREE, BOUND, WAITED, CLEARED, ACKNOWLEDGED };
static enum phase events[64];
static int descriptor_event[4] = {-1, -1, -1, -1};
static int8_t matrices[8][16][32];
static uint32_t acc[8][16][16];

static void install(unsigned id, void *data, unsigned rows, unsigned cols,
                    unsigned elem) {
  assert(id < 4 && elem == (id < 2 ? 1 : 4));
  assert(!((uintptr_t)data % 128));
  assert((uintptr_t)data >= DDR_BEGIN && (uintptr_t)data < DDR_END &&
         rows * (uintptr_t)cols * elem <= DDR_END - (uintptr_t)data);
  buffers[id] = data;
  heights[id] = rows;
  widths[id] = cols;
  bytes[id] = elem;
}

static unsigned char *at(unsigned addr, unsigned count) {
  assert(addr >= 0x10000000 && count <= sizeof(spm) &&
         addr <= 0x10000000 + sizeof(spm) - count);
  return spm + (addr - 0x10000000);
}

#define DMA_DIR_LOAD 0
#define DMA_DIR_STORE 1
#define BDL_DMA_BOX transfer
static void transfer(unsigned store, unsigned desc, unsigned event,
                     unsigned addr, unsigned row, unsigned col, unsigned rows,
                     unsigned height, unsigned width);

#define bdl_mload_b bdl_mload_a
static void bdl_mload_a(unsigned r, unsigned addr, unsigned stride) {
  assert(r < 8);
  for (int i = 0; i < 16; i++)
    memcpy(matrices[r][i], at(addr + i * stride, 32), 32);
}

static void bdl_mload_c(unsigned r, unsigned addr, unsigned stride) {
  assert(r >= 8 && r < 16);
  for (int i = 0; i < 16; i++)
    memcpy(acc[r - 8][i], at(addr + i * stride, 64), 64);
}

static void bdl_mstore(unsigned r, unsigned addr, unsigned stride) {
  assert(r >= 8 && r < 16);
  for (int i = 0; i < 16; i++)
    memcpy(at(addr + i * stride, 64), acc[r - 8][i], 64);
}

static void bdl_mma(unsigned r, unsigned a, unsigned b) {
  assert(r >= 8 && r < 16 && a < 8 && b < 8);
  for (int i = 0; i < 16; i++)
    for (int j = 0; j < 16; j++)
      for (int k = 0; k < 32; k++)
        acc[r - 8][i][j] += matrices[a][i][k] * matrices[b][j][k];
}

static void bdl_mul(unsigned r, unsigned a, unsigned b) {
  assert(r >= 8 && r < 16);
  memset(acc[r - 8], 0, sizeof(acc[r - 8]));
  bdl_mma(r, a, b);
}

static void bdl_v_add(unsigned dst, unsigned lhs, unsigned rhs, unsigned n) {
  assert(n == 256);
  for (unsigned i = 0; i < n; ++i) {
    uint32_t a, b;
    memcpy(&a, at(lhs + 4 * i, 4), 4);
    memcpy(&b, at(rhs + 4 * i, 4), 4);
    a += b;
    memcpy(at(dst + 4 * i, 4), &a, 4);
  }
}

static void bdl_relu(unsigned addr, unsigned n) {
  for (unsigned i = 0; i < n; i++) {
    int32_t x;
    unsigned char *p = at(addr + 4 * i, 4);
    memcpy(&x, p, 4);
    if (x < 0)
      memset(p, 0, 4);
  }
}

// Events may now survive a loop backedge. Do not reset their state as
// each tile starts. Check quiescence only after the entire program exits.
static void bdl_bind(unsigned id) {
  assert(id < 64 && events[id] == FREE && arrivals[id] == 0);
  events[id] = BOUND;
}

static void bdl_m_arrive(unsigned id) {
  assert(id < 64 && events[id] == BOUND);
  ++arrivals[id];
}

#define bdl_v_arrive bdl_m_arrive

static void bdl_wait(unsigned id, unsigned count) {
  assert(id < 64 && events[id] == BOUND && count && arrivals[id] == count);
  events[id] = WAITED;
}

static void bdl_clear(unsigned id) {
  assert(id < 64 && events[id] == WAITED);
  arrivals[id] = 0;
  events[id] = CLEARED;
}

static void bdl_ack(unsigned id) {
  assert(id < 64 && events[id] == CLEARED);
  events[id] = ACKNOWLEDGED;
}

static void bdl_unbind(unsigned id) {
  assert(id < 64 && events[id] == ACKNOWLEDGED);
  events[id] = FREE;
  for (unsigned desc = 0; desc < 4; ++desc)
    if (descriptor_event[desc] == (int)id)
      descriptor_event[desc] = -1;
}

static uint64_t check_completion(void) {
  for (int i = 0; i < 64; ++i)
    assert(events[i] == FREE);
  return 0;
}

#define bdl_config()
#define bdl_fence()
#define setup_board()
#define execute() (bdl_program(), check_completion())
#define uart_put_hex32(i) printf("%x", i)
#define uart_put_hex64(i) printf("%llx", (unsigned long long)(i))
#define uart_put_dec32(i) printf("%u", (unsigned)(i))
#define uart_puts(s) fputs(s, stdout)
#define fail(code) exit(code)
#define park() exit(0)

#include "selftest.c"

// The generated kernel sets BDL_DIRECT_CD before including tiles.h.
static void transfer(unsigned store, unsigned desc, unsigned event,
                     unsigned addr, unsigned row, unsigned col, unsigned rows,
                     unsigned height, unsigned width) {
  assert(desc < 4 && heights[desc] == rows && col <= UINT16_MAX &&
         col + width <= widths[desc]);
  assert(store == (desc == 3) && event < 64 && addr % 32 == 0);
  assert(events[event] == BOUND);
#if BDL_PANEL_PIPELINE
  // One binding covers two adjacent K256 subtiles per immutable descriptor.
  static unsigned first[4], extent[4];
  unsigned size = height * width * bytes[desc];
  if (descriptor_event[desc] == -1) {
    first[desc] = addr;
    extent[desc] = size;
  } else {
    assert(desc < 2 && descriptor_event[desc] == (int)event && extent[desc]);
    assert(addr + size <= first[desc] || first[desc] + extent[desc] <= addr);
    extent[desc] = 0;
  }
#else
  assert(descriptor_event[desc] == -1);
#endif
  descriptor_event[desc] = (int)event;
  assert(BDL_COORD_ROW(row, rows) <= UINT16_MAX &&
         BDL_COORD_SLICE(row, rows) <= UINT16_MAX);
  assert(rows <= 65536 || BDL_COORD_ROW(row, rows) + height <= BDL_SLICE_ROWS);
  unsigned y =
      BDL_COORD_ROW(row, rows) + BDL_COORD_SLICE(row, rows) * BDL_SLICE_ROWS;
  assert(y == row && y + height <= rows);
  unsigned rowBytes = width * bytes[desc];
  for (unsigned i = 0; i < height; ++i) {
    unsigned char *p =
        buffers[desc] + ((y + i) * widths[desc] + col) * bytes[desc];
    unsigned char *q = at(addr + i * rowBytes, rowBytes);
    if (store)
      memcpy(p, q, rowBytes);
    else
      memcpy(q, p, rowBytes);
  }
  arrivals[event]++;
}

int main(void) { boot_main(); }
