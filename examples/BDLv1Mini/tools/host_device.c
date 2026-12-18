// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
// Run the actual emitted C loops, packing, DMA coordinate macros, unpacking,
// guards and scalar checker. Only the board and instruction primitives are
// mocked. The Python simulator separately exercises asynchronous hazards.
// Reserve the board's DDR window in zero-initialized storage. Only pages
// corresponding to the selected dimensions are touched.

#include "tiles.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BUDDY_BDL_H
#define BUDDY_BDL_BOARD_H
static _Alignas(128) unsigned char ddr[254 * 1024 * 1024], spm[256 * 1024];
#define DDR_BEGIN ((uintptr_t)ddr)
#define DDR_END (DDR_BEGIN + sizeof(ddr))
static unsigned char *buffers[4];
static unsigned heights[4], widths[4], bytes[4], arrivals[64];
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
#define BDL_DMA transfer
static void transfer(unsigned store, unsigned desc, unsigned event,
                     unsigned addr, unsigned row, unsigned rows,
                     unsigned height, unsigned width) {
  assert(desc < 4 && heights[desc] == rows && widths[desc] == width);
  assert(store == (desc == 3) && event < 64 && addr % 32 == 0);
  assert(BDL_COORD_ROW(row, rows) <= UINT16_MAX &&
         BDL_COORD_SLICE(row, rows) <= UINT16_MAX);
  assert(rows <= 65536 || BDL_COORD_ROW(row, rows) + height <= BDL_SLICE_ROWS);
  unsigned y =
      BDL_COORD_ROW(row, rows) + BDL_COORD_SLICE(row, rows) * BDL_SLICE_ROWS;
  assert(y == row && y + height <= rows);
  unsigned char *p = buffers[desc] + y * width * bytes[desc];
  unsigned count = height * width * bytes[desc];
  if (store)
    memcpy(p, at(addr, count), count);
  else
    memcpy(at(addr, count), p, count);
  arrivals[event]++;
}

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

static void bdl_relu(unsigned addr, unsigned n) {
  for (unsigned i = 0; i < n; i++) {
    int32_t x;
    unsigned char *p = at(addr + 4 * i, 4);
    memcpy(&x, p, 4);
    if (x < 0)
      memset(p, 0, 4);
  }
}

#define bdl_config()
#define bdl_bind(id) assert(arrivals[id] == 0)
#define bdl_m_arrive(id) (++arrivals[id])
#define bdl_wait(id, count) assert(arrivals[id] == (count))
#define bdl_clear(id) (arrivals[id] = 0)
#define bdl_ack(id)
#define bdl_unbind(id)
#define bdl_fence()
#define setup_board()
#define execute() (bdl_program(), 0)
#define uart_put_hex32(i) printf("%x", i)
#define uart_put_hex64(i) printf("%llx", (unsigned long long)(i))
#define uart_put_dec32(i) printf("%u", (unsigned)(i))
#define uart_puts(s) fputs(s, stdout)
#define fail(code) exit(code)
#define park() exit(0)

#include "selftest.c"

int main(void) { boot_main(); }
