//===- bdl.h - Single-hart BDLv1-mini issue primitives -----------*- C -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_BDL_H
#define BUDDY_BDL_H

#include "tiles.h"

// The host exercises the same tile macros with emulated issue primitives.
#ifndef BDL_HOST_DEVICE
#include "dma.h"
#include <stdint.h>

// The target plan numbers bytes from the legacy engine window. Patch15
// maps the same four banks at their local addresses for every engine.
#ifdef BDL_PATCH15
#define BDL_SPM_BASE 0x00a00000UL
#define BDL_SPM_CTRL 3u
#else
#define BDL_SPM_BASE 0x10000000UL
#define BDL_SPM_CTRL 1u
#endif
static inline uintptr_t bdl_spm(uintptr_t address) {
  return address - 0x10000000UL + BDL_SPM_BASE;
}

static inline void bdl_fence(void) {
  __asm__ volatile("fence iorw, iorw" ::: "memory");
}

// Ztt v0.7. The encoded x numbers in matrix fields denote matrix
// registers, independent of integer register allocation. The compiler
// allocates scalar address and stride operands in the usual way.
static inline __attribute__((always_inline)) void bdl_config(void) {
  __asm__ volatile(".insn 4, 0xd640002b\n\t"
                   ".insn r 0x2b, 0, 0x6b, x0, %0, x0\n\t"
                   ".insn r 0x2b, 0, 0x6b, x0, %0, x2\n\t"
                   ".insn r 0x2b, 0, 0x6b, x0, %1, x1\n\t"
                   ".irp reg,0,1,2,3,4,5,6,7\n\t"
                   ".insn r 0x2b, 0, 0x51, x\\reg, %2, x3\n\t"
                   ".endr\n\t"
                   ".irp reg,8,9,10,11,12,13,14,15\n\t"
                   ".insn r 0x2b, 0, 0x51, x\\reg, %3, x1\n\t"
                   ".endr" ::"r"(16),
                   "r"(32), "r"(0x40000008), "r"(0x40000020)
                   : "memory");
}

#define BDL_MEMORY(op, reg, address, stride)                                   \
  __asm__ volatile(".insn r 0x2b, 0, " #op ", x%0, %1, %2" ::"i"(reg),         \
                   "r"(bdl_spm(address)), "r"((uintptr_t)(stride))             \
                   : "memory")
#define bdl_mload_a(reg, address, stride) BDL_MEMORY(0x54, reg, address, stride)
// B role occupies bit 11 of the instruction, bit 4 of the rd field.
#define bdl_mload_b(reg, address, stride)                                      \
  BDL_MEMORY(0x54, (16 + (reg)), address, stride)
// The verified four-panel layout aligns each row base and both SPM
// windows to TK bytes. Fold the direction into that base once per row.
// XOR with a K32 offset cannot carry into the panel or bank selector.
#if defined(BDL_PANEL_PIPELINE) && BDL_K == 4 * BDL_TK &&                      \
    (BDL_TK == 64 || BDL_TK == 128 || BDL_TK == 256)
#define BDL_LOAD_XOR_K(reg, base, mask, offset, stride)                        \
  do {                                                                         \
    _Static_assert((offset) >= 0 && (offset) < BDL_TK &&                       \
                       BDL_SPM_BASE % BDL_TK == 0,                             \
                   "K offset or SPM window incompatible with panel flip");     \
    uintptr_t bdlKAddress;                                                     \
    __asm__ volatile("xori %0, %1, %2\n\t"                                     \
                     ".insn r 0x2b, 0, 0x54, x%3, %0, %4"                      \
                     : "=&r"(bdlKAddress)                                      \
                     : "r"(bdl_spm(base) ^ (uintptr_t)(mask)), "I"(offset),    \
                       "i"(reg), "r"((uintptr_t)(stride))                      \
                     : "memory");                                              \
  } while (0)
#else
// Calculate the K-direction offset in the same asm as its matrix load.
// Only the row base and direction mask stay live between hardware issues.
#define BDL_LOAD_XOR_K(reg, base, mask, offset, stride)                        \
  do {                                                                         \
    _Static_assert((offset) >= 0 && (offset) <= 2047,                          \
                   "K offset must fit a nonnegative xori immediate");          \
    uintptr_t bdlKAddress;                                                     \
    __asm__ volatile("xori %0, %2, %3\n\t"                                     \
                     "add %0, %0, %1\n\t"                                      \
                     ".insn r 0x2b, 0, 0x54, x%4, %0, %5"                      \
                     : "=&r"(bdlKAddress)                                      \
                     : "r"(bdl_spm(base)), "r"((uintptr_t)(mask)),             \
                       "I"(offset), "i"(reg), "r"((uintptr_t)(stride))         \
                     : "memory");                                              \
  } while (0)
#endif
#define bdl_mload_a_k(reg, base, mask, offset, stride)                         \
  BDL_LOAD_XOR_K(reg, base, mask, offset, stride)
#define bdl_mload_b_k(reg, base, mask, offset, stride)                         \
  BDL_LOAD_XOR_K((16 + (reg)), base, mask, offset, stride)
#define bdl_mload_c(acc, address, stride) BDL_MEMORY(0x54, acc, address, stride)
#define bdl_mstore(acc, address, stride) BDL_MEMORY(0x56, acc, address, stride)
#define bdl_mma(acc, a, b)                                                     \
  __asm__ volatile(".insn r 0x2b, 0, 0x4a, x%0, x%1, x%2" ::"i"(acc), "i"(a),  \
                   "i"(b)                                                      \
                   : "memory")
#define bdl_mul(acc, a, b)                                                     \
  __asm__ volatile(".insn r 0x2b, 0, 0x6c, x%0, x%1, x%2" ::"i"(acc), "i"(a),  \
                   "i"(b)                                                      \
                   : "memory")

#ifndef BDL_RVV_EVENTS
#define BDL_RVV_EVENTS 0
#endif
#define BDL_WRITE(form, imm, value)                                            \
  __asm__ volatile(".insn i 0x0b, " #form                                      \
                   ", x0, %0, %1" ::"r"((uintptr_t)(value)),                   \
                   "i"(imm)                                                    \
                   : "memory")
#define BDL_ZERO(form, imm)                                                    \
  __asm__ volatile(".insn i 0x0b, " #form ", x0, x0, %0"                       \
                   :                                                           \
                   : "i"(imm)                                                  \
                   : "memory")
#define bdl_m_arrive(id) BDL_ZERO(3, 4 * (id) + 1)
#if BDL_RVV_EVENTS
// RVV0 (bit 4, valid bit 14) leaves unrelated RVM work in flight.
// m.arrive still signals completion of the RVM prefix. The verifier pairs each
// acknowledgement with its immediate unbind. Emit both in one asm block:
// v.inquire returns five bits, so the dependent shift creates a real zero
// register value for Patch15 only after the preceding v.clear has retired.
#define bdl_bind(id) BDL_WRITE(1, 16 * (id), 0x4010)
#define bdl_wait(id, count) BDL_WRITE(2, 128 + (id), count)
#define bdl_clear(id) BDL_ZERO(2, 192 + (id))
#define bdl_ack(id) ((void)0)
// Manual §5.2 and §5.5. Query the bound event immediately before arrive.
// Even with rd=x0 the RVV event queue saves masterId and orders the pair.
#define bdl_v_arrive(id)                                                       \
  __asm__ volatile(".insn i 0x0b, 2, x0, x0, %0\n\t"                           \
                   ".insn i 0x0b, 2, x0, x0, %1" ::"i"(id),                    \
                   "i"(64 + (id))                                              \
                   : "memory")
#define bdl_unbind(id)                                                         \
  do {                                                                         \
    uintptr_t reply;                                                           \
    __asm__ volatile(".insn i 0x0b, 2, %0, x0, %1\n\t"                         \
                     "srli %0, %0, 5\n\t"                                      \
                     ".insn i 0x0b, 1, x0, %0, %2"                             \
                     : "=&r"(reply)                                            \
                     : "i"(id), "i"(16 * (id))                                 \
                     : "memory");                                              \
  } while (0)
#else
// RVM0 (bit 8, valid bit 14). Reading 0x811 orders operations.
// Its value is not a completion flag.
#define bdl_bind(id) BDL_WRITE(1, 16 * (id), 0x4100)
#define bdl_wait(id, count) BDL_WRITE(3, 4 * (id) + 2, count)
#define bdl_clear(id) BDL_ZERO(3, 4 * (id) + 3)
#define bdl_ack(id) __asm__ volatile("csrr x0, 0x811" ::: "memory")
// Event control writes require a real GPR even when writing zero.
// Encoding rs1=x0 traps on Patch15. Keep both instructions together.
#define bdl_unbind(id)                                                         \
  do {                                                                         \
    uintptr_t zeroReg;                                                         \
    __asm__ volatile("li %0, 0\n\t.insn i 0x0b, 1, x0, %0, %1"                 \
                     : "=r"(zeroReg)                                           \
                     : "i"(16 * (id))                                          \
                     : "memory");                                              \
  } while (0)

#endif

// E_ARRIVE configures the *next* same-hart launch. Keep them adjacent
// and use immutable descriptors, so overlap never rewrites an in-flight
// descriptor. The event channel field is a hint, not a queue selection.
// Preserve the row-only interface used by the standalone E6 probes.
#define BDL_DMA(dir, desc, id, spm, row, rows, height, width)                  \
  BDL_DMA_BOX(dir, desc, id, spm, row, 0, rows, height, width)
// Per-call invariant only for entirely two-dimensional descriptors.
// Preserve every write if any operand can use nonzero slice coordinates.
#if defined(BDL_HOIST_ZERO_SLICE) && BDL_A_ROWS <= 65536 &&                    \
    BDL_B_ROWS <= 65536 && BDL_CD_ROWS <= 65536
#define BDL_FIXED_SLICE 1
#define BDL_SET_SLICE(row, rows) ((void)0)
#else
#define BDL_FIXED_SLICE 0
#define BDL_SET_SLICE(row, rows)                                               \
  BDL_WRITE(0, DMA_COOR_M, BDL_COORD_SLICE(row, rows))
#endif

#define BDL_DMA_BOX(dir, desc, id, spm, row, col, rows, height, width)         \
  do {                                                                         \
    const uint32_t exec = DMA_EXEC_PACK(                                       \
        dir, DMA_MODE_DESC, desc, 1, DMA_EV_MODE_LOCAL, DMA_EV_ROLE_PRODUCER,  \
        (dir) == DMA_DIR_LOAD ? DMA_EV_CH0 : DMA_EV_CH1, 0, 0);                \
    BDL_WRITE(0, DMA_SPM_ADDR_L, bdl_spm(spm));                                \
    BDL_WRITE(0, DMA_BOXDIM_L, ((height) << 16) | (width));                    \
    BDL_WRITE(0, DMA_COOR_L,                                                   \
              ((uintptr_t)BDL_COORD_ROW(row, rows) << 16) | (col));            \
    BDL_SET_SLICE(row, rows);                                                  \
    __asm__ volatile(                                                          \
        ".insn i 0x0b, 0, x0, x0, %0\n\t"                                      \
        ".insn i 0x0b, 0, x0, %1, %2" ::"i"((DMA_OP_E_ARRIVE << 6) | (id)),    \
        "r"(exec), "i"((DMA_OP_LAUNCH << 6) | DMA_EXEC)                        \
        : "memory");                                                           \
  } while (0)

#ifdef BDL_PANEL_PIPELINE
// VLEN=256, so e32,m8 holds an entire 64-column row. Each verified add
// covers four contiguous rows. Increment the three base pointers in place,
// freeing the scalar registers between chunks of the matrix issue stream.
#define BDL_ADD_ROW                                                            \
  "vle32.v v8, (%1)\n\t"                                                       \
  "vle32.v v16, (%2)\n\t"                                                      \
  "vadd.vv v8, v8, v16\n\t"                                                    \
  "vse32.v v8, (%0)\n\t"
static inline
    __attribute__((always_inline)) void bdl_v_add4(uintptr_t dst, uintptr_t lhs,
                                                   uintptr_t rhs) {
  dst = bdl_spm(dst);
  lhs = bdl_spm(lhs);
  rhs = bdl_spm(rhs);
  __asm__ volatile(
      "vsetvli zero, %3, e32, m8, ta, ma\n\t" BDL_ADD_ROW ".rept 3\n\t"
      "addi %0, %0, 256\n\t"
      "addi %1, %1, 256\n\t"
      "addi %2, %2, 256\n\t" BDL_ADD_ROW ".endr"
      : "+&r"(dst), "+&r"(lhs), "+&r"(rhs)
      : "r"(64)
      : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}
#undef BDL_ADD_ROW
#define bdl_v_add(dst, lhs, rhs, count)                                        \
  do {                                                                         \
    _Static_assert((count) == 4 * 64, "expected four 64-column rows");         \
    bdl_v_add4(dst, lhs, rhs);                                                 \
  } while (0)
#endif

// Only one vector group is live. The following explicit bdl_fence()
// orders RVV stores before the DMA submit. No v.wfe drain is assumed.
static inline __attribute__((always_inline)) void bdl_relu(uintptr_t spm,
                                                           uintptr_t count) {
  spm = bdl_spm(spm);
  while (count) {
    uintptr_t vl;
    __asm__ volatile("vsetvli %0, %1, e32, m1, ta, ma\n\t"
                     "vle32.v v8, (%2)\n\t"
                     "vmax.vx v8, v8, zero\n\t"
                     "vse32.v v8, (%2)"
                     : "=&r"(vl)
                     : "r"(count), "r"(spm)
                     : "memory", "v8");
    spm += 4 * vl;
    count -= vl;
  }
}

#endif // BDL_HOST_DEVICE

#ifdef BDL_HOST_DEVICE
// Reuse the host's matrix-load checks with the identical effective address.
#define bdl_mload_a_k(reg, base, mask, offset, stride)                         \
  bdl_mload_a(reg, (base) + ((mask) ^ (offset)), stride)
#define bdl_mload_b_k(reg, base, mask, offset, stride)                         \
  bdl_mload_b(reg, (base) + ((mask) ^ (offset)), stride)
#endif
#endif // BUDDY_BDL_H
