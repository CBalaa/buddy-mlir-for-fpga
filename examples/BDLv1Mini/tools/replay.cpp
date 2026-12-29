//===- replay.cpp - Run a BDLv1-mini self-test BIN offline ---------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//
//
// Standalone C++17 interpreter for the instructions used by device.py, from
// _start through the firmware's scalar reference, guard checks, UART and WFI.
// No dependence on plan.json, disassembly, generated C or vendor headers.
// Engines retire synchronously here. See docs/BDLv1Mini/Replay.md for scope.
//
//===----------------------------------------------------------------------===//

#include <charconv>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>

namespace {
using Word = uint64_t;
constexpr Word DDR = 0x80000000;
Word spmBase = 0x10000000;
constexpr Word APB = 0xc00000, UART = 0x50000;
constexpr Word TextEnd = DDR + 0x20000;
Word pageTables = TextEnd;
constexpr unsigned NoEvent = 64;

// Run one isolated, little-endian machine per invocation. Keep 256 MiB of DDR
// in zero-initialized static storage so only touched host pages are committed.
uint8_t ddr[1 << 28], spm[1 << 18];
uint32_t apb[0x60000 / 4], dmaReg[64];
Word pc = DDR, nextPC, x[32], csr[4096], steps, mmaCount, dmaCount, rvvCount;
uint32_t insn;
std::string uart;
bool baudLatch, frozen, vectorStores;
unsigned expectedCompletionMode = 1;
bool completionModeWritten, panelReady;
unsigned uartDivisor, divisorBytes;
enum class Phase { Free, Bound, Waited, Cleared, Acknowledged };
struct Event {
  Phase phase;
  Word count;
  bool vectorConsumer;
} events[NoEvent];
unsigned pendingDMA = NoEvent, clearing = NoEvent;
// An immutable descriptor can feed two disjoint slices of a single binding.
unsigned descriptorEvent[4] = {NoEvent, NoEvent, NoEvent, NoEvent};
Word firstAddress[4], firstSize[4];
unsigned vectorQuery = NoEvent, vectorDone = NoEvent;
unsigned dims[3];
bool configured[16], initialized[16], bRole[8];
int8_t matrix[8][16][32];
uint32_t acc[8][16][16], v8[64], v16[64];
unsigned vectorStage, addRows;

[[noreturn]] void fail(const char *reason) {
  std::fprintf(stderr,
               "BIN replay failed at step %" PRIu64 ", pc=0x%08" PRIx64
               ", instruction=0x%08" PRIx32 " (%s)\n",
               steps, pc, insn, reason);
  if (!uart.empty())
    std::fprintf(stderr, "UART output\n%s\n", uart.c_str());
  std::exit(1);
}

void require(bool ok, const char *reason) {
  if (!ok)
    fail(reason);
}

// Bit operations use unsigned values for RV64 wraparound, including PC offsets.
Word mask(unsigned width) { return (Word{1} << width) - 1; }
Word bits(Word value, unsigned offset, unsigned width) {
  return (value >> offset) & mask(width);
}
Word sext(Word value, unsigned width) {
  Word sign = Word{1} << (width - 1);
  return ((value & mask(width)) ^ sign) - sign;
}
Word asr(Word value, unsigned amount) {
  return value >> 63 ? ~((~value) >> amount) : value >> amount;
}

uint8_t *memory(Word address, unsigned bytes) {
  require(bytes && bytes <= sizeof(ddr) && address >= DDR &&
              address <= DDR + sizeof(ddr) - bytes,
          "DDR address out of range");
  return ddr + (address - DDR);
}

uint32_t &port(Word address) {
  require(address >= APB && address < APB + sizeof(apb) &&
              (address < 0xc51000 || address >= 0xc54000),
          "APB address out of range");
  return apb[(address - APB) / 4];
}

Word load(Word address, unsigned bytes) {
  require(bytes && bytes <= 8 && address % bytes == 0, "invalid scalar load");
  if (address >= DDR) {
    Word value = 0;
    std::memcpy(&value, memory(address, bytes), bytes);
    return value;
  }
  require(bytes == 4, "expected 32-bit MMIO load");
  if (address == UART + 0x14)
    return 0x60; // TX empty and idle
  if (address == 0xc301b4)
    return (port(0xc301b0) & 2) != 0; // TLB setup acknowledged
  if (address == 0xc10000)
    return frozen;
  return port(address);
}

void store(Word address, unsigned bytes, Word value) {
  require(bytes && bytes <= 8 && address % bytes == 0, "invalid scalar store");
  if (address >= DDR) {
    std::memcpy(memory(address, bytes), &value, bytes);
    return;
  }
  require(bytes == 4, "expected 32-bit MMIO store");
  value &= 0xffffffff;
  if (address >= UART && address < UART + 0x20) {
    if (address == UART + 12)
      baudLatch = value & 0x80;
    if (baudLatch && (address == UART || address == UART + 4)) {
      require(value <= 255, "invalid UART divisor byte");
      unsigned byte = (address - UART) / 4;
      unsigned shift = 8 * byte;
      uartDivisor = (uartDivisor & ~(255u << shift)) | (value << shift);
      divisorBytes |= 1u << byte;
    }
    if (address == UART && !baudLatch) {
      require(divisorBytes == 3 && uartDivisor, "missing UART clock divisor");
      require(uart.size() < 512 &&
                  (value == 10 || value == 13 || (value >= 32 && value < 127)),
              "invalid UART output");
      uart.push_back(static_cast<char>(value));
    }
    return;
  }
  require(!frozen || address < 0xc1000c || address > 0xc1002c,
          "write to frozen SPM window");
  require(!dmaCount || address < 0xc50000 || address >= 0xc51000,
          "changed immutable DMA descriptor");
  port(address) = value;
}

// Engine accesses use the firmware's Sv39 page tables. The baseline maps
// both its shared DDR and SPM identically and sets A and D in each leaf.
void checkMapping(Word address, bool write) {
  require(csr[0x180] == (Word{8} << 60 | pageTables >> 12), "unexpected satp");
  Word root = pageTables;
  for (int level = 2; level >= 0; --level) {
    unsigned shift = 12 + 9 * level;
    Word pte = load(root + 8 * bits(address, shift, 9), 8);
    require((pte & 1) && !(pte >> 54), "bad page table entry");
    root = (pte >> 10) << 12;
    if (pte & 0xe) {
      require((pte & 0xc2) == 0xc2 && (!write || (pte & 4)) &&
                  root == (address & ~mask(shift)),
              "bad engine mapping");
      return;
    }
  }
  fail("no leaf in engine page table");
}

uint8_t *local(Word address, unsigned bytes, bool write) {
  require(port(0xc1000c) == (spmBase == 0xa00000 ? 3u : 1u) &&
              port(0xc10010) == spmBase && !port(0xc10014) &&
              port(0xc10018) == spmBase + sizeof(spm) - 1 && !port(0xc1001c),
          "bad SPM window");
  require(bytes && bytes <= sizeof(spm) && address >= spmBase &&
              address <= spmBase + sizeof(spm) - bytes && address % 32 == 0 &&
              bytes % 32 == 0,
          "bad SPM address or alignment");
  checkMapping(address, write);
  frozen = true;
  return spm + (address - spmBase);
}

// Decode the actual 512 bits written through APB by the linked DMA driver.
// Packed 2D/3D descriptors transfer whole rows. A 2D C/D submatrix
// transfers a box of consecutive elements from each wider DDR row.
void launch(Word cmd) {
  require(pendingDMA < NoEvent, "DMA missing arrival");
  bool write = cmd & 1;
  if (write && expectedCompletionMode == 0) {
    require(panelReady, "panel DMA writeback requires E7 acknowledgement");
    panelReady = false;
  }
  require(!vectorStores, "DMA missing vector fence or completion event");
  unsigned desc = bits(cmd, 4, 8);
  require(desc < 4 && write == (desc == 3) &&
              cmd == (0x1004 | desc << 4 | (write ? 0x8001 : 0)),
          "bad DMA descriptor, direction or event role");
  auto field = [desc](unsigned offset, unsigned width) {
    Word value = 0;
    for (unsigned i = 0; i < width; ++i) {
      unsigned bit = offset + i;
      Word data = port(0xc50000 + desc * 64 + (bit / 32) * 4);
      value |= bits(data, bit % 32, 1) << i;
    }
    return value;
  };
  Word elem = field(0, 4), rank = field(4, 4) + 1, base = field(64, 64);
  require(field(17, 8) == desc && !field(8, 9) && !field(25, 39) &&
              !field(191, 42) && !field(275, 42) && !field(397, 64) &&
              !field(461, 51) && elem == (desc < 2 ? 1 : 4) &&
              base % 128 == 0 && base >= DDR + (2 << 20) &&
              base < DDR + sizeof(ddr),
          "bad packed DMA descriptor");
  for (unsigned i = 0; i < 5; ++i)
    require(field(317 + 16 * i, 16) == 1, "bad DMA element stride");

  unsigned width = dmaReg[3] & 65535, height = dmaReg[3] >> 16;
  unsigned col = dmaReg[8] & 65535, y = dmaReg[8] >> 16, z = dmaReg[9];
  require(dmaReg[4] == 0x10001 && dmaReg[5] == 1 && !dmaReg[7] && z < 65536 &&
              !dmaReg[10] && !dmaReg[14] && !dmaReg[16],
          "bad DMA coordinates or bypass");
  Word rows = field(149, 21), pitch = field(233, 21), slice = field(254, 21);
  Word cols = field(128, 21), rowBytes = width * elem;
  bool submatrix = desc >= 2 && rank == 2 && rows <= 65536 && cols <= 65536 &&
                   (width == 32 || width == 64) && cols % width == 0 &&
                   col % width == 0 && height && rows % height == 0 &&
                   y % height == 0;
  require(width && height && height <= 64 && (width == cols || submatrix) &&
              rowBytes <= 256 && pitch == cols * elem && col + width <= cols &&
              y + height <= rows &&
              ((rank == 2 && z == 0 && !slice && !field(170, 21)) ||
               (rank == 3 && rows == 4096 && z < field(170, 21) &&
                slice == pitch * rows)),
          "DMA box outside descriptor");
  Word addr = dmaReg[6], size = rowBytes * height;
  if (descriptorEvent[desc] != NoEvent) {
    require(desc < 2 && descriptorEvent[desc] == pendingDMA &&
                events[pendingDMA].vectorConsumer && firstSize[desc] &&
                (addr + size <= firstAddress[desc] ||
                 firstAddress[desc] + firstSize[desc] <= addr),
            "DMA descriptor still in flight");
    firstSize[desc] = 0;
  } else {
    descriptorEvent[desc] = pendingDMA;
    firstAddress[desc] = addr;
    firstSize[desc] = size;
  }
  for (unsigned row = 0; row < height; ++row) {
    Word address = base + (y + row) * pitch + col * elem + z * slice;
    uint8_t *global = memory(address, rowBytes);
    checkMapping(address, write);
    checkMapping(address + rowBytes - 1, write);
    uint8_t *scratch = local(dmaReg[6] + row * rowBytes, rowBytes, !write);
    if (write)
      std::memcpy(global, scratch, rowBytes);
    else
      std::memcpy(scratch, global, rowBytes);
  }
  ++events[pendingDMA].count;
  pendingDMA = NoEvent;
  ++dmaCount;
}

void requireRVVSetup() {
  require((csr[0x300] & (3 << 9)) && !csr[0x802] && !csr[0x803] &&
              completionModeWritten && csr[0x804] == expectedCompletionMode,
          "missing RVV setup");
}

// Both srli and c.srli are valid. Check the actual dependency in the BIN,
// then let the ordinary scalar decoder execute it with a nonzero result.
void acknowledgeVectorEvent(unsigned id, unsigned rd) {
  require(rd && clearing == id && events[id].vectorConsumer,
          "invalid v.inquire acknowledgement");
  require(pc + 12 <= TextEnd, "truncated v.inquire acknowledgement");
  uint32_t shift, unbind;
  std::memcpy(&shift, memory(pc + 4, 4), 4);
  bool compressedShift = (shift & 3) != 3;
  require(compressedShift ? rd >= 8 && rd < 16 &&
                                (shift & 0xffff) == (0x8015 | ((rd - 8) << 7))
                          : shift == (0x00505013 | (rd << 15) | (rd << 7)),
          "v.inquire requires dependent srli by 5");
  std::memcpy(&unbind, memory(pc + (compressedShift ? 6 : 8), 4), 4);
  require(unbind == (0x100b | (id << 24) | (rd << 15)),
          "v.inquire requires matching Event unbind");
  x[rd] = 0x1f; // masterId and phaseValid occupy only the low five bits.
  events[id].phase = Phase::Acknowledged;
  clearing = NoEvent;
}

void custom(unsigned form, unsigned rd, unsigned rs1, unsigned imm) {
  Word value = x[rs1];
  if (form == 0) {
    unsigned cmd = imm >> 6, id = imm & 63;
    require(rd == 0 || cmd == 1, "invalid DMA destination");
    if (cmd == 0)
      dmaReg[id] = value;
    else if (cmd == 1)
      x[rd] = dmaReg[id];
    else if (cmd == 2)
      dmaReg[id] &= ~value;
    else if (cmd == 3 && id == 11)
      launch(value);
    else if (cmd == 6 && !value && events[id].phase == Phase::Bound)
      pendingDMA = id;
    else
      fail("invalid DMA command or event");
    return;
  }

  bool vector = form == 2;
  unsigned id = form == 1 ? imm / 16 : vector ? imm & 63 : imm / 4;
  require(id < NoEvent && (!vector || imm < 256), "invalid Event ID");
  Event &event = events[id];
  if (vector) {
    requireRVVSetup();
    require(event.vectorConsumer, "wrong Event consumer");
    if (imm < 64) {
      require(!rs1, "invalid v.inquire source");
      if (rd) {
        acknowledgeVectorEvent(id, rd);
      } else {
        require(expectedCompletionMode == 1 || id == 7,
                "early RVV completion requires E7");
        require(event.phase == Phase::Bound && vectorStores &&
                    vectorDone == NoEvent && !vectorStage && !addRows,
                "invalid v.inquire for vector arrival");
        vectorQuery = id;
      }
      return;
    }
  }
  require(!rd, "invalid Event destination");
  bool consumer = vector || (form == 3 && !event.vectorConsumer);
  unsigned kind = vector ? imm / 64 : imm % 4;
  if (form == 1 && imm % 16 == 0) {
    require(rs1, "Event control requires rs1 != x0");
    if ((value == 0x4100 || value == 0x4010) && event.phase == Phase::Free) {
      event.vectorConsumer = value == 0x4010;
      event.phase = Phase::Bound;
    } else if (!value && event.phase == Phase::Acknowledged) {
      for (auto &bound : descriptorEvent)
        if (bound == id)
          bound = NoEvent;
      if (id == vectorDone) {
        if (expectedCompletionMode == 0)
          panelReady = true;
        vectorStores = false;
        vectorDone = NoEvent;
      }
      event.phase = Phase::Free;
    } else
      fail("invalid Event binding");
  } else if (vector && kind == 1 && !rs1 && vectorQuery == id &&
             event.phase == Phase::Bound) {
    ++event.count;
    vectorQuery = NoEvent;
    vectorDone = id;
  } else if (form == 3 && imm % 4 == 1 && !value &&
             event.phase == Phase::Bound) {
    ++event.count;
  } else if (consumer && kind == 2 && value && event.phase == Phase::Bound &&
             event.count == value) {
    event.phase = Phase::Waited;
  } else if (consumer && kind == 3 && !rs1 && event.phase == Phase::Waited &&
             clearing == NoEvent) {
    event.phase = Phase::Cleared;
    event.count = 0;
    clearing = id;
  } else {
    fail("bad Event arrival, wait count or clear");
  }
}

// Ztt v0.7 uses the high rd bit as the B load role. Accumulator arithmetic
// wraps at 32 bits, with no signed overflow in a single 32-element dot.
void ztt(unsigned op, unsigned rd, unsigned lhs, unsigned rhs) {
  Word address = x[lhs], stride = x[rhs];
  if (op == 0x6b) {
    require(!rd && ((rhs < 3 && address == (rhs == 1 ? 32 : 16)) ||
                    (rhs == 4 && !address)),
            "bad Ztt dimensions");
    if (rhs < 3)
      dims[rhs] = address;
    return;
  }
  if (op == 0x51) {
    require(rd < 16 && rhs == (rd < 8 ? 3 : 1) &&
                address == (rd < 8 ? 0x40000008 : 0x40000020),
            "bad Ztt element type");
    configured[rd] = true;
    initialized[rd] = false;
    return;
  }
  require(dims[0] && dims[1] && dims[2], "missing Ztt configuration");
  if (op == 0x54 || op == 0x56) {
    bool write = op == 0x56;
    unsigned reg = rd & 15, bytes = reg < 8 ? 32 : 64;
    require(configured[reg] && rd < 24 &&
                (!write || (reg >= 8 && initialized[reg])),
            "invalid matrix memory role or register");
    require(stride >= bytes && stride <= 256 &&
                (address & 4095) + 15 * stride + bytes <= 4096,
            "bad matrix stride or page crossing");
    for (unsigned i = 0; i < 16; ++i) {
      uint8_t *row = local(address + stride * i, bytes, write);
      if (write)
        std::memcpy(row, acc[reg - 8][i], bytes);
      else if (reg < 8)
        std::memcpy(matrix[reg][i], row, bytes);
      else
        std::memcpy(acc[reg - 8][i], row, bytes);
    }
    initialized[reg] = true;
    if (reg < 8)
      bRole[reg] = rd >= 16;
    return;
  }
  require((op == 0x4a || op == 0x6c) && rd >= 8 && rd < 16 && lhs < 8 &&
              rhs < 8 && configured[rd] && (op == 0x6c || initialized[rd]) &&
              initialized[lhs] && initialized[rhs] && !bRole[lhs] && bRole[rhs],
          "invalid MMA operands");
  if (op == 0x6c) {
    std::memset(acc[rd - 8], 0, sizeof(acc[rd - 8]));
    initialized[rd] = true;
  }
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j) {
      int32_t sum = 0;
      for (int k = 0; k < 32; ++k)
        sum += matrix[lhs][i][k] * matrix[rhs][j][k];
      acc[rd - 8][i][j] += static_cast<uint32_t>(sum);
    }
  ++mmaCount;
}

// VLEN=256. ReLU uses e32/m1 and the overlap epilogue uses e32/m8.
void rvv(unsigned rd, unsigned rs1) {
  requireRVVSetup();
  if ((insn & 0xfff07fff) == 0x0d307057) {
    require(!vectorStage && !addRows && rs1 && x[rs1] == 64 &&
                vectorDone == NoEvent && !panelReady,
            "bad RVV add vsetvli");
    addRows = 4;
    return;
  }
  if (addRows) {
    switch (vectorStage) {
    case 0:
      require((insn & 0xfff07fff) == 0x02006407, "expected vle32.v v8");
      std::memcpy(v8, local(x[rs1], sizeof(v8), false), sizeof(v8));
      break;
    case 1:
      require((insn & 0xfff07fff) == 0x02006807, "expected vle32.v v16");
      std::memcpy(v16, local(x[rs1], sizeof(v16), false), sizeof(v16));
      break;
    case 2:
      require(insn == 0x02880457, "expected vadd.vv v8,v8,v16");
      for (int lane = 0; lane < 64; ++lane)
        v8[lane] += v16[lane];
      ++rvvCount;
      break;
    case 3:
      require((insn & 0xfff07fff) == 0x02006427, "expected vse32.v v8");
      std::memcpy(local(x[rs1], sizeof(v8), true), v8, sizeof(v8));
      vectorStores = true;
      --addRows;
      break;
    }
    vectorStage = (vectorStage + 1) % 4;
    return;
  }
  require(expectedCompletionMode == 1, "ReLU requires RVV completion mode 1");
  switch (vectorStage) {
  case 0:
    require((insn & 0xfff0707f) == 0x0d007057 && rd && rs1 && x[rs1] &&
                x[rs1] % 8 == 0,
            "bad RVV vsetvli");
    x[rd] = 8;
    break;
  case 1:
    require((insn & 0xfff07fff) == 0x02006407, "expected vle32.v v8");
    std::memcpy(v8, local(x[rs1], 32, false), 32);
    break;
  case 2:
    require(insn == 0x1e804457, "expected vmax.vx v8,v8,zero");
    for (int lane = 0; lane < 8; ++lane)
      if (v8[lane] >> 31)
        v8[lane] = 0;
    ++rvvCount;
    break;
  case 3:
    require((insn & 0xfff07fff) == 0x02006427, "expected vse32.v v8");
    std::memcpy(local(x[rs1], 32, true), v8, 32);
    vectorStores = true;
    break;
  }
  vectorStage = (vectorStage + 1) % 4;
}

// Quadrants 0, 1 and 2 of RV64C. Primed registers map to x8..x15.
void compressed() {
  auto field = [](unsigned p, unsigned n) { return bits(insn, p, n); };
  unsigned q = insn & 3, f = field(13, 3), d = field(7, 5), r = field(2, 5),
           l1 = 8 + field(7, 3), r1 = 8 + field(2, 3);
  Word imm = sext((field(12, 1) << 5) | r, 6);
  if (!q) { // addi4spn and register-relative memory
    if (f == 0) {
      require((insn & 0x1fe0) != 0, "invalid c.addi4spn");
      x[r1] = x[2] + ((field(7, 4) << 6) | (field(11, 2) << 4) |
                      (field(5, 1) << 3) | (field(6, 1) << 2));
    } else if (f == 2 || f == 6) {
      Word a = x[l1] +
               ((field(5, 1) << 6) | (field(10, 3) << 3) | (field(6, 1) << 2));
      if (f == 2)
        x[r1] = sext(load(a, 4), 32);
      else
        store(a, 4, x[r1]);
    } else if (f == 3 || f == 7) {
      Word a = x[l1] + ((field(5, 2) << 6) | (field(10, 3) << 3));
      if (f == 3)
        x[r1] = load(a, 8);
      else
        store(a, 8, x[r1]);
    } else
      fail("unsupported compressed instruction");
  } else if (q == 1) { // ALU, unconditional jump and branches against zero
    if (f == 0)
      x[d] += imm;
    else if (f == 1) {
      require(d, "invalid c.addiw");
      x[d] = sext(x[d] + imm, 32);
    } else if (f == 2)
      x[d] = imm;
    else if (f == 3) {
      require(imm, "zero c.addi16sp or c.lui immediate");
      if (d == 2)
        x[2] +=
            sext((field(12, 1) << 9) | (field(3, 2) << 7) | (field(5, 1) << 6) |
                     (field(2, 1) << 5) | (field(6, 1) << 4),
                 10);
      else
        x[d] = imm << 12;
    } else if (f == 4) {
      unsigned op = field(10, 2);
      if (op == 0)
        x[l1] >>= imm & 63;
      else if (op == 1)
        x[l1] = asr(x[l1], imm & 63);
      else if (op == 2)
        x[l1] &= imm;
      else
        switch ((field(12, 1) << 2) | field(5, 2)) {
        case 0:
          x[l1] -= x[r1];
          break;
        case 1:
          x[l1] ^= x[r1];
          break;
        case 2:
          x[l1] |= x[r1];
          break;
        case 3:
          x[l1] &= x[r1];
          break;
        case 4:
          x[l1] = sext(x[l1] - x[r1], 32);
          break;
        case 5:
          x[l1] = sext(x[l1] + x[r1], 32);
          break;
        default:
          fail("unsupported compressed instruction");
        }
    } else if (f == 5) {
      nextPC = pc + sext((field(12, 1) << 11) | (field(8, 1) << 10) |
                             (field(9, 2) << 8) | (field(6, 1) << 7) |
                             (field(7, 1) << 6) | (field(2, 1) << 5) |
                             (field(11, 1) << 4) | (field(3, 3) << 1),
                         12);
    } else if (bool(x[l1]) == (f == 7)) {
      nextPC = pc + sext((field(12, 1) << 8) | (field(5, 2) << 6) |
                             (field(2, 1) << 5) | (field(10, 2) << 3) |
                             (field(3, 2) << 1),
                         9);
    }
  } else if (q == 2) { // slli, stack-relative memory, jr/jalr, mv and add
    switch (f) {
    case 0:
      x[d] <<= imm & 63;
      break;
    case 2:
      require(d, "invalid c.lwsp");
      x[d] = sext(load(x[2] + ((field(2, 2) << 6) | (field(12, 1) << 5) |
                               (field(4, 3) << 2)),
                       4),
                  32);
      break;
    case 3:
      require(d, "invalid c.ldsp");
      x[d] = load(x[2] + ((field(2, 3) << 6) | (field(12, 1) << 5) |
                          (field(5, 2) << 3)),
                  8);
      break;
    case 4:
      if (!r) {
        require(d, "invalid compressed jump");
        nextPC = x[d] & ~Word{1};
        if (field(12, 1))
          x[1] = pc + 2;
      } else
        x[d] = (field(12, 1) ? x[d] : 0) + x[r];
      break;
    case 6:
      store(x[2] + ((field(7, 2) << 6) | (field(9, 4) << 2)), 4, x[r]);
      break;
    case 7:
      store(x[2] + ((field(7, 3) << 6) | (field(10, 3) << 3)), 8, x[r]);
      break;
    default:
      fail("unsupported compressed instruction");
    }
  } else
    fail("unsupported compressed instruction");
}

// Decode a single uncompressed instruction. The supported scalar subset
// follows the GCC build in device.py. Unknown forms stop the replay.
void execute() {
  unsigned op = insn & 127, rd = bits(insn, 7, 5), f = bits(insn, 12, 3);
  unsigned rs1 = bits(insn, 15, 5), rs2 = bits(insn, 20, 5), high = insn >> 25;
  Word a = x[rs1], b = x[rs2], imm = sext(insn >> 20, 12);
  switch (op) {
  case 0x17: // auipc
    x[rd] = pc + sext(insn & 0xfffff000, 32);
    break;
  case 0x37: // lui
    x[rd] = sext(insn & 0xfffff000, 32);
    break;
  case 0x67: // jalr
    require(!f, "bad jalr");
    nextPC = (a + imm) & ~Word{1};
    x[rd] = pc + 4;
    break;
  case 0x6f: // jal
    nextPC =
        pc + sext((bits(insn, 31, 1) << 20) | (bits(insn, 12, 8) << 12) |
                      (bits(insn, 20, 1) << 11) | (bits(insn, 21, 10) << 1),
                  21);
    x[rd] = pc + 4;
    break;
  case 0x63: { // branches
    require(f < 2 || f >= 4, "bad conditional branch");
    if (f == 4 || f == 5) {
      a ^= Word{1} << 63;
      b ^= Word{1} << 63;
    }
    bool condition = f <= 1 ? a == b : a < b;
    if (condition != bool(f & 1))
      nextPC = pc + sext((bits(insn, 31, 1) << 12) | (bits(insn, 7, 1) << 11) |
                             (bits(insn, 25, 6) << 5) | (bits(insn, 8, 4) << 1),
                         13);
    break;
  }
  case 3: {
    require(f != 7, "bad load width");
    unsigned n = 1 << (f & 3);
    Word value = load(a + imm, n);
    x[rd] = (f >= 4 || n == 8) ? value : sext(value, n * 8);
    break;
  }
  case 0x23:
    require(f <= 3, "bad store width");
    store(a + sext(high << 5 | rd, 12), 1 << f, b);
    break;
  case 0x13:   // op-imm
  case 0x33:   // op
  case 0x1b:   // op-imm-32
  case 0x3b: { // op-32
    bool narrow = op & 8, reg = op & 32;
    if (!reg)
      b = imm;
    if (narrow) {
      a &= 0xffffffff;
      b &= 0xffffffff;
    }
    unsigned shift = b & (narrow ? 31 : 63);
    Word value;
    if (reg && high == 1) {
      if (f == 0)
        value = a * b;
      else if (f == 5)
        value = b ? a / b : ~Word{0};
      else if (f == 7)
        value = b ? a % b : a;
      else
        fail("unsupported M instruction");
    } else {
      require(!reg || high == 0 || (high == 0x20 && (f == 0 || f == 5)),
              "unsupported integer operation");
      require(!narrow || f == 0 || f == 1 || f == 5, "bad word operation");
      if (!reg && (f == 1 || f == 5)) {
        unsigned mode = high & (narrow ? 127 : 126);
        require(!mode || (mode == 0x20 && f == 5), "invalid immediate shift");
      }
      switch (f) {
      case 0:
        value = reg && high == 0x20 ? a - b : a + b;
        break;
      case 1:
        value = a << shift;
        break;
      case 2:
        value = (a ^ (Word{1} << 63)) < (b ^ (Word{1} << 63));
        break;
      case 3:
        value = a < b;
        break;
      case 4:
        value = a ^ b;
        break;
      case 5:
        value =
            (high & 0x20) ? asr(narrow ? sext(a, 32) : a, shift) : a >> shift;
        break;
      case 6:
        value = a | b;
        break;
      default:
        value = a & b;
        break;
      }
    }
    x[rd] = narrow ? sext(value, 32) : value;
    break;
  }
  case 0x73: {
    if (insn == 0x12000073) // sfence.vma
      break;
    if (insn == 0x81102073) {
      require(clearing < NoEvent && !events[clearing].vectorConsumer,
              "Event acknowledgement without RVM clear");
      events[clearing].phase = Phase::Acknowledged;
      clearing = NoEvent;
      break;
    }
    unsigned id = insn >> 20;
    Word old = csr[id], src = f >= 4 ? rs1 : a;
    switch (f & 3) {
    case 1:
      csr[id] = src;
      break;
    case 2:
      csr[id] |= src;
      break;
    case 3:
      csr[id] &= ~src;
      break;
    default:
      fail("unsupported system instruction");
    }
    // CSRRS/CSRRC with a zero source field are reads. A reset value of
    // zero alone must never count as explicit early completion setup.
    if (id == 0x804 && ((f & 3) == 1 || rs1)) {
      require(csr[id] == expectedCompletionMode, "wrong RVV completion mode");
      completionModeWritten = true;
    }
    // The UART formatter reads mcycle. This is a synthetic counter only.
    x[rd] = id == 0xb00 ? steps : old;
    break;
  }
  case 0x0f:
    require(insn == 0x0ff0000f, "unsupported fence");
    if (expectedCompletionMode == 1)
      vectorStores = false;
    break;
  case 0x0b:
    custom(f, rd, rs1, insn >> 20);
    break;
  case 0x2b:
    require(!f, "bad Ztt instruction");
    ztt(high, rd, rs1, rs2);
    break;
  case 0x07:
  case 0x27:
  case 0x57:
    rvv(rd, rs1);
    break;
  default:
    fail("unsupported opcode");
  }
}

// Replay the Patch15 Host stub through its parking loop. Start with
// poisoned boot registers so an omitted write cannot release the device.
void bootHost(Word limit) {
  constexpr Word base = DDR + 0x20000;
  for (Word offset : {0, 12, 16, 20})
    port(APB + offset) = ~uint32_t{0};
  pc = base;
  for (;;) {
    require(pc >= base && pc < base + 4096 && !(pc & 3), "invalid Host PC");
    require(steps++ < limit && steps <= 1024, "Host boot timeout");
    insn = load(pc, 4);
    if (insn == 0x6f) // jal x0, 0 after release
      break;
    nextPC = pc + 4;
    execute();
    x[0] = 0;
    pc = nextPC;
  }
  require(!port(APB) && !port(APB + 12) && port(APB + 16) == DDR &&
              !port(APB + 20),
          "invalid Host device release");
  // The Device has its own register file and CSRs.
  std::memset(x, 0, sizeof(x));
  std::memset(csr, 0, sizeof(csr));
  completionModeWritten = false;
  pc = DDR;
}

// Validate the self-test UART protocol. Discard the value
// formatted from the synthetic cycle CSR, including when the result is empty.
Word checkUART() {
  constexpr std::string_view Boot = "BDL BOOT\r\n";
  constexpr std::string_view Prefix = "BDL PASS matched=";
  constexpr std::string_view Suffix = " guards=pass cycles=0x";
  std::string_view text(uart);
  require(text.substr(0, Boot.size()) == Boot, "missing UART PASS or BOOT");
  text.remove_prefix(Boot.size());
  if (text.substr(0, 6) == "guard ") {
    for (unsigned i = 0; i < 8; ++i) {
      auto prefix = "guard " + std::to_string(i) + " ";
      require(text.substr(0, prefix.size()) == prefix,
              "unexpected guard order");
      text.remove_prefix(prefix.size());
      for (auto delimiter : {std::string_view(" "), std::string_view("\r\n")}) {
        require(text.size() >= 16 &&
                    text.substr(0, 16).find_first_not_of("0123456789abcdef") ==
                        std::string_view::npos &&
                    text.substr(16, delimiter.size()) == delimiter,
                "invalid guard trace");
        text.remove_prefix(16 + delimiter.size());
      }
    }
    require(text.substr(0, 8) == "verify\r\n", "missing verify stage");
    text.remove_prefix(8);
  }
  require(text.substr(0, Prefix.size()) == Prefix, "missing UART PASS");
  text.remove_prefix(Prefix.size());
  uint32_t count;
  auto match = std::from_chars(text.data(), text.data() + text.size(), count);
  require(match.ec == std::errc{}, "invalid UART match count");
  text.remove_prefix(match.ptr - text.data());
  require(text.substr(0, Suffix.size()) == Suffix, "missing guard success");
  text.remove_prefix(Suffix.size());
  require(text.size() == 18 && text.substr(16) == "\r\n" &&
              text.find_first_not_of("0123456789abcdef") == 16,
          "bad UART result terminator");
  return count;
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 2 || argc > 4)
    fail("usage: replay kernel.bin [step-limit "
         "[expected-memory-completion-mode]]");
  Word limit = Word{1} << 32;
  if (argc >= 3) {
    auto end = argv[2] + std::strlen(argv[2]);
    auto result = std::from_chars(argv[2], end, limit);
    require(result.ec == std::errc{} && result.ptr == end && limit,
            "expected a positive step limit");
  }
  if (argc == 4) {
    std::string_view mode(argv[3]);
    require(mode == "0" || mode == "1", "expected RVV completion mode 0 or 1");
    expectedCompletionMode = mode == "1";
  }
  uint16_t endian = 1;
  require(*reinterpret_cast<unsigned char *>(&endian) == 1,
          "requires a little-endian host");
  std::ifstream image(argv[1], std::ios::binary | std::ios::ate);
  auto size = image.tellg();
  require(size == 0x22400 || size == 0x32400,
          "expected the reference 0x22400-byte or Patch15 0x32400-byte "
          "self-test BIN");
  require(image.seekg(0).read(reinterpret_cast<char *>(ddr), size).good(),
          "cannot read image");
  if (size == 0x32400) {
    pageTables = DDR + 0x30000;
    spmBase = 0xa00000;
    bootHost(limit);
  }

  // Poison prior view and bypass state to require explicit initialization.
  csr[0x802] = csr[0x803] = dmaReg[14] = 1;
  for (;;) {
    require(steps < limit, "step limit reached before WFI");
    ++steps;
    require(!(pc & 1) && pc >= DDR && pc < TextEnd, "invalid PC");
    std::memcpy(&insn, ddr + (pc - DDR), 4);
    bool shortForm = (insn & 3) != 3;
    nextPC = pc + (shortForm ? 2 : 4);
    require(nextPC <= TextEnd, "instruction crosses image text boundary");
    if (pendingDMA < NoEvent)
      require((insn & 0xfff07fff) == 0x0cb0000b, "missing DMA launch");
    if (vectorQuery < NoEvent)
      require(insn == (0x0400200b | (vectorQuery << 20)),
              "missing v.arrive after v.inquire");
    if (insn == 0x10500073)
      break; // WFI in park()
    if (shortForm)
      compressed();
    else
      execute();
    x[0] = 0;
    require(nextPC != pc, "stalled PC");
    pc = nextPC;
  }
  require(expectedCompletionMode == 1 || (rvvCount && !panelReady),
          "early completion requires panel add and DMA writeback");
  require(pendingDMA == NoEvent && clearing == NoEvent && !vectorStage &&
              !vectorStores && !addRows && vectorDone == NoEvent,
          "unfinished device operation");
  for (const auto &event : events)
    require(event.phase == Phase::Free, "Event still live");
  Word matched = checkUART();
  require((matched != 0) == (dmaCount != 0), "inconsistent UART match count");
  std::printf("{\"matched\":%" PRIu64 ",\"guards\":true,\"mma\":%" PRIu64
              ",\"dma\":%" PRIu64 ",\"rvv\":%" PRIu64 ",\"steps\":%" PRIu64
              ",\"uart_divisor\":%u}\n",
              matched, mmaCount, dmaCount, rvvCount, steps, uartDivisor);
}
