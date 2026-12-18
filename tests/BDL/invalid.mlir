// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan -o %t.plan
// RUN: buddy-opt %t.plan --bdl-emit -o %t.bdl
// RUN: sed 's/nk = true/nk = false/' %t.plan | not buddy-opt --bdl-plan-verify 2>&1 | FileCheck %s --check-prefix=STALE
// RUN: sed 's/count = 2, first/count = 3, first/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: sed '/bdl.event.bind <id = 1>/p' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=BIND
// RUN: sed '/bdl.dma.load <id = 1/d' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=DEADLOCK
// RUN: sed '/bdl.dma.load <id = 1/p' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=BUSY
// RUN: sed '/bdl.event.bind <id = 2>/,/bdl.event.unbind <id = 2>/d' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=OVERWRITE
// RUN: sed '/bdl.event.ack <id = 0>/d' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=ACK
// RUN: sed '/bdl.event.wait <id = 3/,/bdl.event.unbind <id = 3>/d' %t.bdl | not buddy-translate --bdl-to-c 2>&1 | FileCheck %s --check-prefix=RETURN
// RUN: sed 's/addr = 268500992/addr = 268500993/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=SLOT
// RUN: sed '/bdl.rvm.load <reg = 0/p' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=LIVE
// RUN: sed '/bdl.rvm.mma <reg = 8/p' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=ORDER
// RUN: sed 's/lhs = 0/lhs = 8/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=REG
// RUN: sed 's/addr = 268500992, stride/addr = 268501248, stride/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=PAGE
// RUN: sed 's/bdl.repeat.begin <count = 1>/bdl.repeat.begin <count = 2>/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=REPEAT
// RUN: sed 's/bdl.dma.load \(.*\)/bdl.dma.load \1 {consumer}/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=ROLE
// RUN: sed 's/desc = 0/desc = 3/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=DIR
// RUN: sed 's/groups = 2 : i64/groups = 3 : i64/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=GROUPS
// RUN: sed 's/id = 0/id = -1/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=ID

// STALE: BDL plan disagrees with ARef GEMM semantics
// COUNT: incorrect event arrival count
// BIND: event rebound before clear
// DEADLOCK: queue deadlock
// BUSY: DMA descriptor reused while in flight
// OVERWRITE: SPM overwrite before all readers completed
// ACK: incomplete event handshake, expected event.ack
// RETURN: return before final DMA completion
// SLOT: DMA address outside assigned SPM slot
// LIVE: M register overwritten with live MMA readers
// ORDER: MMA violates Acc K order or operand lifetime
// REG: MMA operand outside M register file
// PAGE: RVM access crosses a page
// REPEAT: invalid steady-state loop extent
// ROLE: malformed BDL issue fields
// DIR: DMA descriptor role or direction mismatch
// GROUPS: expected one or two M register groups
// ID: event outside allocated event set
