// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize -o %t.aref
// RUN: buddy-opt %t.aref --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify --bdl-print-plan -o %t.bdl 2> %t.json
// RUN: FileCheck %s --check-prefix=REUSE < %t.bdl
// RUN: FileCheck %s --check-prefix=STATS < %t.json
// RUN: buddy-translate %t.bdl --bdl-to-c | FileCheck %s --check-prefix=HAL
// RUN: buddy-opt %t.aref --bdl-plan='resident=false' --bdl-emit --bdl-verify --bdl-print-plan -o /dev/null 2> %t.off
// RUN: FileCheck %s --check-prefix=OFF < %t.off
// RUN: buddy-opt %t.aref --bdl-plan='mode=merge-ab-drain resident=true' --bdl-emit --bdl-verify --bdl-print-plan -o /dev/null 2> %t.merged
// RUN: FileCheck %s --check-prefix=MERGED < %t.merged
// RUN: buddy-opt %t.aref --bdl-plan='mode=serial resident=true' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: sed '/bdl.rvv.fence/d' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=FENCE
// RUN: sed '/bdl.rvm.store/,/bdl.rvv.relu/{ /bdl.event.bind <id = 2>/,/bdl.event.unbind <id = 2>/d; }' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=DRAIN
// RUN: sed '/role = "B"/s/first = true/first = false/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=GUARD
// RUN: sed '/bdl.event.wait/s/first = true/first = false/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=COUNT

// At N=19 and M=65 there are three output tiles. Both B panels are
// transferred once each, with two A-only ready events on subsequent tiles.
// REUSE: bdl.program
// REUSE-SAME: init = true, inplace = false
// REUSE-SAME: nk = true, relu = true, resident = true
// REUSE: bdl.dma.load {{.*}}panel = 0, role = "A", first = false
// REUSE-NEXT: bdl.dma.load {{.*}}panel = 0, role = "B", first = true
// REUSE-NEXT: bdl.event.wait <id = 0, count = 2, first = true>
// REUSE: bdl.dma.load {{.*}}panel = 1, role = "B", first = true
// REUSE: bdl.rvm.store
// REUSE: bdl.rvm.arrive <id = 2>
// REUSE: bdl.event.ack <id = 2>
// REUSE-NEXT: bdl.event.unbind <id = 2>
// REUSE-NEXT: bdl.rvv.relu <addr = 268632064, count = 1024>
// REUSE-NEXT: bdl.rvv.fence
// REUSE-NEXT: bdl.event.bind <id = 3>
// REUSE-NEXT: bdl.dma.store
// STATS: "dma_bytes":90112,"mma":192,"spm_bytes":40960,"sync":21
// OFF: "resident":false
// OFF-SAME: "dma_bytes":122880,"mma":192,"spm_bytes":40960,"sync":21
// MERGED: "resident":true
// MERGED-SAME: "dma_bytes":90112,"mma":192,"spm_bytes":40960,"sync":18
// SERIAL: mode = "serial"
// SERIAL-SAME: resident = false
// HAL: if (m == 0) bdl_dma_b(1, 0, 268509184, n, 0)
// HAL-NEXT: bdl_wait(0, 2 - (m != 0))
// HAL: bdl_relu(268632064, 1024)
// HAL-NEXT: bdl_fence()
// FENCE: D DMA before RVM/RVV completion
// DRAIN: RVV ReLU needs the complete drained RVM result
// GUARD: conditional DMA requires resident B
// COUNT: incorrect event arrival count
