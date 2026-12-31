// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify -o %t.aref
// RUN: buddy-opt %t.aref --bdl-plan --bdl-plan-verify -o %t.planned
// RUN: buddy-opt %t.planned --bdl-print-plan --bdl-emit --bdl-verify -o %t.bdl 2> %t.json
// RUN: buddy-opt %t.bdl --bdl-verify --bdl-print-plan -o %t.roundtrip 2> %t.lowered.json
// RUN: diff %t.bdl %t.roundtrip
// RUN: diff %t.json %t.lowered.json
// RUN: FileCheck %s --check-prefix=ISSUE < %t.bdl
// RUN: FileCheck %s --check-prefix=STATS < %t.json
// RUN: buddy-translate %t.bdl --bdl-to-c | FileCheck %s --check-prefix=HAL
// RUN: buddy-opt %t.aref --bdl-plan='mode=serial' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --bdl-plan='mode=merge-ab-drain banks=compact' --bdl-plan-verify --bdl-emit --bdl-verify --bdl-print-plan -o %t.merge 2> %t.merged.json
// RUN: FileCheck %s --check-prefix=MERGED < %t.merge
// RUN: FileCheck %s --check-prefix=COMPACT < %t.merged.json
// RUN: buddy-opt %t.aref --bdl-plan='tile-m=64 tile-n=64 tile-k=1024' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=RETILE
// RUN: buddy-opt %t.aref --bdl-plan='depth=1 groups=1 tile-k=64' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=LONG

// ISSUE: bdl.program {banks = "split", depth = 2 : i64, gemm_schedule = "auto", groups = 2 : i64
// ISSUE-SAME: mode = "double-buffer"
// ISSUE-SAME: nk = true
// ISSUE-SAME: resident = false
// ISSUE-NEXT: bdl.rvm.config
// ISSUE: bdl.dma.load <id = 1, desc = 2, addr = 268435456
// ISSUE: bdl.rvm.load <reg = 8, addr = 268435456, stride = 128, role = "C">
// ISSUE: bdl.dma.load <id = 0, desc = 0, addr = 268500992, panel = 0
// ISSUE-NEXT: bdl.dma.load <id = 0, desc = 1, addr = 268509184, panel = 0
// ISSUE-NEXT: bdl.repeat.begin <count = 1>
// ISSUE-NEXT: bdl.event.wait <id = 0, count = 2
// ISSUE-NEXT: bdl.event.clear <id = 0>
// ISSUE-NEXT: bdl.event.ack <id = 0>
// ISSUE-NEXT: bdl.event.unbind <id = 0>
// ISSUE-NEXT: bdl.event.bind <id = 0>
// ISSUE-NEXT: bdl.dma.load <id = 0, desc = 0, addr = 268566528, panel = 1
// ISSUE-NEXT: bdl.dma.load <id = 0, desc = 1, addr = 268574720, panel = 1
// ISSUE-NEXT: bdl.rvm.load <reg = 0, addr = 268500992
// ISSUE: bdl.rvm.load <reg = 7
// ISSUE-NEXT: bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
// ISSUE: bdl.rvm.arrive <id = 2>
// ISSUE: bdl.dma.load <id = 0, desc = 0, addr = 268500992, panel = 2
// ISSUE: bdl.repeat.end
// ISSUE: bdl.rvm.store <reg = 8, addr = 268632064
// ISSUE: bdl.rvm.arrive <id = 2>
// ISSUE: bdl.dma.store <id = 3, desc = 3, addr = 268632064
// ISSUE-NEXT: bdl.event.wait <id = 3, count = 1
// ISSUE-NEXT: bdl.event.clear <id = 3>
// ISSUE-NEXT: bdl.event.ack <id = 3>
// ISSUE-NEXT: bdl.event.unbind <id = 3>
// STATS: "phases":{"epilogue":[170,254],"prologue":[0,14],"repetitions":1,"steady":[14,170]}
// STATS-SAME: "resources":{"acc_registers":4,"k_panels":3,"m_registers":8,"m_tiles":1,"n_tiles":1
// STATS-SAME: {"addr":268500992,"bank":1,"bytes":8192,"role":"A","slot":0}
// STATS-SAME: {"addr":268574720,"bank":2,"bytes":8192,"role":"B","slot":1}
// STATS-SAME: "stats":{"bank_conflict_pairs":0,"dma_bytes":57344,"mma":96,"spm_bytes":40960,"sync":8}
// HAL: #define BDL_NK 1
// HAL: bdl_config()
// HAL: for (uintptr_t pair = 0; pair < 1; ++pair)
// HAL: bdl_dma_a(0, 0, 268566528, m, 2 * pair + 1)
// HAL: bdl_mma(8, 0, 2)
// HAL: bdl_dma_d(3, 3, 268632064, m, n)
// HAL: bdl_ack(3)
// SERIAL: depth = 1 : i64
// SERIAL-SAME: mode = "serial"
// SERIAL: bdl.rvm.mma
// SERIAL: bdl.rvm.arrive <id = 2>
// SERIAL: bdl.dma.load <id = 0, desc = 0, addr = 268500992, panel = 1
// MERGED: mode = "merge-ab-drain"
// MERGED: bdl.repeat.begin
// MERGED-NOT: bdl.rvm.arrive
// MERGED: bdl.rvm.store
// MERGED: bdl.rvm.arrive
// COMPACT: "stats":{"bank_conflict_pairs":2,"dma_bytes":57344,"mma":96,"spm_bytes":40960,"sync":6}
// RETILE: groups = 1 : i64
// RETILE-SAME: tk = 256 : i64, tm = 32 : i64, tn = 64 : i64
// LONG: mode = "serial"
// LONG: bdl.repeat.begin <count = 5>
// LONG: bdl.repeat.end
// LONG: bdl.dma.load {{.*}}panel = 11
