// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize -o %t.aref
// RUN: buddy-opt %t.aref --bdl-plan='tile-m=16 tile-n=16 tile-k=32' --bdl-emit --bdl-verify -o %t.bdl
// RUN: FileCheck %s --check-prefix=ABI < %t.bdl
// RUN: sed 's/k = 768 : i64/k = 3932160 : i64/;s/repeat.begin <count = 11>/repeat.begin <count = 61439>/;s/panel = 23/panel = 122879/g' %t.bdl | buddy-opt --bdl-verify --bdl-print-plan -o /dev/null 2> %t.json
// RUN: FileCheck %s --check-prefix=INDUCTION < %t.json
// RUN: sed 's/k = 768 : i64/k = 3932160 : i64/;s/repeat.begin <count = 11>/repeat.begin <count = 61439>/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=TAIL
// RUN: sed '/bdl.repeat.begin/s/$/ bdl.event.bind <id = 3>/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=LIVE
// RUN: sed 's/m = 32 : i64/m = 4096 : i64/;s/n = 32 : i64/n = 8192 : i64/' %t.bdl | not buddy-translate --bdl-to-c 2>&1 | FileCheck %s --check-prefix=DDR
// RUN: sed 's/k = 768 : i64/k = 9223372036854775807 : i64/' %t.bdl | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=OVERFLOW
// RUN: sed '/bdl.program/s/} {/} attributes {unknown_field} {/' %t.bdl | not buddy-translate --bdl-to-c 2>&1 | FileCheck %s --check-prefix=SCHEMA
// RUN: sed 's/32x512/49x512/g;s/32x32/49x32/g' %S/../../examples/BDLv1Mini/gemm/gemm.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize -o %t.reuse
// RUN: buddy-opt %t.reuse --bdl-plan='tile-m=64 tile-n=64' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=AUTO
// RUN: buddy-opt %t.reuse --bdl-plan='tile-m=64 tile-n=64 resident=false' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=OFF

// The v1 entry ABI is no longer meaningful after the function is erased.
// ABI-NOT: contract.
// ABI: bdl.program
// ABI-NOT: contract.
// INDUCTION: "repetitions":61439
// INDUCTION-SAME: "k_panels":122880
// INDUCTION-SAME: "packed_bytes":251666432
// INDUCTION-SAME: "dma_bytes":503324672,"mma":491520,"spm_bytes":4096,"sync":983048
// INDUCTION-SAME: "workspace_bytes":266338304
// TAIL: DMA skips or repeats a logical panel
// LIVE: steady-state backedge has outstanding work
// DDR: packed DMA buffers together exceed DDR workspace
// OVERFLOW: packed DMA tensor exceeds DDR addressing window
// SCHEMA: malformed BDL program

// The requested M tile accommodates all 49 rows, but only a 32x64 tile
// fits the Acc file. The physical schedule can now reuse B between M tiles.
// AUTO: bdl.program {{.*}}resident = true{{.*}}tm = 32{{.*}}tn = 64
// OFF: bdl.program {{.*}}resident = false{{.*}}tm = 32{{.*}}tn = 64
