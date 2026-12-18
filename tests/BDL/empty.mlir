// RUN: sed 's/32x512/0x512/g;s/32x32/0x32/g' %S/../../examples/BDLv1Mini/gemm/gemm.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --lower-aref-to-sync --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify -o %t.empty
// RUN: buddy-opt %t.empty --bdl-verify --bdl-print-plan -o /dev/null 2> %t.json
// RUN: FileCheck %s --check-prefix=EMPTY < %t.json
// RUN: buddy-translate %t.empty --bdl-to-c | FileCheck %s --check-prefix=NOP
// RUN: sed 's/32x512/32x0/g;s/512x32/0x32/g' %S/../../examples/BDLv1Mini/gemm/gemm.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-emit --bdl-verify -o %t.k0
// RUN: FileCheck %s --check-prefix=K0 < %t.k0
// RUN: buddy-opt %t.k0 --bdl-verify --bdl-print-plan -o /dev/null 2> %t.k0.json
// RUN: FileCheck %s --check-prefix=STATS < %t.k0.json

// EMPTY: "phases":{"epilogue":[0,0],"prologue":[0,0],"repetitions":0,"steady":[0,0]}
// EMPTY-SAME: "program":[]
// EMPTY-SAME: "dma_bytes":0,"mma":0,"spm_bytes":0,"sync":0
// NOP: void bdl_program(void) {
// NOP-NEXT: }
// K0: k = 0 : i64
// K0: bdl.dma.load {{.*}} role = "C"
// K0: bdl.rvm.load {{.*}} role = "C"
// K0-NOT: bdl.rvm.mma
// K0: bdl.rvm.store {{.*}} role = "D"
// K0: bdl.dma.store {{.*}} role = "D"
// STATS: "dma_bytes":8192,"mma":0,"spm_bytes":8192,"sync":3
