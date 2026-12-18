// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref -o %t.aref
// RUN: buddy-opt %t.aref --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --aref-lifetime --bdl-plan='groups=1' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --aref-schedule --bdl-plan --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %t.aref --bdl-plan='depth=2' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %t.aref --bdl-plan='mode=double-buffer' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %t.aref --aref-schedule --bdl-plan='depth=1' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --aref-schedule --bdl-plan='mode=serial' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --aref-schedule -o %t.staged
// RUN: sed 's/aref.prefetch = 1/aref.prefetch = 2/' %t.staged | not buddy-opt --bdl-plan 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/zero.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --bdl-plan --bdl-emit --bdl-verify | FileCheck %s --check-prefix=FLAT

// SERIAL: bdl.program {{.*}}depth = 1
// SERIAL-SAME: mode = "serial"
// SERIAL: bdl.repeat.begin
// SERIAL: bdl.rvm.mma
// SERIAL: bdl.rvm.arrive
// SERIAL: bdl.dma.load {{.*}}panel = 1
// DOUBLE: bdl.program {{.*}}depth = 2
// DOUBLE-SAME: mode = "double-buffer"
// DOUBLE: bdl.repeat.begin
// DOUBLE: bdl.dma.load {{.*}}panel = 1
// DOUBLE: bdl.rvm.mma
// DOUBLE: bdl.rvm.arrive
// BAD: ARef prefetch must be one for a scheduled loop
// FLAT: bdl.program {{.*}}depth = 2
// FLAT-SAME: mode = "double-buffer"
