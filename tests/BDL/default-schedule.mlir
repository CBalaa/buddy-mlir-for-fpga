// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=serial' --aref-verify -o %t.serial
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify -o %t.aref
// RUN: buddy-opt %t.serial --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.serial --bdl-plan='groups=1' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --bdl-plan --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %t.serial --bdl-plan='depth=2' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %t.serial --bdl-plan='mode=double-buffer' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DOUBLE
// RUN: buddy-opt %t.aref --bdl-plan='depth=1' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.aref --bdl-plan='mode=serial' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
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
// FLAT: bdl.program {{.*}}depth = 2
// FLAT-SAME: mode = "double-buffer"
