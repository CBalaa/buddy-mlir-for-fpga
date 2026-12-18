// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-optimize --aref-verify -o %t.opt
// RUN: FileCheck %s --check-prefix=RELU < %t.opt
// RUN: buddy-opt %t.opt --lower-aref-to-sync --kernel-contract-verify -o %t.sync
// RUN: diff %t.contract %t.sync
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/zero.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify -o %t.zero
// RUN: FileCheck %s --check-prefix=ZERO < %t.zero
// RUN: buddy-opt %t.zero --aref-optimize --lower-aref-to-sync --kernel-contract-verify | FileCheck %s --check-prefix=SYNC
// RUN: not buddy-opt %S/../../examples/BDLv1Mini/gemm/gemm.mlir --convert-contract-to-aref 2>&1 | FileCheck %s --check-prefix=NO-CONTRACT

// The C input is copied once. Each of the loop and tail owns its own panel.
// RELU-DAG: %[[C:.*]] = aref.copy %arg2 to %[[ACC:[a-zA-Z_0-9]+]] {
// RELU-DAG: memref.transpose %arg1
// RELU: %[[LOOP:.*]] = scf.for
// RELU: linalg.matmul
// RELU-SAME: memref<65x256xi8>
// RELU: scf.yield
// RELU: %[[TAIL:.*]] = aref.execute after(%[[LOOP]],
// RELU: linalg.matmul
// RELU-SAME: memref<65x1xi8>
// RELU: %[[RELU:.*]] = aref.execute after(%[[TAIL]] : !aref.token)
// RELU: linalg.generic
// RELU: arith.maxsi
// RELU: aref.copy %[[ACC]] to %arg3 after(%[[RELU]] : !aref.token)

// ZERO: %[[INIT:.*]] = aref.execute {
// ZERO: linalg.fill
// ZERO: aref.execute after(%[[INIT]],
// ZERO: linalg.matmul
// SYNC-NOT: aref.
// SYNC: linalg.fill
// SYNC: linalg.matmul
// SYNC-NOT: aref.
// NO-CONTRACT: supported contract.version = 1 is required
