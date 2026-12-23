// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o %t.opt
// RUN: FileCheck %s --check-prefix=RELU < %t.opt
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/zero.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o %t.zero
// RUN: FileCheck %s --check-prefix=ZERO < %t.zero
// RUN: sed 's/768/1048576/g' %S/../../examples/BDLv1Mini/gemm/panels.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify -o %t.longk
// RUN: FileCheck %s --check-prefix=LONGK < %t.longk
// RUN: not buddy-opt %S/../../examples/BDLv1Mini/gemm/gemm.mlir --convert-contract-to-aref 2>&1 | FileCheck %s --check-prefix=NO-CONTRACT

// Three-engine (@dma, @rvm, @rvv) pipelined GEMM+ReLU with modify.enter handoff.
// RELU: memref.transpose %arg1
// RELU: aref.program machine
// RELU: aref.with @dma {
// RELU: aref.copy
// RELU: }
// RELU: aref.with @rvm {
// RELU: aref.modify.enter
// RELU: linalg.matmul
// RELU: aref.modify.exit
// RELU: }
// RELU: aref.with @rvv {
// RELU: aref.modify.enter
// RELU: linalg.generic
// RELU: arith.maxsi
// RELU: aref.modify.exit
// RELU: }

// Zero-initialized GEMM seeds ACC directly on @rvm under a write lease.
// ZERO: aref.with @rvm {
// ZERO: %[[W:.*]], %{{.*}} = aref.put.enter
// ZERO: %[[INIT:.*]] = aref.execute after(%[[W]] : !aref.lease<write>)
// ZERO: linalg.fill
// ZERO: aref.execute after({{.*}}%[[W]], %[[INIT]]
// ZERO: linalg.matmul
// ZERO: aref.put.exit %[[W]]

// Ultra-long K reduction keeps structured scf.for loops in @dma and @rvm.
// LONGK: aref.with @dma {
// LONGK: scf.for
// LONGK: aref.with @rvm {
// LONGK: scf.for

// NO-CONTRACT: supported contract.version = 1 is required
