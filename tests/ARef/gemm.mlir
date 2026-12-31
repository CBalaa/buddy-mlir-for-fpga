// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o %t.opt
// RUN: FileCheck %s --check-prefix=RELU < %t.opt
// RUN: buddy-opt %t.opt --aref-assign-stage-phase --aref-verify --aref-simulate="check-functional=true" -o %t.staged
// RUN: buddy-opt %t.staged --aref-lower --aref-verify -o /dev/null
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/zero.mlir --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o %t.zero
// RUN: FileCheck %s --check-prefix=ZERO < %t.zero
// RUN: sed 's/768/1048576/g' %S/../../examples/BDLv1Mini/gemm/panels.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify -o %t.longk
// RUN: FileCheck %s --check-prefix=LONGK < %t.longk
// RUN: buddy-opt %t.longk --aref-assign-stage-phase --aref-lower --aref-verify -o /dev/null
// RUN: not buddy-opt %S/../../examples/BDLv1Mini/gemm/gemm.mlir --convert-contract-to-aref 2>&1 | FileCheck %s --check-prefix=NO-CONTRACT

// Four streams keep input and output copies on independent issuer FIFOs.
// RELU: memref.transpose %arg1
// RELU: aref.program machine
// RELU: aref.create {{.*}} : <memref<
// RELU: aref.with @loader {
// RELU: aref.put.enter
// RELU: memref.copy
// RELU: aref.put.exit {{.*}} [#aref.async_op<dma_load>]
// RELU-NOT: #aref.async_op<dma_store>
// RELU: aref.with @storer {
// RELU: aref.get.enter
// RELU: memref.copy
// RELU: aref.get.exit {{.*}} [#aref.async_op<dma_store>]
// RELU: }
// RELU: aref.with @rvm {
// RELU: aref.put.enter
// RELU: aref.buffer
// RELU: linalg.matmul
// RELU: aref.put.exit {{.*}} [#aref.async_op<rvm_mma>]
// RELU: }
// RELU: aref.with @rvv {
// RELU: aref.get.enter
// RELU: aref.put.enter
// RELU: linalg.generic
// RELU: arith.maxsi
// RELU: aref.get.exit {{.*}} [#aref.async_op<rvv>]
// RELU: aref.put.exit {{.*}} [#aref.async_op<rvv>]
// RELU: }

// Zero-initialized GEMM seeds ACC directly on @rvm under a put region.
// ZERO: aref.with @rvm {
// ZERO: %{{.*}}, %[[TOK:.*]] = aref.put.enter %[[ACC:[^ ]+]]
// ZERO: linalg.fill
// ZERO: aref.buffer %[[ACC]], %[[TOK]]
// ZERO: linalg.matmul
// ZERO: aref.put.exit %[[ACC]], %[[TOK]] [#aref.async_op<rvm_mma>]

// Ultra-long K reduction keeps structured scf.for loops in @loader and @rvm.
// LONGK: aref.with @loader {
// LONGK: scf.for
// LONGK: aref.with @storer {
// LONGK: aref.get.exit {{.*}} [#aref.async_op<dma_store>]
// LONGK: aref.with @rvm {
// LONGK: scf.for

// NO-CONTRACT: supported contract.version = 1 is required
