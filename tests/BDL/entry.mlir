// RUN: split-file %s %t
// RUN: buddy-opt %t/direct.mlir --kernel-contract-annotate --kernel-contract-verify | sed 's/buddy-neutral/test-frontend/g' > %t.direct
// RUN: buddy-opt %t.direct --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" | FileCheck %s --check-prefix=DIRECT
// RUN: buddy-opt %t.direct --aref-tile-gemm='panel-k=3' --kernel-contract-verify -o %t.tile
// RUN: buddy-opt %t.tile --aref-tile-gemm --kernel-contract-verify -o %t.tile2
// RUN: diff %t.tile %t.tile2
// RUN: FileCheck %s --check-prefix=TAIL < %t.tile
// RUN: sed 's/contract.version = 1/contract.version = 2/' %t.direct | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=VERSION
// RUN: buddy-opt %t/ordered.mlir --kernel-contract-annotate --kernel-contract-verify -o %t.ordered
// RUN: not buddy-opt %t.ordered --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=ORDER
// RUN: not buddy-opt %t.ordered --convert-contract-to-aref 2>&1 | FileCheck %s --check-prefix=ORDER
// RUN: sed 's/cast_signed>/cast_signed>, contract.compute = {kind = "matmul", order = "mnk"}/' %S/readers.mlir | not buddy-opt --bdl-plan 2>&1 | FileCheck %s --check-prefix=ORDER
// RUN: sed 's/cast_signed/cast_unsigned/' %t/direct.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=UNSIGNED
// RUN: sed 's/signed = true/signed = false/' %t/direct.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=COMPUTE
// RUN: sed 's/4x8/?x8/g;s/4x3/?x3/g' %t/direct.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=DYNAMIC
// RUN: sed 's/constant 768/constant 512/' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=COVER
// RUN: sed 's/constant 256/constant 128/' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=STEP
// RUN: sed 's/%A\[0, %k\]/%A[0, %lb]/' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=SLICE
// RUN: sed 's/arith.maxsi/arith.maxui/' %S/../../examples/BDLv1Mini/gemm/relu.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=RELU
// RUN: sed 's/constant 0/constant 1/' %S/../../examples/BDLv1Mini/gemm/zero.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=FILL
// RUN: sed 's/memref.copy %C, %acc/memref.copy %C, %acc {contract.access = {kind = "load", boundary = "external_ddr", mask = {kind = "opaque"}}}/' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=MASK
// RUN: sed '/memref.dealloc %acc/a\    memref.copy %C, %C : memref<32x32xi32> to memref<32x32xi32>' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=WRITE

// RUN: sed '/%%step = arith.constant/a\    %%dummy = arith.divui %%step, %%lb : index' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=DIV
// RUN: sed '/%%acc = memref.alloc/a\    %%dead = memref.alloca() : memref<48000000xi8>' %S/../../examples/BDLv1Mini/gemm/panels.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=UNUSED
// RUN: sed 's/%%ub = arith.constant 16 : index/%%ub = arith.constant 18446744073709551616 : i128/;s/%%step = arith.constant 8 : index/%%step = arith.constant 8 : i128/;s/scf.for %%k = %%lb to %%ub step %%step {/%%z = arith.constant 0 : i128\n  scf.for %%k2 = %%z to %%ub step %%step : i128 {/;s/%%k\]/%%lb]/;s/\[%%k,/[%%lb,/' %S/../ARef/shared.mlir | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=WIDE
// DIV: expected index division by a positive constant
// UNUSED: unexpected allocation outside the GEMM buffers
// WIDE: K loop requires an index induction variable
// DIRECT: contract.producer = "test-frontend"
// DIRECT: aref.program machine
// DIRECT: aref.create
// DIRECT: aref.with @loader
// DIRECT: memref.copy
// DIRECT: aref.with @rvm
// DIRECT: linalg.matmul
// TAIL: contract.producer = "test-frontend"
// TAIL: scf.for
// TAIL: linalg.matmul
// TAIL-SAME: contract.compute = {kind = "dot", signed = true}
// TAIL-SAME: contract.provenance = {{[^}]*}}origin_id = 8 : i64
// TAIL-SAME: contract.task = {{.*}}origin_id = 8 : i64
// TAIL-SAME: memref<4x3xi8>
// TAIL: linalg.matmul
// TAIL-SAME: contract.compute = {kind = "dot", signed = true}
// TAIL-SAME: contract.task = {{.*}}origin_id = 8 : i64
// TAIL-SAME: memref<4x2xi8>
// VERSION: unsupported existing contract.version
// ORDER: reference-ordered matmul requires synchronous scalar execution
// UNSIGNED: expected signed i8 x i8 -> i32 linalg.matmul
// COMPUTE: contract.compute disagrees with signed INT8 GEMM
// DYNAMIC: GEMM requires static rank-two memref arguments
// COVER: GEMM panels do not cover all of K
// STEP: K loop needs contiguous static coverage
// SLICE: matching contiguous A and B K slices
// RELU: unsupported GEMM epilogue
// FILL: initialize with i32 zero
// MASK: GEMM requires unmasked accesses
// WRITE: GEMM requires a private i32 accumulator

//--- direct.mlir
module attributes {contract.abi = {args_disjoint = true}} {
  func.func @gemm(%a: memref<4x8xi8>, %b: memref<8x3xi8>, %d: memref<4x3xi32>) {
    linalg.matmul {cast = #linalg.type_fn<cast_signed>, contract.compute = {kind = "dot", signed = true},
                   contract.provenance = {origin_id = 8 : i64}, contract.task = {origin_id = 8 : i64}}
      ins(%a, %b : memref<4x8xi8>, memref<8x3xi8>) outs(%d : memref<4x3xi32>)
    return
  }
}

//--- ordered.mlir
module {
  func.func @ordered(%a: memref<4x8xi8>, %b: memref<8x3xi8>, %d: memref<4x3xi32>) {
    linalg.matmul {contract.compute = {kind = "matmul", order = "mnk"}}
      ins(%a, %b : memref<4x8xi8>, memref<8x3xi8>) outs(%d : memref<4x3xi32>)
    return
  }
}
