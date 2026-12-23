// Exercise the original frontend programs in the Kernel Contract suite.
// RUN: cp %S/../KernelContract/Inputs/matmul128.contract.mlir %t.full
// RUN: cp %S/../KernelContract/Inputs/kernel.contract.mlir %t.tail
// RUN: buddy-opt %t.full --kernel-contract-verify --aref-tile-gemm --kernel-contract-verify | FileCheck %s --check-prefix=FULL
// RUN: buddy-opt %t.full --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o /dev/null
// RUN: buddy-opt %t.tail --aref-wrap-grid-host | FileCheck %s --check-prefix=HOST
// RUN: buddy-opt %t.tail --aref-tile-gemm --kernel-contract-verify | FileCheck %s --check-prefix=TAIL
// RUN: buddy-opt %t.tail --convert-contract-to-aref --aref-verify --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=DEVICE
// RUN: buddy-opt %t.full --convert-contract-to-aref --aref-verify --bdl-plan --bdl-emit --bdl-verify | FileCheck %s --check-prefix=RESIDENT

// FULL: contract.producer = "neutral-design-reference"
// FULL: func.func @matmul128
// FULL-SAME: memref<128x128xi8>
// FULL-SAME: memref<128x1024xi8, strided<[1, 128]>>
// FULL-SAME: memref<128x1024xi32>
// FULL-SAME: source_lineage_complete = true
// FULL: linalg.matmul
// FULL-SAME: a_origin_id = 0 : i64
// FULL-SAME: b_origin_id = 1 : i64
// FULL-SAME: origin_id = 3 : i64
// FULL: memref.copy {{.*}}kind = "store"{{.*}}origin_id = 4 : i64
// HOST: func.func @triton_matmul_i8_196x768x768
// HOST: memref.cast
// HOST: scf.for
// HOST: scf.for
// HOST: scf.if
// HOST: scf.for
// HOST: linalg.matmul
// HOST: } else {
// HOST: memref.subview
// HOST: scf.for
// HOST: linalg.matmul
// HOST: memref.dealloc
// TAIL: contract.producer = "triton-riscv"
// TAIL: func.func @triton_matmul_i8_196x768x768
// TAIL-SAME: memref<196x768xi8>
// TAIL-SAME: memref<768x768xi8, strided<[1, 768]>>
// TAIL-SAME: memref<196x768xi32>
// TAIL-SAME: aref.source_grid = array<i32: 7, 6, 1>
// TAIL-SAME: source_lineage_complete = true
// TAIL: scf.for
// TAIL: linalg.matmul
// TAIL-SAME: a_origin_id = 1 : i64
// TAIL-SAME: b_origin_id = 2 : i64
// TAIL-SAME: origin_id = 3 : i64
// TAIL-SAME: memref<196x256xi8>
// TAIL: memref.copy {{.*}}kind = "store"{{.*}}origin_id = 4 : i64
// DEVICE: bdl.program
// DEVICE-SAME: init = true, inplace = true, k = 768 : i64, m = 196 : i64, mode = "double-buffer", n = 768 : i64, nk = true, relu = false, resident = false
// DEVICE: bdl.repeat.begin
// DEVICE: bdl.rvm.mma
// DEVICE: bdl.dma.store
// RESIDENT: bdl.program
// RESIDENT-SAME: k = 128 : i64, m = 128 : i64, mode = "double-buffer", n = 1024 : i64, nk = true, relu = false, resident = true

// Grid geometry and origins alone cannot justify replacing the program.
// RUN: sed 's/args_disjoint = true/args_disjoint = false/' %t.full | not buddy-opt --convert-contract-to-aref 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's/%row = arith.muli %%pid_m/%row = arith.muli %%pid_n/' %t.full | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=OFFSET
// RUN: sed 's/128, 1/129, 1/g' %t.full | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=STRIDE
// RUN: sed 's/%arg6, %c6_i32/%arg6, %c1_i32/' %t.tail | not buddy-opt --aref-wrap-grid-host 2>&1 | FileCheck %s --check-prefix=BRANCH
// RUN: sed 's/muli %k, %c128_i32/muli %k, %c32_i32/' %t.tail | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=OFFSET
// RUN: sed 's/valid_shape = array<i64: 4, 128>/valid_shape = array<i64: 5, 128>/g' %t.tail | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=MASK
// RUN: sed 's/arith.constant 0 : i8/arith.constant 1 : i8/' %t.tail | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=PADDING
// RUN: sed 's/arith.constant 32 : i32/arith.constant 2147483647 : i32/' %t.tail | not buddy-opt --aref-tile-gemm 2>&1 | FileCheck %s --check-prefix=OVERFLOW
// ALIAS: grid retile requires disjoint entry arguments
// OFFSET: grid offset does not cover the expected GEMM tile
// STRIDE: grid view has an inconsistent physical stride
// BRANCH: grid branch must select exactly the final M tile
// MASK: grid mask, padding or private slice disagrees with its boundary
// PADDING: invalid grid tail zero padding
// OVERFLOW: unsupported grid operation or unproved address arithmetic
