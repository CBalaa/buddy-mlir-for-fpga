// RUN: buddy-opt %s --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | buddy-translate --bdl-to-c | FileCheck %s
// CHECK: #define BDL_M 17
// CHECK: #define BDL_N 19
// CHECK: #define BDL_K 33
// CHECK: #define BDL_NK 1
// CHECK: #define BDL_INIT 0

// The caller provides a row-major B[N,K]. The transpose is a view.
module {
  func.func @transpose_b(%a: memref<17x33xi8>, %b: memref<19x33xi8>,
                         %d: memref<17x19xi32>) {
    %bt = memref.transpose %b (d0, d1) -> (d1, d0)
        : memref<19x33xi8> to memref<33x19xi8, strided<[1, 33]>>
    %zero = arith.constant 0 : i32
    linalg.fill ins(%zero : i32) outs(%d : memref<17x19xi32>)
    linalg.matmul ins(%a, %bt : memref<17x33xi8>, memref<33x19xi8, strided<[1, 33]>>)
                  outs(%d : memref<17x19xi32>)
    return
  }
}
