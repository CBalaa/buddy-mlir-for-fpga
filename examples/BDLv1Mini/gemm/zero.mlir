// RUN: buddy-opt %s --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | buddy-translate --bdl-to-c -o /dev/null
module {
  func.func @gemm(%a: memref<17x33xi8>, %b: memref<33x19xi8>, %d: memref<17x19xi32>) {
    %zero = arith.constant 0 : i32
    linalg.fill ins(%zero : i32) outs(%d : memref<17x19xi32>)
    linalg.matmul
      ins(%a, %b : memref<17x33xi8>, memref<33x19xi8>) outs(%d : memref<17x19xi32>)
    return
  }
}
