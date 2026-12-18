// RUN: buddy-opt %s --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | buddy-translate --bdl-to-c -o /dev/null
module {
  func.func @gemm(%a: memref<32x512xi8>, %b: memref<512x32xi8>, %d: memref<32x32xi32>) {
    linalg.matmul
      ins(%a, %b : memref<32x512xi8>, memref<512x32xi8>) outs(%d : memref<32x32xi32>)
    return
  }
}
