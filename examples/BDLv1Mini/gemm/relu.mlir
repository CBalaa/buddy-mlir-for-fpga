// RUN: buddy-opt %s --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | buddy-translate --bdl-to-c -o /dev/null
module {
  func.func @gemm(%a: memref<65x257xi8>, %b: memref<19x257xi8>, %c: memref<65x19xi32>, %d: memref<65x19xi32>) {
    %zero = arith.constant 0 : i32
    memref.copy %c, %d : memref<65x19xi32> to memref<65x19xi32>
    linalg.matmul indexing_maps = [
      affine_map<(m, n, k) -> (m, k)>,
      affine_map<(m, n, k) -> (n, k)>,
      affine_map<(m, n, k) -> (m, n)>]
      ins(%a, %b : memref<65x257xi8>, memref<19x257xi8>) outs(%d : memref<65x19xi32>)
    linalg.generic {
      indexing_maps = [affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]
    } outs(%d : memref<65x19xi32>) {
    ^bb0(%x: i32):
      %y = arith.maxsi %x, %zero : i32
      linalg.yield %y : i32
    }
    return
  }
}
