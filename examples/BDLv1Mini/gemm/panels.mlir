// RUN: buddy-opt %s --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-optimize --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify | buddy-translate --bdl-to-c -o /dev/null
// Synchronous input to buddy-opt --kernel-contract-annotate --kernel-contract-verify.
// One 32x32 output tile, K = 3 x 256. A and B are physically [32, 768].
// C is read once and updated in place. No particular alignment or noalias
// promise for external arguments is inferred from this test.
module {
  func.func @panel_gemm(%A: memref<32x768xi8>,
                        %B: memref<768x32xi8, strided<[1, 768]>>,
                        %C: memref<32x32xi32>) {
    %lb = arith.constant 0 : index
    %ub = arith.constant 768 : index
    %step = arith.constant 256 : index
    %acc = memref.alloc() alignment = 64 : memref<32x32xi32>
    memref.copy %C, %acc : memref<32x32xi32> to memref<32x32xi32>
    scf.for %k = %lb to %ub step %step {
      %av = memref.subview %A[0, %k] [32, 256] [1, 1]
        : memref<32x768xi8> to memref<32x256xi8, strided<[768, 1], offset: ?>>
      %bv = memref.subview %B[%k, 0] [256, 32] [1, 1]
        : memref<768x32xi8, strided<[1, 768]>> to memref<256x32xi8, strided<[1, 768], offset: ?>>
      %a = memref.alloc() alignment = 64 : memref<32x256xi8>
      %flat = memref.alloc() alignment = 64 : memref<8192xi8>
      %b = memref.reinterpret_cast %flat to offset: [0], sizes: [256, 32], strides: [1, 256]
        : memref<8192xi8> to memref<256x32xi8, strided<[1, 256]>>
      memref.copy %av, %a
        : memref<32x256xi8, strided<[768, 1], offset: ?>> to memref<32x256xi8>
      memref.copy %bv, %b
        : memref<256x32xi8, strided<[1, 768], offset: ?>> to memref<256x32xi8, strided<[1, 256]>>
      linalg.matmul {cast = #linalg.type_fn<cast_signed>}
        ins(%a, %b : memref<32x256xi8>, memref<256x32xi8, strided<[1, 256]>>)
        outs(%acc : memref<32x32xi32>)
      memref.dealloc %a : memref<32x256xi8>
      memref.dealloc %flat : memref<8192xi8>
    }
    memref.copy %acc, %C : memref<32x32xi32> to memref<32x32xi32>
    memref.dealloc %acc : memref<32x32xi32>
    return
  }
}
