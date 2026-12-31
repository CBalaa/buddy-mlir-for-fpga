// RUN: buddy-opt %s --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o %t.opt
// RUN: FileCheck %s < %t.opt

// Both staging allocations live across the backedge in the source Contract,
// forcing single-slot (depth = 1) channels so panel 1 cannot overwrite panel 0
// before its matmul read completes.
// CHECK-LABEL: func.func @shared
// CHECK: aref.program machine
// CHECK: aref.create %{{.*}} {aref.role = "C"} : <memref<1x4x4xi32>>
// CHECK: aref.create %{{.*}} {aref.role = "A"} : <memref<1x4x8xi8>>
// CHECK: aref.create %{{.*}} {aref.role = "B"} : <memref<1x8x4xi8>>
// CHECK: aref.create %{{.*}} {aref.role = "ACC"} : <memref<1x4x4xi32>>
// CHECK: aref.with @loader
// CHECK: aref.with @rvm
// CHECK-COUNT-2: linalg.matmul
// CHECK: return
func.func @shared(%a: memref<4x16xi8>, %b: memref<16x4xi8>, %c: memref<4x4xi32>) {
  %lb = arith.constant 0 : index
  %ub = arith.constant 16 : index
  %step = arith.constant 8 : index
  %acc = memref.alloc() : memref<4x4xi32>
  %lhs = memref.alloc() : memref<4x8xi8>
  %rhs = memref.alloc() : memref<8x4xi8>
  memref.copy %c, %acc : memref<4x4xi32> to memref<4x4xi32>
  scf.for %k = %lb to %ub step %step {
    %av = memref.subview %a[0, %k] [4, 8] [1, 1]
      : memref<4x16xi8> to memref<4x8xi8, strided<[16, 1], offset: ?>>
    %bv = memref.subview %b[%k, 0] [8, 4] [1, 1]
      : memref<16x4xi8> to memref<8x4xi8, strided<[4, 1], offset: ?>>
    memref.copy %av, %lhs : memref<4x8xi8, strided<[16, 1], offset: ?>> to memref<4x8xi8>
    memref.copy %bv, %rhs : memref<8x4xi8, strided<[4, 1], offset: ?>> to memref<8x4xi8>
    linalg.matmul ins(%lhs, %rhs : memref<4x8xi8>, memref<8x4xi8>) outs(%acc : memref<4x4xi32>)
  }
  memref.dealloc %lhs : memref<4x8xi8>
  memref.dealloc %rhs : memref<8x4xi8>
  memref.copy %acc, %c : memref<4x4xi32> to memref<4x4xi32>
  memref.dealloc %acc : memref<4x4xi32>
  return
}
