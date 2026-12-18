// RUN: buddy-opt %s --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-optimize --aref-verify -o %t.opt
// RUN: FileCheck %s < %t.opt
// RUN: buddy-opt %t.opt --lower-aref-to-sync --kernel-contract-verify -o %t.sync
// RUN: diff %t.contract %t.sync

// Both staging allocations live across the backedge. A new logical
// generation does not permit overwriting the same physical tile early.
// CHECK-LABEL: func.func @shared
// CHECK-NOT: aref.prefetch
// CHECK: scf.for {{.*}} iter_args(%[[PREV:[[:alnum:]_]+]] = %{{.*}}) -> (!aref.token)
// CHECK: %[[WR:.*]] = aref.put.enter
// CHECK-COUNT-2: aref.copy {{.*}} after(%[[WR]], %[[PREV]] : !aref.lease, !aref.token)
// CHECK: %[[SUM:.*]] = aref.execute after(%[[PREV]],
// CHECK: scf.yield %[[SUM]] : !aref.token
// CHECK-NOT: aref.stages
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
