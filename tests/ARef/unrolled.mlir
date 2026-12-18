// RUN: buddy-opt %s --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-reuse --aref-verify -o %t.reuse
// RUN: FileCheck %s < %t.reuse
// RUN: buddy-opt %t.reuse --aref-optimize --aref-verify --lower-aref-to-sync --kernel-contract-verify -o %t.sync
// RUN: diff %t.contract %t.sync
// RUN: sed 's/aref.invariant_axis = "m"/aref.invariant_axis = "n"/' %t.reuse | not buddy-opt --aref-verify 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: sed 's/aref.reuse_b,/aref.reuse_b = false,/' %t.reuse | not buddy-opt --bdl-plan 2>&1 | FileCheck %s --check-prefix=FLAG

// The two unrolled panels deliberately exchange the scratch allocations.
// Only B is invariant in M, independent of the backing allocation.
// CHECK: aref.create readers 1 {aref.role = "A"}
// CHECK-NOT: aref.invariant_axis
// CHECK: aref.create readers 1 {aref.role = "B"}
// CHECK: aref.copy {{.*}}aref.invariant_axis = "m"
// CHECK: %[[DOT:[0-9]+]] = aref.execute
// CHECK: aref.create readers 1 {aref.role = "A"}
// CHECK: aref.copy {{.*}}after(%{{[0-9]+}}, %[[DOT]] : !aref.lease, !aref.token)
// CHECK-NOT: aref.invariant_axis
// CHECK: aref.create readers 1 {aref.role = "B"}
// CHECK: aref.copy {{.*}}after(%{{[0-9]+}}, %[[DOT]] : !aref.lease, !aref.token) {aref.invariant_axis = "m"
// BAD: ARef invariant axis must mark B transfers along M
// FLAG: expected a unit attribute for ARef B reuse
func.func @unrolled(%a: memref<4x8xi8>, %b: memref<8x4xi8>, %c: memref<4x4xi32>) {
  %acc = memref.alloc() : memref<4x4xi32>
  %x = memref.alloc() : memref<4x4xi8>
  %y = memref.alloc() : memref<4x4xi8>
  memref.copy %c, %acc : memref<4x4xi32> to memref<4x4xi32>
  %a0 = memref.subview %a[0, 0] [4, 4] [1, 1] : memref<4x8xi8> to memref<4x4xi8, strided<[8, 1]>>
  %b0 = memref.subview %b[0, 0] [4, 4] [1, 1] : memref<8x4xi8> to memref<4x4xi8, strided<[4, 1]>>
  memref.copy %a0, %x : memref<4x4xi8, strided<[8, 1]>> to memref<4x4xi8>
  memref.copy %b0, %y : memref<4x4xi8, strided<[4, 1]>> to memref<4x4xi8>
  linalg.matmul ins(%x, %y : memref<4x4xi8>, memref<4x4xi8>) outs(%acc : memref<4x4xi32>)
  %a1 = memref.subview %a[0, 4] [4, 4] [1, 1] : memref<4x8xi8> to memref<4x4xi8, strided<[8, 1], offset: 4>>
  %b1 = memref.subview %b[4, 0] [4, 4] [1, 1] : memref<8x4xi8> to memref<4x4xi8, strided<[4, 1], offset: 16>>
  memref.copy %a1, %y : memref<4x4xi8, strided<[8, 1], offset: 4>> to memref<4x4xi8>
  memref.copy %b1, %x : memref<4x4xi8, strided<[4, 1], offset: 16>> to memref<4x4xi8>
  linalg.matmul ins(%y, %x : memref<4x4xi8>, memref<4x4xi8>) outs(%acc : memref<4x4xi32>)
  memref.dealloc %x : memref<4x4xi8>
  memref.dealloc %y : memref<4x4xi8>
  memref.copy %acc, %c : memref<4x4xi32> to memref<4x4xi32>
  memref.dealloc %acc : memref<4x4xi32>
  return
}
