// RUN: buddy-opt %s --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" -o %t.reuse
// RUN: FileCheck %s < %t.reuse

// The two unrolled panels deliberately exchange the scratch allocations %x and %y.
// Shared scratch detection preserves depth = 1 channels while lowering cleanly.
// CHECK-LABEL: func.func @unrolled
// CHECK: aref.program machine
// CHECK: aref.create %{{.*}} {aref.role = "C"} : <memref<1x4x4xi32>>
// CHECK: aref.create %{{.*}} {aref.role = "A"} : <memref<1x4x4xi8>>
// CHECK: aref.create %{{.*}} {aref.role = "B"} : <memref<1x4x4xi8>>
// CHECK: aref.create %{{.*}} {aref.role = "ACC"} : <memref<1x4x4xi32>>
// CHECK: aref.with @loader
// CHECK: aref.with @rvm
// CHECK-COUNT-2: linalg.matmul
// CHECK: return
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
