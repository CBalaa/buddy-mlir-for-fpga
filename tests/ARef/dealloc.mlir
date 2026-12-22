// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify -o %t.ir
// RUN: FileCheck %s < %t.ir
// RUN: buddy-opt %t.ir --lower-aref-to-sync --kernel-contract-verify -o %t.sync
// RUN: diff %t.contract %t.sync
// RUN: buddy-opt %s --split-input-file --aref-verify --verify-diagnostics -o /dev/null

// CHECK: scf.for
// CHECK: %[[DOT:.*]] = aref.execute
// CHECK-NOT: aref.await
// CHECK: aref.dealloc %{{.*}} after[%[[DOT]]]
// CHECK-NEXT: aref.dealloc %{{.*}} after[%[[DOT]]]
// CHECK-NEXT: scf.yield %[[DOT]]
// CHECK: %[[OUT:.*]] = aref.copy
// CHECK: aref.await[%[[OUT]]]
// CHECK: memref.dealloc

func.func @two_readers() {
  %buf = memref.alloc() : memref<4xi8>
  %dst0 = memref.alloca() : memref<4xi8>
  %dst1 = memref.alloca() : memref<4xi8>
  %x = aref.copy %buf to %dst0 : memref<4xi8> to memref<4xi8>
  %y = aref.copy %buf to %dst1 : memref<4xi8> to memref<4xi8>
  aref.dealloc %buf after[%x, %y] : memref<4xi8>
  aref.await[%x, %y]
  return
}

// -----

func.func @incomplete() {
  %buf = memref.alloc() : memref<4xi8>
  %view = memref.subview %buf[0][4][1] : memref<4xi8> to memref<4xi8, strided<[1]>>
  %dst0 = memref.alloca() : memref<4xi8>
  %dst1 = memref.alloca() : memref<4xi8>
  %x = aref.copy %buf to %dst0 : memref<4xi8> to memref<4xi8>
  %y = aref.copy %view to %dst1 : memref<4xi8, strided<[1]>> to memref<4xi8>
  // expected-error @+1 {{deallocation before completion}}
  aref.dealloc %buf after[%x] : memref<4xi8>
  aref.await[%x, %y]
  return
}

// -----

func.func @use_after_free(%src: memref<4xi8>) {
  %buf = memref.alloc() : memref<4xi8>
  %x = aref.copy %src to %buf : memref<4xi8> to memref<4xi8>
  aref.dealloc %buf after[%x] : memref<4xi8>
  // expected-error @+1 {{access after deallocation}}
  %y = aref.copy %buf to %src after(%x : !aref.token) : memref<4xi8> to memref<4xi8>
  return
}

// -----

// expected-error @+1 {{asynchronous effect not awaited at scope exit}}
func.func @not_a_wait(%src: memref<4xi8>) {
  %buf = memref.alloc() : memref<4xi8>
  %x = aref.copy %src to %buf : memref<4xi8> to memref<4xi8>
  aref.dealloc %buf after[%x] : memref<4xi8>
  return
}

// -----

func.func @not_a_heap_buffer(%src: memref<4xi8>) {
  %buf = memref.alloca() : memref<4xi8>
  %x = aref.copy %src to %buf : memref<4xi8> to memref<4xi8>
  // expected-error @+1 {{expected deallocation of a local heap tile}}
  aref.dealloc %buf after[%x] : memref<4xi8>
  return
}
