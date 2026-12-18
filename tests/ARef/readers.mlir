// RUN: buddy-opt %s --aref-verify --aref-lifetime --aref-canonicalize -o %t
// RUN: FileCheck %s < %t
// RUN: buddy-opt %t --aref-verify --lower-aref-to-sync | FileCheck %s --check-prefix=SYNC

// CHECK-LABEL: func.func @broadcast
// CHECK: aref.create readers 2 {aref.first_use = 1 : i64, aref.last_read = 2 : i64}
// CHECK-COUNT-2: aref.get.enter
// CHECK-COUNT-2: aref.get.exit
// CHECK: aref.await[%{{[^,]+}}, %{{[^,]+}}]
// CHECK-NOT: aref.await
// CHECK: return
// SYNC-LABEL: func.func @broadcast
// SYNC-COUNT-3: memref.copy
// SYNC: return
func.func @broadcast(%src: memref<8xi8>) {
  %g = arith.constant 0 : index
  %slot = memref.alloca() : memref<8xi8>
  %out0 = memref.alloca() : memref<8xi8>
  %out1 = memref.alloca() : memref<8xi8>
  %ch = aref.create readers 2
  %w = aref.put.enter %ch[%g]
  %t = aref.copy %src to %slot after(%w : !aref.lease) : memref<8xi8> to memref<8xi8>
  %p = aref.put.exit %w after[%t]
  %x = aref.get.enter %ch[%g] after %p
  %y = aref.get.enter %ch[%g] after %p
  %a = aref.copy %slot to %out0 after(%x : !aref.lease) : memref<8xi8> to memref<8xi8>
  %b = aref.copy %slot to %out1 after(%y : !aref.lease) : memref<8xi8> to memref<8xi8>
  aref.get.exit %y after[%b]
  aref.get.exit %x after[%a]
  aref.destroy %ch
  aref.await[%b, %a, %a]
  aref.await[%a]
  return
}

// The second put inherits both memory effects of the first get.exit.
// CHECK-LABEL: func.func @reuse
// CHECK-COUNT-2: aref.put.enter
// CHECK: aref.await
// SYNC-LABEL: func.func @reuse
// SYNC-COUNT-4: memref.copy
func.func @reuse(%src: memref<8xi8>, %dst: memref<8xi8>) {
  %g0 = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %slot = memref.alloca() : memref<8xi8>
  %ch = aref.create readers 1
  %w0 = aref.put.enter %ch[%g0]
  %t0 = aref.copy %src to %slot after(%w0 : !aref.lease) : memref<8xi8> to memref<8xi8>
  %p0 = aref.put.exit %w0 after[%t0]
  %r0 = aref.get.enter %ch[%g0] after %p0
  %d0 = aref.copy %slot to %dst after(%r0 : !aref.lease) : memref<8xi8> to memref<8xi8>
  aref.get.exit %r0 after[%d0]
  %w1 = aref.put.enter %ch[%g1]
  %t1 = aref.copy %src to %slot after(%w1 : !aref.lease) : memref<8xi8> to memref<8xi8>
  %p1 = aref.put.exit %w1 after[%t1]
  %r1 = aref.get.enter %ch[%g1] after %p1
  %d1 = aref.copy %slot to %dst after(%r1 : !aref.lease) : memref<8xi8> to memref<8xi8>
  aref.get.exit %r1 after[%d1]
  aref.destroy %ch
  aref.await[%d1]
  return
}
