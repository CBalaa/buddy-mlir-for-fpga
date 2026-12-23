// RUN: buddy-opt %s --aref-verify --aref-simulate -o %t
// RUN: FileCheck %s < %t
// RUN: buddy-opt %t --aref-verify -o %t.rt
// RUN: diff %t %t.rt

// CHECK-LABEL: func.func @broadcast
// CHECK: aref.program machine
// CHECK: aref.create : <1 x memref<8xi8>>
// CHECK: aref.with @dma
// CHECK: aref.put.enter {{.*}} readers %
// CHECK-COUNT-2: aref.get.enter
// CHECK-COUNT-2: aref.get.exit
// CHECK: aref.wait
// CHECK: aref.destroy
// CHECK: return
module attributes {contract.abi = {args_disjoint = true}} {
  func.func @broadcast(%src: memref<8xi8>, %out0: memref<8xi8>, %out1: memref<8xi8>) {
    aref.program machine({
      name = "in-order-issuers-offline-estimate",
      engines = {dma = "copy"},
      resources = {
        copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}
      }
    }) {
      %ch = aref.create : <1 x memref<8xi8>>
      aref.with @dma {
        %c0 = arith.constant 0 : index
        %c2 = arith.constant 2 : index
        %w, %slot = aref.put.enter %ch[%c0] gen %c0 readers %c2 : <1 x memref<8xi8>>
        %t = aref.copy %src to %slot after(%w : !aref.lease<write>) : memref<8xi8> to memref<8xi8>
        aref.put.exit %w after[%t]

        %x, %vx = aref.get.enter %ch[%c0] gen %c0 : <1 x memref<8xi8>>
        %y, %vy = aref.get.enter %ch[%c0] gen %c0 : <1 x memref<8xi8>>
        %a = aref.copy %vx to %out0 after(%x : !aref.lease<read>) : memref<8xi8> to memref<8xi8>
        %b = aref.copy %vy to %out1 after(%y : !aref.lease<read>) : memref<8xi8> to memref<8xi8>
        aref.get.exit %y after[%b]
        aref.get.exit %x after[%a]
        aref.wait[%a, %b]
      }
      aref.destroy %ch : <1 x memref<8xi8>>
    }
    return
  }

  // The second put.enter waits on the release of gen 0 on the same slot.
  // CHECK-LABEL: func.func @reuse
  // CHECK-COUNT-2: aref.put.enter
  // CHECK: aref.wait
  func.func @reuse(%src: memref<8xi8>, %dst: memref<8xi8>) {
    aref.program machine({
      name = "in-order-issuers-offline-estimate",
      engines = {dma = "copy"},
      resources = {
        copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}
      }
    }) {
      %ch = aref.create : <1 x memref<8xi8>>
      aref.with @dma {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %w0, %s0 = aref.put.enter %ch[%c0] gen %c0 : <1 x memref<8xi8>>
        %t0 = aref.copy %src to %s0 after(%w0 : !aref.lease<write>) : memref<8xi8> to memref<8xi8>
        aref.put.exit %w0 after[%t0]
        %r0, %v0 = aref.get.enter %ch[%c0] gen %c0 : <1 x memref<8xi8>>
        %d0 = aref.copy %v0 to %dst after(%r0 : !aref.lease<read>) : memref<8xi8> to memref<8xi8>
        aref.get.exit %r0 after[%d0]

        %w1, %s1 = aref.put.enter %ch[%c0] gen %c1 : <1 x memref<8xi8>>
        %t1 = aref.copy %src to %s1 after(%w1 : !aref.lease<write>) : memref<8xi8> to memref<8xi8>
        aref.put.exit %w1 after[%t1]
        %r1, %v1 = aref.get.enter %ch[%c0] gen %c1 : <1 x memref<8xi8>>
        %d1 = aref.copy %v1 to %dst after(%r1 : !aref.lease<read>) : memref<8xi8> to memref<8xi8>
        aref.get.exit %r1 after[%d1]
        aref.wait[%d0, %d1]
      }
      aref.destroy %ch : <1 x memref<8xi8>>
    }
    return
  }
}
