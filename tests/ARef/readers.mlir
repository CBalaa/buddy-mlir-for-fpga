// RUN: buddy-opt %s --aref-verify --aref-simulate="check-functional=true" -o %t
// RUN: FileCheck %s < %t
// RUN: buddy-opt %t --aref-verify -o %t.rt
// RUN: diff %t %t.rt
// RUN: buddy-opt %t --aref-assign-stage-phase --aref-verify --aref-simulate="check-functional=true" --aref-lower --aref-verify -o /dev/null

// Multi-consumer broadcast to `@storer[0]` and `@storer[1]` where
// `Empty` barrier arrivalCount = 2 is inferred automatically (matching Triton
// `NVWS` `@two_consumers`), plus two-lap slot reuse on a single-stage channel.
// CHECK-LABEL: func.func @broadcast
// CHECK: aref.program machine
// CHECK: aref.create %{{.*}} : <memref<1x8xi8>>
// CHECK: aref.with @loader {
// CHECK: aref.put.enter
// CHECK: aref.with @storer {
// CHECK: aref.get.enter
// CHECK: aref.get.exit {{.*}} [#aref.async_op<dma_store>]
// CHECK: }
// CHECK: aref.with @storer[1] {
// CHECK: aref.get.enter
// CHECK: aref.get.exit {{.*}} [#aref.async_op<dma_store>]
// CHECK: }
// CHECK: return
module attributes {contract.abi = {args_disjoint = true}} {
  func.func @broadcast(%src: memref<8xi8>, %out0: memref<8xi8>, %out1: memref<8xi8>) {
    aref.program machine({
      name = "in-order-issuers-offline-estimate",
      engines = {loader = "copy"},
      resources = {
        copy = {num_units = 1 : i64, num_issuers = 1 : i64, num_storers = 2 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}
      }
    }) {
      %buf = memref.alloc() : memref<1x8xi8>
      %ch = aref.create %buf : <memref<1x8xi8>>
      aref.with @loader[0] {
        %slot, %wtok = aref.put.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %src, %slot : memref<8xi8> to memref<8xi8>
        aref.put.exit %ch, %wtok [#aref.async_op<dma_load>] : <memref<1x8xi8>>
      }
      aref.with @storer[0] {
        %vx, %rtok0 = aref.get.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %vx, %out0 : memref<8xi8> to memref<8xi8>
        aref.get.exit %ch, %rtok0 [#aref.async_op<dma_store>] : <memref<1x8xi8>>
      }
      aref.with @storer[1] {
        %vy, %rtok1 = aref.get.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %vy, %out1 : memref<8xi8> to memref<8xi8>
        aref.get.exit %ch, %rtok1 [#aref.async_op<dma_store>] : <memref<1x8xi8>>
      }
    }
    return
  }

  // The second put.enter automatically waits on the release of lap 0 on slot 0.
  // CHECK-LABEL: func.func @reuse
  // CHECK-COUNT-2: aref.put.enter
  // CHECK: aref.with @storer {
  // CHECK-COUNT-2: aref.get.enter
  // CHECK-NOT: aref.wait
  func.func @reuse(%src: memref<8xi8>, %dst: memref<8xi8>) {
    aref.program machine({
      name = "in-order-issuers-offline-estimate",
      engines = {loader = "copy"},
      resources = {
        copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}
      }
    }) {
      %buf = memref.alloc() : memref<1x8xi8>
      %ch = aref.create %buf : <memref<1x8xi8>>
      aref.with @loader {
        %s0, %w0 = aref.put.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %src, %s0 : memref<8xi8> to memref<8xi8>
        aref.put.exit %ch, %w0 [#aref.async_op<dma_load>] : <memref<1x8xi8>>
        %s1, %w1 = aref.put.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %src, %s1 : memref<8xi8> to memref<8xi8>
        aref.put.exit %ch, %w1 [#aref.async_op<dma_load>] : <memref<1x8xi8>>
      }
      aref.with @storer {
        %v0, %r0 = aref.get.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %v0, %dst : memref<8xi8> to memref<8xi8>
        aref.get.exit %ch, %r0 [#aref.async_op<dma_store>] : <memref<1x8xi8>>
        %v1, %r1 = aref.get.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %v1, %dst : memref<8xi8> to memref<8xi8>
        aref.get.exit %ch, %r1 [#aref.async_op<dma_store>] : <memref<1x8xi8>>
      }
    }
    return
  }
}
