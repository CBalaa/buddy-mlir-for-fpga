// RUN: buddy-opt %s --aref-verify --aref-simulate="check-functional=true" --aref-print-schedule -o %t 2> %t.json
// RUN: %PYTHON -c "import json; t=json.load(open('%t.json'))['tasks']; w=[n for n in t if n['kind']=='wait_store']; r=[n for n in t if n['kind']=='release']; assert [n['generation'] for n in w]==[0,3]; assert len(r)==4; assert r[2]['id'] in w[0]['deps']; assert r[3]['id'] in w[1]['deps']; assert w[0]['start']>=r[2]['end']; assert w[1]['start']>=r[3]['end']"
// RUN: buddy-opt %t --aref-verify -o %t.rt
// RUN: diff %t %t.rt
// RUN: buddy-opt %s --aref-assign-stage-phase --aref-verify --aref-lower --aref-verify | FileCheck %s --check-prefix=LOWER
// RUN: sed 's/1x4xi8/2x4xi8/g' %s | buddy-opt --aref-assign-stage-phase --aref-verify --aref-lower --aref-verify | FileCheck %s --check-prefix=DEPTH2

// Reuse one slot four times, then observe generation zero. The Empty parity
// has already wrapped, but monotonic store completion still satisfies the wait.
// A later wait for generation three must await the actual fourth DMA store.
// Neither observer acquires the tile or contributes another Empty arrival.

// LOWER-LABEL: func.func @delayed_store_observer
// LOWER: %[[EMPTY:.*]] = aref.init_barrier count(1) {aref.barrier_role = "empty", aref.role = "D"} : <1>
// LOWER: %[[FULL:.*]] = aref.init_barrier count(1) {aref.barrier_role = "full", aref.role = "D"} : <1>
// LOWER: %[[STORE:.*]] = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
// LOWER: aref.with @loader {
// LOWER: aref.arrive_barrier %[[FULL]][%{{.*}}] [#aref.async_op<dma_load>] : <1>
// LOWER: %[[S0:.*]] = arith.remui
// LOWER: %[[G0:.*]] = arith.divui
// LOWER: aref.wait_store_barrier %[[STORE]][%[[S0]]], %[[G0]] : <1>
// LOWER: %[[S3:.*]] = arith.remui
// LOWER: %[[G3:.*]] = arith.divui
// LOWER: aref.wait_store_barrier %[[STORE]][%[[S3]]], %[[G3]] : <1>
// LOWER: aref.with @storer {
// LOWER: aref.wait_barrier %[[FULL]][%{{.*}}], %{{.*}} : <1>
// LOWER: memref.copy
// LOWER: aref.arrive_barrier %[[EMPTY]][%{{.*}}] [#aref.async_op<dma_store>] : <1>
// LOWER: aref.arrive_store_barrier %[[STORE]][%{{.*}}] [#aref.async_op<dma_store>] : <1>
// LOWER-NOT: aref.create
// LOWER-NOT: aref.wait_store
// LOWER-NOT: !aref.token

// A two-slot ring selects generation modulo depth and compares generation
// divided by depth against the monotonic completion sequence for that slot.
// DEPTH2: %[[STORE:.*]] = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <2>
// DEPTH2: aref.with @loader {
// DEPTH2: aref.arrive_barrier %{{.*}}[%{{.*}}] [#aref.async_op<dma_load>] : <2>
// DEPTH2: %[[TWO:.*]] = arith.constant 2 : index
// DEPTH2: %[[STAGE:.*]] = arith.remui %{{.*}}, %[[TWO]] : index
// DEPTH2: %[[SEQUENCE:.*]] = arith.divui %{{.*}}, %[[TWO]] : index
// DEPTH2: aref.wait_store_barrier %[[STORE]][%[[STAGE]]], %[[SEQUENCE]] : <2>

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @delayed_store_observer(%src: memref<4xi8>, %dst: memref<4x4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      %buf = memref.alloc() : memref<1x4xi8>
      %out = aref.create %buf {aref.role = "D"} : <memref<1x4xi8>>
      aref.with @loader {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        scf.for %i = %c0 to %c4 step %c1 {
          %slot, %token = aref.put.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
          memref.copy %src, %slot : memref<4xi8> to memref<4xi8>
          aref.put.exit %out, %token [#aref.async_op<dma_load>] : <memref<1x4xi8>>
        }
        aref.wait_store %out, %c0 : <memref<1x4xi8>>
        aref.wait_store %out, %c3 window(2) : <memref<1x4xi8>>
      }
      aref.with @storer {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        scf.for %i = %c0 to %c4 step %c1 {
          %slot, %token = aref.get.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
          %tile = memref.subview %dst[%i, 0] [1, 4] [1, 1] : memref<4x4xi8> to memref<4xi8, strided<[1], offset: ?>>
          memref.copy %slot, %tile : memref<4xi8> to memref<4xi8, strided<[1], offset: ?>>
          aref.get.exit %out, %token [#aref.async_op<dma_store>] : <memref<1x4xi8>>
        }
      }
    }
    return
  }
}
