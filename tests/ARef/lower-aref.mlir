// RUN: buddy-opt %s --aref-verify --aref-simulate="check-functional=true" --aref-assign-stage-phase --aref-verify -o %t.staged
// RUN: FileCheck %s --check-prefix=STAGE < %t.staged
// RUN: buddy-opt %t.staged --aref-lower --aref-verify -o %t.lowered
// RUN: FileCheck %s --check-prefix=LOWER < %t.lowered

// Test Triton NVWS-style multi-buffer `aref.create %buf_a, %buf_b` + Blackwell
// TMEM-style accumulator `put.enter -> scf.for (aref.buffer) -> put.exit` +
// two-consumer Empty barrier count inference!

// STAGE-LABEL: func.func @bundled_ab_and_tmem_acc
// STAGE: aref.with @loader {
// STAGE: scf.for {{.*}} iter_args(%[[STG:.*]] = %{{.*}}, %[[PHS:.*]] = %{{.*}}) -> (index, index)
// STAGE: aref.put.enter %{{.*}}[%{{.*}}, %{{.*}}]
// STAGE: aref.put.exit %{{.*}}[%{{.*}}], %{{.*}} [#aref.async_op<dma_load>, #aref.async_op<dma_load>]
// STAGE: aref.with @storer {
// STAGE: aref.get.exit %{{.*}}[%{{.*}}], %{{.*}} [#aref.async_op<dma_store>]
// STAGE: aref.with @rvm {
// STAGE: %{{.*}}, %[[ATOK:.*]] = aref.put.enter %{{.*}}[%[[ASTG:.*]], %{{.*}}]
// STAGE: scf.for
// STAGE: aref.get.enter %{{.*}}[%{{.*}}, %{{.*}}]
// STAGE: aref.buffer %{{.*}}[%[[ASTG]]], %{{.*}}
// STAGE: aref.get.exit %{{.*}}[%{{.*}}], %{{.*}} [#aref.async_op<rvm_mma>]
// STAGE: aref.put.exit %{{.*}}[%[[ASTG]]], %{{.*}} [#aref.async_op<rvm_mma>]

// LOWER-LABEL: func.func @bundled_ab_and_tmem_acc
// LOWER-NOT: aref.create
// LOWER-NOT: !aref.token
// LOWER: %[[AB_EMPTY:.*]] = aref.init_barrier count(1) {aref.barrier_role = "empty", aref.role = "AB"} : <2>
// LOWER: %[[AB_FULL:.*]] = aref.init_barrier count(2) {aref.barrier_role = "full", aref.role = "AB"} : <2>
// LOWER: %[[ACC_EMPTY:.*]] = aref.init_barrier count(1) {aref.barrier_role = "empty", aref.role = "ACC"} : <1>
// LOWER: %[[ACC_FULL:.*]] = aref.init_barrier count(1) {aref.barrier_role = "full", aref.role = "ACC"} : <1>
// LOWER: aref.with @loader {
// LOWER: aref.wait_barrier %[[AB_EMPTY]][%{{.*}}], %{{.*}} : <2>
// LOWER: memref.subview
// LOWER: memref.copy
// LOWER: memref.copy
// LOWER: aref.arrive_barrier %[[AB_FULL]][%{{.*}}] [#aref.async_op<dma_load>, #aref.async_op<dma_load>] : <2>
// LOWER: aref.with @storer {
// LOWER: aref.wait_barrier %[[ACC_FULL]][%{{.*}}], %{{.*}} : <1>
// LOWER: aref.arrive_barrier %[[ACC_EMPTY]][%{{.*}}] [#aref.async_op<dma_store>] : <1>
// LOWER: aref.with @rvm {
// LOWER: aref.wait_barrier %[[ACC_EMPTY]][%{{.*}}], %{{.*}} : <1>
// LOWER: aref.wait_barrier %[[AB_FULL]][%{{.*}}], %{{.*}} : <2>
// LOWER: linalg.matmul
// LOWER: aref.arrive_barrier %[[AB_EMPTY]][%{{.*}}] [#aref.async_op<rvm_mma>] : <2>
// LOWER: aref.arrive_barrier %[[ACC_FULL]][%{{.*}}] [#aref.async_op<rvm_mma>] : <1>

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @bundled_ab_and_tmem_acc(%a: memref<16x64xi8>, %b: memref<64x16xi8>, %out: memref<16x16xi32>) {
    aref.program {
      %buf_a = memref.alloc() : memref<2x16x32xi8>
      %buf_b = memref.alloc() : memref<2x32x16xi8>
      %buf_acc = memref.alloc() : memref<1x16x16xi32>
      %ab = aref.create %buf_a, %buf_b {aref.role = "AB"} : <memref<2x16x32xi8>, memref<2x32x16xi8>>
      %acc = aref.create %buf_acc {aref.role = "ACC"} : <memref<1x16x16xi32>>

      aref.with @loader {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c32 = arith.constant 32 : index
        scf.for %p = %c0 to %c2 step %c1 {
          %k = arith.muli %p, %c32 : index
          %sa, %sb, %wtok = aref.put.enter %ab : <memref<2x16x32xi8>, memref<2x32x16xi8>> -> memref<16x32xi8>, memref<32x16xi8>, !aref.token
          %src_a = memref.subview %a[0, %k] [16, 32] [1, 1] : memref<16x64xi8> to memref<16x32xi8, strided<[64, 1], offset: ?>>
          %src_b = memref.subview %b[%k, 0] [32, 16] [1, 1] : memref<64x16xi8> to memref<32x16xi8, strided<[16, 1], offset: ?>>
          memref.copy %src_a, %sa : memref<16x32xi8, strided<[64, 1], offset: ?>> to memref<16x32xi8>
          memref.copy %src_b, %sb : memref<32x16xi8, strided<[16, 1], offset: ?>> to memref<32x16xi8>
          aref.put.exit %ab, %wtok [#aref.async_op<dma_load>, #aref.async_op<dma_load>] : <memref<2x16x32xi8>, memref<2x32x16xi8>>
        }
      }

      aref.with @storer {
        %res, %dtok = aref.get.enter %acc : <memref<1x16x16xi32>> -> memref<16x16xi32>, !aref.token
        memref.copy %res, %out : memref<16x16xi32> to memref<16x16xi32>
        aref.get.exit %acc, %dtok [#aref.async_op<dma_store>] : <memref<1x16x16xi32>>
      }

      aref.with @rvm {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %z = arith.constant 0 : i32
        %acc_init, %atok = aref.put.enter %acc : <memref<1x16x16xi32>> -> memref<16x16xi32>, !aref.token
        linalg.fill ins(%z : i32) outs(%acc_init : memref<16x16xi32>)
        %atok_done = scf.for %p = %c0 to %c2 step %c1 iter_args(%tok = %atok) -> (!aref.token) {
          %va, %vb, %gtok = aref.get.enter %ab : <memref<2x16x32xi8>, memref<2x32x16xi8>> -> memref<16x32xi8>, memref<32x16xi8>, !aref.token
          %vacc = aref.buffer %acc, %tok : <memref<1x16x16xi32>> -> memref<16x16xi32>
          linalg.matmul {cast = #linalg.type_fn<cast_signed>}
            ins(%va, %vb : memref<16x32xi8>, memref<32x16xi8>)
            outs(%vacc : memref<16x16xi32>)
          aref.get.exit %ab, %gtok [#aref.async_op<rvm_mma>] : <memref<2x16x32xi8>, memref<2x32x16xi8>>
          scf.yield %tok : !aref.token
        }
        aref.put.exit %acc, %atok_done [#aref.async_op<rvm_mma>] : <memref<1x16x16xi32>>
      }
    }
    return
  }
}
