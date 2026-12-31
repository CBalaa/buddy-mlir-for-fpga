// RUN: buddy-opt %s --aref-verify --aref-simulate="check-functional=true" --bdl-plan='mode=double-buffer tile-k=64' --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s
// RUN: buddy-opt %s --aref-verify --bdl-plan='mode=serial' --bdl-emit --bdl-verify -o /dev/null
// RUN: not buddy-opt %s --bdl-plan='mode=merge-ab-drain' 2>&1 | FileCheck %s --check-prefix=SINGLE
// RUN: sed 's/aref.get.exit %ch_b/\/\/ missing exit/' %s | not buddy-opt --bdl-plan 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: buddy-opt %s --bdl-plan='mode=double-buffer' -o %t
// RUN: sed 's/mode = "double-buffer"/mode = "merge-ab-drain"/' %t | not buddy-opt --bdl-emit 2>&1 | FileCheck %s --check-prefix=SINGLE

// One B channel held across two 32x32 M tiles via `aref.get.enter` +
// `aref.buffer` + `aref.get.exit`.
// CHECK: bdl.program {{.*}}mode = "double-buffer"
// CHECK: bdl.repeat.begin
// CHECK: bdl.rvm.mma
// CHECK: bdl.rvm.arrive
// CHECK: bdl.repeat.end
// SINGLE: merge-ab-drain requires a single RVM reader
// MISSING: unclosed ARef enter region at stream exit
module attributes {contract.abi = {args_disjoint = true}} {
func.func @gemm(%lhs: memref<64x256xi8>, %rhs: memref<256x32xi8>,
    %out: memref<64x32xi32>) {
  aref.program machine({
    name = "in-order-issuers-offline-estimate",
    engines = {loader = "copy", rvm = "matrix", rvv = "vector"},
    resources = {
      copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64},
      matrix = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 1 : i64, rate = 512 : i64},
      vector = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 1 : i64, rate = 8 : i64}
    }
  }) {
    %buf_c = memref.alloc() : memref<2x32x32xi32>
    %buf_a = memref.alloc() : memref<2x32x256xi8>
    %buf_b = memref.alloc() : memref<1x256x32xi8>
    %buf_acc = memref.alloc() : memref<2x32x32xi32>

    %ch_c = aref.create %buf_c {aref.role = "C"} : <memref<2x32x32xi32>>
    %ch_a = aref.create %buf_a {aref.role = "A"} : <memref<2x32x256xi8>>
    %ch_b = aref.create %buf_b {aref.role = "B"} : <memref<1x256x32xi8>>
    %ch_acc = aref.create %buf_acc {aref.role = "ACC"} : <memref<2x32x32xi32>>

    aref.with @loader {
      %c_sub0 = memref.subview %out[0, 0] [32, 32] [1, 1] : memref<64x32xi32> to memref<32x32xi32, strided<[32, 1]>>
      %buf_c0, %tc0 = aref.put.enter %ch_c : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %c_sub0, %buf_c0 : memref<32x32xi32, strided<[32, 1]>> to memref<32x32xi32>
      aref.put.exit %ch_c, %tc0 [#aref.async_op<dma_load>] : <memref<2x32x32xi32>>

      %c_sub1 = memref.subview %out[32, 0] [32, 32] [1, 1] : memref<64x32xi32> to memref<32x32xi32, strided<[32, 1], offset: 1024>>
      %buf_c1, %tc1 = aref.put.enter %ch_c : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %c_sub1, %buf_c1 : memref<32x32xi32, strided<[32, 1], offset: 1024>> to memref<32x32xi32>
      aref.put.exit %ch_c, %tc1 [#aref.async_op<dma_load>] : <memref<2x32x32xi32>>

      %a_sub0 = memref.subview %lhs[0, 0] [32, 256] [1, 1] : memref<64x256xi8> to memref<32x256xi8, strided<[256, 1]>>
      %buf_a0, %ta0 = aref.put.enter %ch_a : <memref<2x32x256xi8>> -> memref<32x256xi8>, !aref.token
      memref.copy %a_sub0, %buf_a0 : memref<32x256xi8, strided<[256, 1]>> to memref<32x256xi8>
      aref.put.exit %ch_a, %ta0 [#aref.async_op<dma_load>] : <memref<2x32x256xi8>>

      %a_sub1 = memref.subview %lhs[32, 0] [32, 256] [1, 1] : memref<64x256xi8> to memref<32x256xi8, strided<[256, 1], offset: 8192>>
      %buf_a1, %ta1 = aref.put.enter %ch_a : <memref<2x32x256xi8>> -> memref<32x256xi8>, !aref.token
      memref.copy %a_sub1, %buf_a1 : memref<32x256xi8, strided<[256, 1], offset: 8192>> to memref<32x256xi8>
      aref.put.exit %ch_a, %ta1 [#aref.async_op<dma_load>] : <memref<2x32x256xi8>>

      %buf_bw, %tb = aref.put.enter %ch_b : <memref<1x256x32xi8>> -> memref<256x32xi8>, !aref.token
      memref.copy %rhs, %buf_bw : memref<256x32xi8> to memref<256x32xi8>
      aref.put.exit %ch_b, %tb [#aref.async_op<dma_load>] : <memref<1x256x32xi8>>
    }

    aref.with @storer {
      %d_sub0 = memref.subview %out[0, 0] [32, 32] [1, 1] : memref<64x32xi32> to memref<32x32xi32, strided<[32, 1]>>
      %buf_d0, %td0 = aref.get.enter %ch_acc : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %buf_d0, %d_sub0 : memref<32x32xi32> to memref<32x32xi32, strided<[32, 1]>>
      aref.get.exit %ch_acc, %td0 [#aref.async_op<dma_store>] : <memref<2x32x32xi32>>

      %d_sub1 = memref.subview %out[32, 0] [32, 32] [1, 1] : memref<64x32xi32> to memref<32x32xi32, strided<[32, 1], offset: 1024>>
      %buf_d1, %td1 = aref.get.enter %ch_acc : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %buf_d1, %d_sub1 : memref<32x32xi32> to memref<32x32xi32, strided<[32, 1], offset: 1024>>
      aref.get.exit %ch_acc, %td1 [#aref.async_op<dma_store>] : <memref<2x32x32xi32>>
    }

    aref.with @rvm {
      %vacc0, %tacc0 = aref.put.enter %ch_acc : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      %vc0, %rgc0 = aref.get.enter %ch_c : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %vc0, %vacc0 : memref<32x32xi32> to memref<32x32xi32>
      aref.get.exit %ch_c, %rgc0 [#aref.async_op<rvm_mma>] : <memref<2x32x32xi32>>

      %va0, %ra0 = aref.get.enter %ch_a : <memref<2x32x256xi8>> -> memref<32x256xi8>, !aref.token
      %vb0, %rb = aref.get.enter %ch_b : <memref<1x256x32xi8>> -> memref<256x32xi8>, !aref.token
      %acc_view0 = aref.buffer %ch_acc, %tacc0 : <memref<2x32x32xi32>> -> memref<32x32xi32>
      linalg.matmul {cast = #linalg.type_fn<cast_signed>}
        ins(%va0, %vb0 : memref<32x256xi8>, memref<256x32xi8>)
        outs(%acc_view0 : memref<32x32xi32>)
      aref.get.exit %ch_a, %ra0 [#aref.async_op<rvm_mma>] : <memref<2x32x256xi8>>
      aref.put.exit %ch_acc, %tacc0 [#aref.async_op<rvm_mma>] : <memref<2x32x32xi32>>

      %vacc1, %tacc1 = aref.put.enter %ch_acc : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      %vc1, %rgc1 = aref.get.enter %ch_c : <memref<2x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %vc1, %vacc1 : memref<32x32xi32> to memref<32x32xi32>
      aref.get.exit %ch_c, %rgc1 [#aref.async_op<rvm_mma>] : <memref<2x32x32xi32>>

      %va1, %ra1 = aref.get.enter %ch_a : <memref<2x32x256xi8>> -> memref<32x256xi8>, !aref.token
      %vb1 = aref.buffer %ch_b, %rb : <memref<1x256x32xi8>> -> memref<256x32xi8>
      %acc_view1 = aref.buffer %ch_acc, %tacc1 : <memref<2x32x32xi32>> -> memref<32x32xi32>
      linalg.matmul {cast = #linalg.type_fn<cast_signed>}
        ins(%va1, %vb1 : memref<32x256xi8>, memref<256x32xi8>)
        outs(%acc_view1 : memref<32x32xi32>)
      aref.get.exit %ch_a, %ra1 [#aref.async_op<rvm_mma>] : <memref<2x32x256xi8>>
      aref.get.exit %ch_b, %rb [#aref.async_op<rvm_mma>] : <memref<1x256x32xi8>>
      aref.put.exit %ch_acc, %tacc1 [#aref.async_op<rvm_mma>] : <memref<2x32x32xi32>>
    }
  }
  return
}
}
