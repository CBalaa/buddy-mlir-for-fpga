// RUN: buddy-opt %s --aref-verify --aref-simulate="check-functional=true" --bdl-plan='mode=double-buffer tile-k=64' --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s
// RUN: buddy-opt %s --aref-verify --bdl-plan='mode=serial' --bdl-emit --bdl-verify -o /dev/null
// RUN: not buddy-opt %s --bdl-plan='mode=merge-ab-drain' 2>&1 | FileCheck %s --check-prefix=SINGLE
// RUN: sed 's/constant 2 : index/constant 3 : index/' %s | not buddy-opt --bdl-plan 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: buddy-opt %s --bdl-plan='mode=double-buffer' -o %t
// RUN: sed 's/mode = "double-buffer"/mode = "merge-ab-drain"/' %t | not buddy-opt --bdl-emit 2>&1 | FileCheck %s --check-prefix=SINGLE

// One B channel published with two reader leases and shared by two 32x32 M
// tiles. Both returns are required before the channel exits cleanly.
// CHECK: bdl.program {{.*}}mode = "double-buffer"
// CHECK: bdl.repeat.begin
// CHECK: bdl.rvm.mma
// CHECK: bdl.rvm.arrive
// CHECK: bdl.repeat.end
// SINGLE: merge-ab-drain requires a single RVM reader
// MISSING: channel destroyed or exited without complete reader returns
module attributes {contract.abi = {args_disjoint = true}} {
func.func @gemm(%lhs: memref<64x256xi8>, %rhs: memref<256x32xi8>,
    %out: memref<64x32xi32>) {
  aref.program machine({
    name = "in-order-issuers-offline-estimate",
    engines = {dma = "copy", rvm = "matrix", rvv = "vector"},
    resources = {
      copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64},
      matrix = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 1 : i64, rate = 512 : i64},
      vector = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 1 : i64, rate = 8 : i64}
    }
  }) {
    %ch_a = aref.create {aref.role = "A"} : <2 x memref<32x256xi8>>
    %ch_b = aref.create {aref.role = "B"} : <1 x memref<256x32xi8>>
    %ch_acc = aref.create {aref.role = "ACC"} : <2 x memref<32x32xi32>>

    aref.with @dma {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index

      %c_sub0 = memref.subview %out[0, 0] [32, 32] [1, 1] : memref<64x32xi32> to memref<32x32xi32>
      %wc0, %buf_c0 = aref.put.enter %ch_acc[%c0] gen %c0 : <2 x memref<32x32xi32>>
      %tc0 = aref.copy %c_sub0 to %buf_c0 after(%wc0 : !aref.lease<write>) : memref<32x32xi32> to memref<32x32xi32>
      aref.put.exit %wc0 after[%tc0]

      %c_sub1 = memref.subview %out[32, 0] [32, 32] [1, 1] : memref<64x32xi32> to memref<32x32xi32, strided<[32, 1], offset: 1024>>
      %wc1, %buf_c1 = aref.put.enter %ch_acc[%c1] gen %c0 : <2 x memref<32x32xi32>>
      %tc1 = aref.copy %c_sub1 to %buf_c1 after(%wc1 : !aref.lease<write>) : memref<32x32xi32, strided<[32, 1], offset: 1024>> to memref<32x32xi32>
      aref.put.exit %wc1 after[%tc1]

      %a_sub0 = memref.subview %lhs[0, 0] [32, 256] [1, 1] : memref<64x256xi8> to memref<32x256xi8>
      %wa0, %buf_a0 = aref.put.enter %ch_a[%c0] gen %c0 : <2 x memref<32x256xi8>>
      %ta0 = aref.copy %a_sub0 to %buf_a0 after(%wa0 : !aref.lease<write>) : memref<32x256xi8> to memref<32x256xi8>
      aref.put.exit %wa0 after[%ta0]

      %a_sub1 = memref.subview %lhs[32, 0] [32, 256] [1, 1] : memref<64x256xi8> to memref<32x256xi8, strided<[256, 1], offset: 8192>>
      %wa1, %buf_a1 = aref.put.enter %ch_a[%c1] gen %c0 : <2 x memref<32x256xi8>>
      %ta1 = aref.copy %a_sub1 to %buf_a1 after(%wa1 : !aref.lease<write>) : memref<32x256xi8, strided<[256, 1], offset: 8192>> to memref<32x256xi8>
      aref.put.exit %wa1 after[%ta1]

      %wb, %buf_b = aref.put.enter %ch_b[%c0] gen %c0 readers %c2 : <1 x memref<256x32xi8>>
      %tb = aref.copy %rhs to %buf_b after(%wb : !aref.lease<write>) : memref<256x32xi8> to memref<256x32xi8>
      aref.put.exit %wb after[%tb]

      %rd0, %buf_d0 = aref.get.enter %ch_acc[%c0] gen %c1 : <2 x memref<32x32xi32>>
      %td0 = aref.copy %buf_d0 to %c_sub0 after(%rd0 : !aref.lease<read>) : memref<32x32xi32> to memref<32x32xi32>
      aref.get.exit %rd0 after[%td0]

      %rd1, %buf_d1 = aref.get.enter %ch_acc[%c1] gen %c1 : <2 x memref<32x32xi32>>
      %td1 = aref.copy %buf_d1 to %c_sub1 after(%rd1 : !aref.lease<read>) : memref<32x32xi32> to memref<32x32xi32, strided<[32, 1], offset: 1024>>
      aref.get.exit %rd1 after[%td1]
      aref.wait[%td0, %td1]
    }

    aref.with @rvm {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %ra0, %va0 = aref.get.enter %ch_a[%c0] gen %c0 : <2 x memref<32x256xi8>>
      %rb0, %vb0 = aref.get.enter %ch_b[%c0] gen %c0 : <1 x memref<256x32xi8>>
      %macc0, %vacc0 = aref.modify.enter %ch_acc[%c0] gen %c0 -> %c1 : <2 x memref<32x32xi32>>
      %t0 = aref.execute after(%ra0, %rb0, %macc0 : !aref.lease<read>, !aref.lease<read>, !aref.lease<modify>) {
        linalg.matmul {cast = #linalg.type_fn<cast_signed>}
          ins(%va0, %vb0 : memref<32x256xi8>, memref<256x32xi8>)
          outs(%vacc0 : memref<32x32xi32>)
      }
      aref.get.exit %rb0 after[%t0]
      aref.get.exit %ra0 after[%t0]
      aref.modify.exit %macc0 after[%t0]

      %ra1, %va1 = aref.get.enter %ch_a[%c1] gen %c0 : <2 x memref<32x256xi8>>
      %rb1, %vb1 = aref.get.enter %ch_b[%c0] gen %c0 : <1 x memref<256x32xi8>>
      %macc1, %vacc1 = aref.modify.enter %ch_acc[%c1] gen %c0 -> %c1 : <2 x memref<32x32xi32>>
      %t1 = aref.execute after(%ra1, %rb1, %macc1 : !aref.lease<read>, !aref.lease<read>, !aref.lease<modify>) {
        linalg.matmul {cast = #linalg.type_fn<cast_signed>}
          ins(%va1, %vb1 : memref<32x256xi8>, memref<256x32xi8>)
          outs(%vacc1 : memref<32x32xi32>)
      }
      aref.get.exit %rb1 after[%t1]
      aref.get.exit %ra1 after[%t1]
      aref.modify.exit %macc1 after[%t1]
    }

    aref.destroy %ch_a : <2 x memref<32x256xi8>>
    aref.destroy %ch_b : <1 x memref<256x32xi8>>
    aref.destroy %ch_acc : <2 x memref<32x32xi32>>
  }
  return
}
}
