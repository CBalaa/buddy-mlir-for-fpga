// RUN: buddy-opt %s --aref-verify --bdl-plan='mode=double-buffer tile-k=64' --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s
// RUN: buddy-opt %s --aref-verify --bdl-plan='mode=serial' --bdl-emit --bdl-verify -o /dev/null
// RUN: not buddy-opt %s --bdl-plan='mode=merge-ab-drain' 2>&1 | FileCheck %s --check-prefix=SINGLE
// RUN: sed '/aref.get.exit %ra/d' %s | not buddy-opt --bdl-plan 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: buddy-opt %s --bdl-plan='mode=double-buffer' -o %t
// RUN: sed 's/mode = "double-buffer"/mode = "merge-ab-drain"/' %t | not buddy-opt --bdl-emit 2>&1 | FileCheck %s --check-prefix=SINGLE

// One combined channel with two reader leases. The sole GEMM task
// consumes both. Both returns are required before releasing this channel.
// CHECK: bdl.program {{.*}}mode = "double-buffer"
// CHECK: bdl.repeat.begin
// CHECK: bdl.rvm.mma
// CHECK: bdl.rvm.arrive
// CHECK: bdl.repeat.end
// SINGLE: merge-ab-drain requires a single RVM reader
// MISSING: channel destroyed without complete reader returns
func.func @gemm(%lhs: memref<32x256xi8>, %rhs: memref<256x32xi8>,
    %out: memref<32x32xi32>) {
  %g = arith.constant 0 : index
  %acc = memref.alloca() : memref<32x32xi32>
  %init = aref.copy %out to %acc : memref<32x32xi32> to memref<32x32xi32>
  %a = memref.alloca() : memref<32x256xi8>
  %b = memref.alloca() : memref<256x32xi8>
  %ab = aref.create readers 2
  %w = aref.put.enter %ab[%g]
  %ta = aref.copy %lhs to %a after(%w : !aref.lease) : memref<32x256xi8> to memref<32x256xi8>
  %tb = aref.copy %rhs to %b after(%w : !aref.lease) : memref<256x32xi8> to memref<256x32xi8>
  %ready = aref.put.exit %w after[%ta, %tb]
  %ra = aref.get.enter %ab[%g] after %ready
  %rb = aref.get.enter %ab[%g] after %ready
  %t = aref.execute after(%init, %ra, %rb : !aref.token, !aref.lease, !aref.lease) {
    linalg.matmul ins(%a, %b : memref<32x256xi8>, memref<256x32xi8>)
                  outs(%acc : memref<32x32xi32>)
  }
  aref.get.exit %rb after[%t]
  aref.get.exit %ra after[%t]
  aref.destroy %ab
  %d = aref.copy %acc to %out after(%t : !aref.token) : memref<32x32xi32> to memref<32x32xi32>
  aref.await[%d]
  return
}
