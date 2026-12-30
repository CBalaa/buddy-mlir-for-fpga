// RUN: buddy-opt %s --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref='pipeline=both order=nm depth=2 reuse=true' --aref-verify -o %t.aref
// RUN: buddy-opt %t.aref --bdl-map=panel-pipeline=overlap --bdl-plan-verify --bdl-print-plan -o %t.plan 2> %t.json
// RUN: buddy-opt %t.plan --bdl-emit --bdl-verify -o %t.bdl
// RUN: buddy-opt %t.bdl --bdl-verify --bdl-print-plan -o %t.roundtrip 2> %t.lowered.json
// RUN: diff %t.bdl %t.roundtrip
// RUN: diff %t.json %t.lowered.json
// RUN: FileCheck %s < %t.bdl
// RUN: buddy-opt %t.aref --bdl-plan=panel-pipeline=overlap --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s
// RUN: buddy-opt %t.aref --bdl-map --bdl-emit --bdl-verify -o %t.default
// RUN: buddy-opt %t.aref --bdl-map=panel-pipeline=off --bdl-emit --bdl-verify -o %t.off
// RUN: diff %t.default %t.bdl
// RUN: FileCheck %s --check-prefix=OFF < %t.off
// RUN: not buddy-opt %t.aref --bdl-map=panel-pipeline=invalid 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: not buddy-opt %t.aref --bdl-map='panel-pipeline=overlap event-consumer=rvm' 2>&1 | FileCheck %s --check-prefix=CONFLICT

// A 2x2 output grid exercises both a resident B and a stripe transition.
// Check new operation fields after textual plan and program round trips.
// CHECK: bdl.program {{.*}}event_consumer = "rvv"
// CHECK-SAME: panel_pipeline = "overlap"
// CHECK-SAME: pipeline = "both"
// CHECK-SAME: resident = true
// CHECK-SAME: tm = 32 : i64, tn = 64 : i64
// CHECK: bdl.rvm.mul <reg = {{[0-9]+}}, lhs = {{[0-9]+}}, rhs = {{[0-9]+}}>
// CHECK: bdl.rvv.add <addr = {{[0-9]+}}, lhs = {{[0-9]+}}, rhs = {{[0-9]+}}, count = {{[0-9]+}}>
// CHECK: bdl.rvv.arrive <id = {{[0-9]+}}>
// OFF: bdl.program
// OFF-NOT: panel_pipeline
// OFF-NOT: bdl.rvv.add
// OFF: bdl.rvm.mma
// INVALID: expected panel-pipeline=off, overlap or vector-c
// CONFLICT: cannot plan BDL GEMM

module {
  func.func @gemm(%a: memref<64x1024xi8>, %b: memref<128x1024xi8>,
                  %c: memref<64x128xi32>, %d: memref<64x128xi32>) {
    memref.copy %c, %d : memref<64x128xi32> to memref<64x128xi32>
    linalg.matmul indexing_maps = [
      affine_map<(m, n, k) -> (m, k)>,
      affine_map<(m, n, k) -> (n, k)>,
      affine_map<(m, n, k) -> (m, n)>]
      ins(%a, %b : memref<64x1024xi8>, memref<128x1024xi8>)
      outs(%d : memref<64x128xi32>)
    return
  }
}
