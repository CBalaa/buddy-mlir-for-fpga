// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify -o %t.ir
// RUN: FileCheck %s --check-prefix=RAW < %t.ir
// RUN: buddy-opt %t.ir --aref-canonicalize --aref-verify | FileCheck %s --check-prefix=CANON
// RUN: buddy-opt %t.ir --aref-combine --aref-verify | FileCheck %s --check-prefix=COMBINE
// RUN: sed 's/ {aref.role = "[AB]"}//g' %t.ir | buddy-opt --aref-combine --aref-verify | FileCheck %s --check-prefix=COMBINE
// Reverse the two panel loads. The first op after the dot is then a
// get.exit that the combining pass removes.
// RUN: sed '/memref.copy %av/{N;h;d;}; /memref.copy %bv/{N;G;}' %S/../../examples/BDLv1Mini/gemm/panels.mlir | buddy-opt --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify -o %t.ba
// RUN: buddy-opt %t.ba --aref-combine --aref-verify | FileCheck %s --check-prefix=COMBINE
// RUN: buddy-opt %t.ba --aref-optimize --aref-verify --bdl-plan --bdl-plan-verify --bdl-emit --bdl-verify -o /dev/null
// RUN: buddy-opt %t.ir --aref-lifetime --aref-verify | FileCheck %s --check-prefix=LIFE
// RUN: buddy-opt %t.ir --aref-reuse --aref-verify | FileCheck %s --check-prefix=REUSE
// RUN: buddy-opt %t.ir --aref-schedule --aref-verify | FileCheck %s --check-prefix=SCHEDULE
// RUN: buddy-opt %t.ir --aref-optimize --aref-verify -o %t.opt
// RUN: buddy-opt %t.opt --aref-optimize --aref-verify -o %t.again
// RUN: diff %t.opt %t.again
// RUN: buddy-opt %t.ir --aref-schedule --aref-lifetime --aref-reuse --aref-combine --aref-canonicalize --aref-verify -o %t.reverse
// RUN: diff %t.opt %t.reverse
// RUN: buddy-opt %t.ir --lower-aref-to-sync --kernel-contract-verify -o %t.before
// RUN: buddy-opt %t.opt --lower-aref-to-sync --kernel-contract-verify -o %t.after
// RUN: diff %t.before %t.after
// RUN: diff %t.contract %t.after

// The K offset advances by 256, the logical generation by one.
// RAW: %[[C:.*]] = aref.copy
// RAW: %[[SUM:.*]] = scf.for {{.*}} iter_args(%[[PREV:.*]] = %[[C]]) -> (!aref.token)
// RAW: %[[OFF:.*]] = arith.subi
// RAW: %[[GEN:.*]] = arith.divui %[[OFF]],
// RAW: %[[A:.*]] = aref.create readers 1 {aref.role = "A"}
// RAW: %[[WRITE:.*]] = aref.put.enter %[[A]][%[[GEN]]]
// RAW: %[[LOAD:.*]] = aref.copy {{.*}} after(%[[WRITE]] : !aref.lease)
// RAW: %[[READY:.*]] = aref.put.exit %[[WRITE]] after[%[[LOAD]]]
// RAW: %[[B:.*]] = aref.create readers 1 {aref.role = "B"}
// RAW: %[[GET:.*]] = aref.get.enter %[[A]][%[[GEN]]] after %[[READY]]
// RAW: %[[DOT:.*]] = aref.execute after(%[[PREV]], %[[GET]], %[[READY]],
// RAW: linalg.matmul
// RAW: aref.get.exit %[[GET]] after[%[[DOT]]]
// RAW: aref.destroy %[[A]]
// RAW: scf.yield %[[DOT]] : !aref.token
// RAW: %[[STORE:.*]] = aref.copy {{.*}} after(%[[SUM]] : !aref.token)
// RAW: aref.await[%[[STORE]]]

// CANON: aref.execute after({{.*}} : !aref.token, !aref.lease, !aref.lease)
// COMBINE: aref.create readers 1 {aref.role = "AB"}
// COMBINE: %[[WR:.*]] = aref.put.enter
// COMBINE: %[[LHS:.*]] = aref.copy {{.*}} after(%[[WR]] : !aref.lease)
// COMBINE: %[[RHS:.*]] = aref.copy {{.*}} after(%[[WR]] : !aref.lease)
// COMBINE: aref.put.exit %[[WR]] after[%[[LHS]], %[[RHS]]]
// COMBINE: aref.get.enter
// COMBINE-NOT: aref.get.enter
// COMBINE: aref.execute after({{.*}} : !aref.token, !aref.lease)
// LIFE-COUNT-2: aref.create readers 1 {aref.first_use = 2 : i64, aref.last_read = 2 : i64
// REUSE: aref.reuse_b
// REUSE: aref.copy {{.*}}aref.invariant_axis = "m"
// SCHEDULE: aref.prefetch = 1 : i64
// SCHEDULE: aref.put.enter {{.*}}aref.stage = 0
// SCHEDULE: aref.copy {{.*}}aref.stage = 0
// SCHEDULE: aref.get.enter {{.*}}aref.stage = 1
// SCHEDULE: aref.execute {{.*}}aref.stage = 1
// SCHEDULE: aref.get.exit {{.*}}aref.stage = 1
// SCHEDULE: aref.stages = 2 : i64
