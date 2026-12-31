// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify -o %t.ir
// RUN: FileCheck %s < %t.ir
// RUN: buddy-opt %t.ir --aref-verify -o %t.rt
// RUN: diff %t.ir %t.rt
// RUN: buddy-opt %t.ir --aref-simulate="check-functional=true" -o /dev/null
// RUN: buddy-opt %t.ir --aref-assign-stage-phase --aref-verify --aref-simulate="check-functional=true" --aref-lower --aref-verify -o /dev/null
// Reverse the two panel loads in the source Contract and verify full lowering + BDL mapping.
// RUN: sed '/memref.copy %av/{N;h;d;}; /memref.copy %bv/{N;G;}' %S/../../examples/BDLv1Mini/gemm/panels.mlir | buddy-opt --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" --bdl-map --bdl-plan-verify --bdl-emit --bdl-verify -o /dev/null

// Double-buffered 3-panel GEMM with independent loader and storer streams.
// CHECK-LABEL: func.func @panel_gemm
// CHECK: aref.program machine
// CHECK-SAME: aref.depth = 2 : i64
// CHECK-SAME: aref.pipeline = "both"
// CHECK: %[[CHC:.*]] = aref.create %{{.*}} {aref.role = "C"} : <memref<1x32x32xi32>>
// CHECK: %[[CHA:.*]] = aref.create %{{.*}} {aref.role = "A"} : <memref<2x32x256xi8>>
// CHECK: %[[CHB:.*]] = aref.create %{{.*}} {aref.role = "B"} : <memref<2x256x32xi8>>
// CHECK: %[[CHACC:.*]] = aref.create %{{.*}} {aref.role = "ACC"} : <memref<1x32x32xi32>>
// CHECK: aref.with @loader {
// CHECK: aref.put.enter %[[CHC]]
// CHECK: aref.put.enter %[[CHA]]
// CHECK: aref.put.enter %[[CHB]]
// CHECK-NOT: aref.get.enter
// CHECK: }
// CHECK: aref.with @storer {
// CHECK: aref.get.enter %[[CHACC]]
// CHECK-NOT: aref.wait
// CHECK: }
// CHECK: aref.with @rvm {
// CHECK: %{{.*}}, %[[ACCTOK:.*]] = aref.put.enter %[[CHACC]]
// CHECK: aref.get.enter %[[CHC]]
// CHECK-COUNT-3: linalg.matmul
// CHECK: aref.put.exit %[[CHACC]], %[[ACCTOK]] [#aref.async_op<rvm_mma>]
// CHECK: }
// CHECK-NOT: aref.destroy
