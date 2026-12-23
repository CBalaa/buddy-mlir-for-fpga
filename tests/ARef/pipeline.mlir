// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref --aref-verify -o %t.ir
// RUN: FileCheck %s --check-prefix=V3 < %t.ir
// RUN: buddy-opt %t.ir --aref-verify -o %t.rt
// RUN: diff %t.ir %t.rt
// RUN: buddy-opt %t.ir --aref-simulate="check-functional=true" -o /dev/null
// Reverse the two panel loads in the source Contract and verify full lowering + BDL mapping.
// RUN: sed '/memref.copy %av/{N;h;d;}; /memref.copy %bv/{N;G;}' %S/../../examples/BDLv1Mini/gemm/panels.mlir | buddy-opt --kernel-contract-annotate --kernel-contract-verify --convert-contract-to-aref --aref-verify --aref-simulate="check-functional=true" --bdl-map --bdl-plan-verify --bdl-emit --bdl-verify -o /dev/null

// Double-buffered 3-panel GEMM lowered directly into per-issuer @dma and @rvm streams.
// V3-LABEL: func.func @panel_gemm
// V3: aref.program machine
// V3-SAME: aref.depth = 2 : i64
// V3-SAME: aref.pipeline = "both"
// V3: %[[CHA:.*]] = aref.create {aref.role = "A"} : <2 x memref<32x256xi8>>
// V3: %[[CHB:.*]] = aref.create {aref.role = "B"} : <2 x memref<256x32xi8>>
// V3: %[[CHACC:.*]] = aref.create {aref.role = "ACC"} : <1 x memref<32x32xi32>>
// V3: aref.with @dma {
// V3: aref.put.enter %[[CHACC]]
// V3: aref.put.enter %[[CHA]]
// V3: aref.put.enter %[[CHB]]
// V3: aref.get.enter %[[CHACC]]
// V3: aref.wait
// V3: }
// V3: aref.with @rvm {
// V3: aref.get.enter %[[CHA]]
// V3: aref.get.enter %[[CHB]]
// V3: %[[MACC:.*]], %{{.*}} = aref.modify.enter %[[CHACC]][%{{.*}}] gen %{{.*}} -> %{{.*}}
// V3-COUNT-3: linalg.matmul
// V3: aref.modify.exit %[[MACC]]
// V3: }
// V3: aref.destroy %[[CHA]]
// V3: aref.destroy %[[CHB]]
// V3: aref.destroy %[[CHACC]]
