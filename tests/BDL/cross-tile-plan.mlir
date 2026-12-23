// RUN: sed 's/19/67/g;s/257/1537/g' %S/../../examples/BDLv1Mini/gemm/relu.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify -o %t.contract
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=both order=nm' --aref-verify --bdl-map --bdl-plan-verify --bdl-print-plan -o %t.plan 2> %t.json
// RUN: buddy-opt %t.plan --bdl-emit --bdl-verify --bdl-print-plan -o %t.bdl 2> %t.emitted
// RUN: diff %t.json %t.emitted
// RUN: FileCheck %s --check-prefix=BOTH < %t.bdl
// RUN: FileCheck %s --check-prefix=STATS < %t.json
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=inter order=nm' --aref-verify --bdl-map --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=INTER
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=intra order=nm' --aref-verify --bdl-map --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=INTRA
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=serial order=nm' --aref-verify --bdl-map --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: sed 's/65/33/g' %S/../../examples/BDLv1Mini/gemm/relu.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --convert-contract-to-aref -o %t.small
// RUN: buddy-opt %t.small --bdl-plan='pipeline=both order=mn tile-m=64 tile-n=64' --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=RETILE
// RUN: buddy-opt %t.small --bdl-plan='pipeline=both tile-m=64 tile-n=32 groups=1' --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=INTRA
// RUN: buddy-opt %t.small --bdl-plan='pipeline=inter tile-m=64 tile-n=32 groups=1' --bdl-plan-verify --bdl-emit --bdl-verify | FileCheck %s --check-prefix=SERIAL
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=intra order=mn' --bdl-map --bdl-emit --bdl-verify | FileCheck %s --check-prefix=MN
// RUN: buddy-opt %t.contract --convert-contract-to-aref='pipeline=serial order=mn' --bdl-map --bdl-emit --bdl-verify | FileCheck %s --check-prefix=MN
// RUN: buddy-opt %t.small --bdl-plan='pipeline=intra order=mn resident=true tile-n=16' --bdl-emit --bdl-verify | FileCheck %s --check-prefix=KEEP

// The seven-panel reduction peels the first panel for D(t-1), repeats
// two interior pairs, then executes the last two panels. Panel 1 starts
// before panel 0 computes. The next tile enters before the last MMA.
// The placement can order C either side of the A/B pair and retire the
// previous tile after any of the first panel's 32 MMAs.
// BOTH: bdl.program {{.*}}pipeline = "both"
// BOTH: bdl.tile.begin {{.*}}delta = 0
// BOTH-NEXT: bdl.rvm.config
// BOTH-DAG: bdl.dma.load {{.*}}role = "C"
// BOTH-DAG: bdl.dma.load {{.*}}role = "A"
// BOTH-DAG: bdl.dma.load {{.*}}role = "B"
// BOTH: bdl.tile.end
// BOTH: bdl.dma.load {{.*}}panel = 1
// BOTH: bdl.rvm.mma
// BOTH: bdl.tile.begin {{.*}}delta = -1
// BOTH-NEXT: bdl.rvv.relu
// BOTH-NEXT: bdl.rvv.fence
// BOTH-NEXT: bdl.event.bind <id = 3>
// BOTH-NEXT: bdl.dma.store
// BOTH-NEXT: bdl.tile.end
// BOTH: bdl.event.wait <id = 3
// BOTH: bdl.repeat.begin <count = 2>
// BOTH: bdl.dma.load {{.*}}panel = 2
// BOTH: bdl.dma.load {{.*}}panel = 3
// BOTH: bdl.repeat.end
// BOTH: bdl.dma.load {{.*}}panel = 6
// BOTH: bdl.tile.begin {{.*}}delta = 1
// BOTH-DAG: bdl.dma.load {{.*}}role = "C"
// BOTH-DAG: bdl.dma.load {{.*}}panel = 0{{.*}}role = "A"
// BOTH-DAG: bdl.dma.load {{.*}}panel = 0{{.*}}role = "B"
// BOTH: bdl.tile.end
// BOTH: bdl.rvm.mma
// BOTH: bdl.rvm.store
// BOTH: bdl.tile.begin {{.*}}delta = 2
// BOTH: bdl.dma.store
// BOTH: bdl.event.unbind <id = 3>
// BOTH-NEXT: bdl.tile.end

// Nine output tiles, two 4 KiB C/D transfers per tile, and seven pairs of
// 8 KiB A/B transfers. The prologue and epilogue each run exactly once.
// STATS: "inputs_first":{{true|false}}
// STATS-SAME: "order":"nm"
// STATS-SAME: "repetitions":2
// STATS-SAME: "k_panels":7
// STATS-SAME: "retire_at":{{([1-9]|[12][0-9]|3[0-2])}},
// STATS-SAME: "dma_bytes":1105920,"mma":2016,"spm_bytes":49152,"sync":153

// INTER: bdl.program {{.*}}pipeline = "inter"
// INTER: bdl.event.wait <id = 0
// INTER-NOT: bdl.dma.load
// INTER: bdl.rvm.mma
// INTER: bdl.tile.begin {{.*}}delta = -1
// INTER: bdl.dma.store
// INTER: bdl.rvm.arrive
// INTER: bdl.dma.load {{.*}}panel = 1
// INTER: bdl.tile.begin {{.*}}delta = 1
// INTER: bdl.dma.load {{.*}}panel = 0

// INTRA: bdl.program {{.*}}pipeline = "intra"
// INTRA-NOT: bdl.tile.begin
// INTRA: bdl.dma.load {{.*}}panel = 1
// INTRA: bdl.rvm.mma
// INTRA-NOT: bdl.tile.begin
// INTRA: bdl.rvv.relu
// INTRA: bdl.dma.store

// SERIAL: bdl.program {{.*}}pipeline = "serial"
// SERIAL-NOT: bdl.tile.begin
// SERIAL: bdl.rvm.mma
// SERIAL: bdl.rvm.arrive
// SERIAL: bdl.dma.load {{.*}}panel = 1
// SERIAL-NOT: bdl.tile.begin
// SERIAL: bdl.rvv.relu
// SERIAL: bdl.dma.store

// A 64x32 tile covers the full 33x19 result and falls back to intra or
// serial above. Starting at 64x64 exceeds Acc capacity. Halving M splits
// the result into two tiles and restores cross-tile issue in mn order.
// RETILE: bdl.program {{.*}}groups = 1
// RETILE-SAME: order = "mn"
// RETILE-SAME: pipeline = "both"
// RETILE-SAME: tm = 32 : i64, tn = 64 : i64
// RETILE: bdl.tile.begin {{.*}}delta = 1
// RETILE: bdl.rvm.mma

// The traversal order is independent of the two pipeline switches.
// MN: bdl.program {{.*}}order = "mn"
// MN-NOT: bdl.tile.begin
// MN: bdl.rvm.mma
// MN-NOT: bdl.tile.begin
// MN: bdl.dma.store

// N is the inner dimension, so both A panels survive across N tiles.
// KEEP: bdl.program {{.*}}order = "mn"{{.*}}resident = true
// KEEP: bdl.dma.load {{.*}}panel = 0, role = "A", first = true
// KEEP: bdl.dma.load {{.*}}panel = 0, role = "B", first = false
// KEEP: bdl.event.wait <id = 0, count = 2, first = true>
// KEEP: bdl.dma.load {{.*}}panel = 1, role = "A", first = true
