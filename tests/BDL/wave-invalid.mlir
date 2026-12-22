// RUN: sed 's/19/67/g' %S/../../examples/BDLv1Mini/gemm/relu.mlir | buddy-opt --aref-tile-gemm --kernel-contract-annotate --convert-contract-to-aref --aref-optimize --bdl-plan='pipeline=both order=nm resident=true' --bdl-plan-verify --bdl-emit --bdl-verify -o %t
// RUN: FileCheck %s --check-prefix=WAVE < %t
// RUN: sed 's/delta = 1/delta = 3/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=GUARD
// RUN: sed '/bdl.tile.begin <delta = 1>/,/bdl.tile.end/d' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=NEXT
// RUN: sed '/bdl.tile.begin <delta = -1>/,/bdl.tile.end/d' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=PREV
// RUN: sed '/bdl.tile.begin <delta = 2>/,/bdl.tile.end/d' %t | not buddy-translate --bdl-to-c 2>&1 | FileCheck %s --check-prefix=LAST
// RUN: sed '/bdl.tile.begin <delta = 1>/,/bdl.tile.end/{/bdl.dma.load <id = 1/p;}' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=BUSY
// RUN: sed '/bdl.tile.begin <delta = 1>/,/bdl.tile.end/s/first = true/first = false/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=RESIDENT
// RUN: sed '/bdl.tile.begin <delta = -1>/,/bdl.tile.end/{/bdl.rvv.fence/d;}' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=FENCE
// RUN: sed '/bdl.tile.begin <delta = -1>/,/bdl.tile.end/s/count = 1, first/count = 2, first/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: sed 's/pipeline = "both"/pipeline = "inter"/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=INTRA
// RUN: sed '/bdl.event.bind <id = 2>/,/bdl.event.unbind <id = 2>/d' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=OVERWRITE
// RUN: sed 's/b_first = false/b_first = true/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=AB
// RUN: sed 's/inputs_first = false/inputs_first = true/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=SEED
// RUN: sed 's/retire_at = 1 :/retire_at = 2 :/' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=RETIRE
// RUN: sed 's/m = 65 :/m = 33 :/;s/n = 67 :/n = 32 :/;/bdl.tile.begin <delta = -1>/,/bdl.tile.end/{/bdl.event.wait <id = 3/,/bdl.event.unbind <id = 3>/d;}' %t | not buddy-opt --bdl-verify 2>&1 | FileCheck %s --check-prefix=E3

// The 3x3 grid crosses two stripe boundaries. Both within-stripe reuse and
// refresh of B for a new stripe must respect the target tile of the guard.
// WAVE: bdl.program {{.*}}pipeline = "both"
// WAVE: bdl.tile.begin <delta = 0>
// WAVE: bdl.rvm.config
// WAVE: bdl.tile.end
// WAVE: bdl.rvm.mma
// WAVE: bdl.tile.begin <delta = -1>
// WAVE: bdl.rvv.relu
// WAVE: bdl.dma.store
// WAVE: bdl.rvm.mma
// WAVE: bdl.tile.begin <delta = 1>
// WAVE: bdl.dma.load
// WAVE: bdl.tile.end
// WAVE: bdl.rvm.mma
// WAVE: bdl.tile.begin <delta = 2>
// WAVE: bdl.dma.store
// WAVE: bdl.event.unbind <id = 3>
// GUARD: invalid or nested tile guard
// NEXT: missing next tile prefetch
// PREV: previous tile: return before final DMA completion
// LAST: return before final DMA completion
// BUSY: DMA descriptor reused while in flight
// RESIDENT: conditional DMA requires resident B
// FENCE: D DMA before RVM/RVV completion
// COUNT: incorrect event arrival count
// INTRA: inter-only pipeline prefetched a K panel before drain
// OVERWRITE: cross-tile SPM overwrite before all readers completed
// AB: input DMA sequence disagrees with b_first
// SEED: C and input DMA sequence disagrees with inputs_first
// RETIRE: previous writeback disagrees with retire_at
// E3: final tile needs the previous D descriptor and E3 released
