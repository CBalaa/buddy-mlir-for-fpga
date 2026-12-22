// clang-format off
// RUN: mkdir -p %t.dir
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/panels.mlir \
// RUN:   --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
// RUN:   --convert-contract-to-aref --aref-optimize \
// RUN:   --bdl-plan="mode=merge-ab-drain" --bdl-emit --bdl-verify \
// RUN:   | buddy-translate --bdl-to-c -o %t.dir/kernel.c
// RUN: cc -std=c11 -O2 -I%t.dir -I%S/../../examples/BDLv1Mini/runtime \
// RUN:   %s -o %t.exe && %t.exe
// Run the same padded 3x3 output grid with both loop orders. MN reuses
// the A input within a stripe. NM alternates slots after five panels.
// RUN: sed 's/19/67/g;s/257/128/g' %S/../../examples/BDLv1Mini/gemm/relu.mlir \
// RUN:   | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
// RUN:   --convert-contract-to-aref --aref-schedule="pipeline=inter order=mn reuse=true" \
// RUN:   --bdl-map="banks=compact" --bdl-emit --bdl-verify \
// RUN:   | buddy-translate --bdl-to-c -o %t.dir/kernel.c
// RUN: cc -std=c11 -O2 -I%t.dir -I%S/../../examples/BDLv1Mini/runtime \
// RUN:   %s -o %t.exe && %t.exe
// RUN: sed 's/19/67/g;s/257/1025/g' %S/../../examples/BDLv1Mini/gemm/relu.mlir \
// RUN:   | buddy-opt --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
// RUN:   --convert-contract-to-aref --aref-schedule="pipeline=both order=nm" \
// RUN:   --bdl-map --bdl-emit --bdl-verify \
// RUN:   | buddy-translate --bdl-to-c -o %t.dir/kernel.c
// RUN: cc -std=c11 -O2 -I%t.dir -I%S/../../examples/BDLv1Mini/runtime \
// RUN:   %s -o %t.exe && %t.exe
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/relu.mlir \
// RUN:   --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
// RUN:   --convert-contract-to-aref --aref-optimize \
// RUN:   --bdl-plan="mode=double-buffer resident=true" --bdl-emit --bdl-verify \
// RUN:   | buddy-translate --bdl-to-c -o %t.dir/kernel.c
// RUN: cc -std=c11 -O2 -I%t.dir -I%S/../../examples/BDLv1Mini/runtime \
// RUN:   %s -o %t.exe && %t.exe
// RUN: buddy-opt %S/../../examples/BDLv1Mini/gemm/zero.mlir \
// RUN:   --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
// RUN:   --convert-contract-to-aref --aref-optimize \
// RUN:   --bdl-plan="mode=serial" --bdl-emit --bdl-verify \
// RUN:   | buddy-translate --bdl-to-c -o %t.dir/kernel.c
// RUN: cc -std=c11 -O2 -I%t.dir -I%S/../../examples/BDLv1Mini/runtime \
// RUN:   %s -o %t.exe && %t.exe
// clang-format on

// Licensed under the Apache License, Version 2.0. See LICENSE for details.
#include "../../examples/BDLv1Mini/tools/host_device.c"
