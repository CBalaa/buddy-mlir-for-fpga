//===- BDL.td - BDLv1-mini device operations ---------------*- tablegen -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_BDL_TD
#define BUDDY_DIALECT_BDL_TD

include "mlir/IR/OpBase.td"

def BDL_Dialect : Dialect {
  let name = "bdl";
  let cppNamespace = "::buddy::bdl";
  let summary = "An E6 issue stream for BDLv1-mini";
}

def BDL_ProgramOp : Op<BDL_Dialect, "program",
                          [SingleBlock, NoTerminator, IsolatedFromAbove]> {
  let summary = "Execute an ordered program over an output grid";
  let arguments = (ins DictionaryAttr:$config);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$config attr-dict-with-keyword $body";
}

// Issues have implicit effects on device state and stay in program order.
class BDL_Issue<string name, dag operands = (ins)> :
    Op<BDL_Dialect, name, [HasParent<"ProgramOp">]> {
  let arguments = operands;
  let assemblyFormat = "prop-dict attr-dict";
}

// A contiguous group for the previous (-1), next (1), first (0) or last (2)
// output tile. A -2 guard acknowledges the DMA from two tiles back.
// The first and last groups apply only at the grid boundaries.
def BDL_TileBeginOp : BDL_Issue<"tile.begin", (ins I64Attr:$delta)>;
def BDL_TileEndOp : BDL_Issue<"tile.end">;

def BDL_RepeatBeginOp : BDL_Issue<"repeat.begin", (ins I64Attr:$count)>;
def BDL_RepeatEndOp : BDL_Issue<"repeat.end">;

class BDL_Event<string name> : BDL_Issue<name, (ins I64Attr:$id)>;
def BDL_EventBindOp : BDL_Event<"event.bind">;
def BDL_EventWaitOp : BDL_Issue<"event.wait", (ins I64Attr:$id, I64Attr:$count,
                                                      BoolAttr:$first)>;
def BDL_EventClearOp : BDL_Event<"event.clear">;
def BDL_EventAckOp : BDL_Event<"event.ack">;
def BDL_EventUnbindOp : BDL_Event<"event.unbind">;
def BDL_RVMArriveOp : BDL_Event<"rvm.arrive">;
def BDL_RVVArriveOp : BDL_Event<"rvv.arrive">;

class BDL_DMA<string name> : BDL_Issue<name, (ins
    I64Attr:$id, I64Attr:$desc, I64Attr:$addr, I64Attr:$panel,
    StrAttr:$role, BoolAttr:$first)>;
def BDL_DMALoadOp : BDL_DMA<"dma.load">;
def BDL_DMAStoreOp : BDL_DMA<"dma.store">;

def BDL_RVMConfigOp : BDL_Issue<"rvm.config">;
class BDL_RVMMemory<string name> : BDL_Issue<name, (ins
    I64Attr:$reg, I64Attr:$addr, I64Attr:$stride, StrAttr:$role)>;
// With first=true a leading B load executes only at a stripe head.
// Other tiles inherit the proven payload already present in this register.
def BDL_RVMLoadOp : BDL_Issue<"rvm.load", (ins
    I64Attr:$reg, I64Attr:$addr, I64Attr:$stride, StrAttr:$role,
    OptionalAttr<BoolAttr>:$first)>;
def BDL_RVMStoreOp : BDL_RVMMemory<"rvm.store">;
class BDL_RVMProduct<string name> : BDL_Issue<name, (ins
    I64Attr:$reg, I64Attr:$lhs, I64Attr:$rhs)>;
// mul initializes the accumulator and mma adds to it.
def BDL_RVMMulOp : BDL_RVMProduct<"rvm.mul">;
def BDL_RVMMMAOp : BDL_RVMProduct<"rvm.mma">;
// All addresses are SPM byte addresses. Count is in i32 elements.
def BDL_RVVAddOp : BDL_Issue<"rvv.add", (ins
    I64Attr:$addr, I64Attr:$lhs, I64Attr:$rhs, I64Attr:$count)>;
def BDL_RVVReluOp : BDL_Issue<"rvv.relu", (ins I64Attr:$addr, I64Attr:$count)>;
def BDL_RVVFenceOp : BDL_Issue<"rvv.fence">;

#endif
