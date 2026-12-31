//===- ARef.td - Triton-style asynchronous references ------*- tablegen -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_AREF_TD
#define BUDDY_DIALECT_AREF_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def ARef_Dialect : Dialect {
  let name = "aref";
  let cppNamespace = "::buddy::aref";
  let summary = "Triton-style asynchronous references and per-engine streams";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// ARef Attributes
//===----------------------------------------------------------------------===//

def ARef_AsyncOpKind : I32EnumAttr<
    "AsyncOpKind",
    "Hardware completion mechanism signaling an ARef barrier on region exit",
    [
      I32EnumAttrCase<"None", 0, "none">,
      I32EnumAttrCase<"DMALoad", 1, "dma_load">,
      I32EnumAttrCase<"DMAStore", 2, "dma_store">,
      I32EnumAttrCase<"RVMMMA", 3, "rvm_mma">,
      I32EnumAttrCase<"RVV", 4, "rvv">,
    ]> {
  let cppNamespace = "::buddy::aref";
  let genSpecializedAttr = 0;
}

def ARef_AsyncOpAttr : EnumAttr<ARef_Dialect, ARef_AsyncOpKind, "async_op"> {
  let assemblyFormat = "`<` $value `>`";
}

def ARef_AsyncOpArrayAttr :
    TypedArrayAttrBase<ARef_AsyncOpAttr, "array of ARef async_op attributes">;

//===----------------------------------------------------------------------===//
// ARef Types
//===----------------------------------------------------------------------===//

class ARef_Type<string name, string spelling> : TypeDef<ARef_Dialect, name> {
  let mnemonic = spelling;
}

def ARef_Ref : ARef_Type<"Ref", "ref"> {
  let summary = "Asynchronous reference to one or more multi-buffered memrefs";
  let parameters = (ins ArrayRefParameter<"::mlir::MemRefType">:$bufferTypes);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    int64_t getDepth() const {
      return getBufferTypes().front().getDimSize(0);
    }
    ::mlir::MemRefType getSlotType(size_t index = 0) const;
    ::llvm::SmallVector<::mlir::MemRefType> getSlotTypes() const;
  }];
}

def ARef_Token : ARef_Type<"Token", "token"> {
  let summary = "Compile-time pairing handle connecting enter, buffer and exit";
}

def ARef_Barrier : ARef_Type<"Barrier", "barrier"> {
  let summary = "Lowered ring array of Empty or Full stage barriers";
  let parameters = (ins "int64_t":$depth);
  let assemblyFormat = "`<` $depth `>`";
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// ARef Operations
//===----------------------------------------------------------------------===//

class ARef_Op<string name, list<Trait> traits = []> :
    Op<ARef_Dialect, name, traits>;

def ARef_ProgramOp : ARef_Op<"program", [SingleBlock, NoTerminator]> {
  let summary = "Concurrent multi-engine in-order asynchronous program scope";
  let arguments = (ins OptionalAttr<DictionaryAttr>:$machine);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat =
      "(`machine` `(` $machine^ `)`)? attr-dict-with-keyword $body";
  let extraClassDeclaration = [{
    ::mlir::DictionaryAttr getEffectiveMachineAttr();
  }];
  let hasVerifier = 1;
}

def ARef_WithOp : ARef_Op<"with", [HasParent<"::buddy::aref::ProgramOp">,
                                   SingleBlock, NoTerminator]> {
  let summary = "Strictly in-order execution stream bound to one engine issuer";
  let arguments = (ins FlatSymbolRefAttr:$engine,
                       DefaultValuedAttr<I64Attr, "0">:$issuer);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat =
      "$engine (`[` $issuer^ `]`)? attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def ARef_CreateOp : ARef_Op<"create", [
    Pure,
    HasParent<"::buddy::aref::ProgramOp">,
    RangedTypesMatchWith<"backing buffer types match ARef buffer types",
                         "ref", "buffers",
                         "::llvm::cast<::buddy::aref::RefType>($_self)"
                         ".getBufferTypes()">]> {
  let summary = "Wrap multi-buffered allocations into an asynchronous reference";
  let arguments = (ins Variadic<AnyMemRef>:$buffers);
  let results = (outs ARef_Ref:$ref);
  let assemblyFormat = "$buffers attr-dict `:` type($ref)";
  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$buffers)>
  ];
  let hasVerifier = 1;
}

def ARef_BufferOp : ARef_Op<"buffer", [Pure]> {
  let summary = "Access slot views of an active ARef token without waiting";
  let arguments = (ins ARef_Ref:$ref,
                       ARef_Token:$token,
                       Optional<Index>:$stage);
  let results = (outs Variadic<AnyMemRef>:$buffers);
  let assemblyFormat = [{
    $ref (`[` $stage^ `]`)? `,` $token attr-dict
    `:` type($ref) `->` type($buffers)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$token)>
  ];
  let hasVerifier = 1;
}

def ARef_PutEnterOp : ARef_Op<"put.enter", [AttrSizedOperandSegments]> {
  let summary = "Wait for an empty ring slot and enter an ARef write region";
  let arguments = (ins ARef_Ref:$ref,
                       Optional<Index>:$stage,
                       Optional<Index>:$phase);
  let results = (outs Variadic<AnyMemRef>:$buffers,
                      ARef_Token:$token);
  let assemblyFormat = [{
    $ref (`[` $stage^ `,` $phase `]`)? attr-dict
    `:` type($ref) `->` type(results)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ref)>,
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$stage,
                   "::mlir::Value":$phase)>
  ];
  let hasVerifier = 1;
}

def ARef_PutExitOp : ARef_Op<"put.exit"> {
  let summary = "Leave an ARef write region and signal Full via async_ops";
  let arguments = (ins ARef_Ref:$ref,
                       ARef_Token:$token,
                       Optional<Index>:$stage,
                       ARef_AsyncOpArrayAttr:$async_ops);
  let assemblyFormat = [{
    $ref (`[` $stage^ `]`)? `,` $token $async_ops attr-dict `:` type($ref)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$token,
                   "::mlir::ArrayAttr":$async_ops)>,
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$token,
                   "::llvm::ArrayRef<::buddy::aref::AsyncOpKind>":$kinds)>
  ];
  let hasVerifier = 1;
}

def ARef_GetEnterOp : ARef_Op<"get.enter", [AttrSizedOperandSegments]> {
  let summary = "Wait for a full ring slot and enter an ARef read region";
  let arguments = (ins ARef_Ref:$ref,
                       Optional<Index>:$stage,
                       Optional<Index>:$phase);
  let results = (outs Variadic<AnyMemRef>:$buffers,
                      ARef_Token:$token);
  let assemblyFormat = [{
    $ref (`[` $stage^ `,` $phase `]`)? attr-dict
    `:` type($ref) `->` type(results)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ref)>,
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$stage,
                   "::mlir::Value":$phase)>
  ];
  let hasVerifier = 1;
}

def ARef_GetExitOp : ARef_Op<"get.exit"> {
  let summary = "Leave an ARef read region and signal Empty via async_ops";
  let arguments = (ins ARef_Ref:$ref,
                       ARef_Token:$token,
                       Optional<Index>:$stage,
                       ARef_AsyncOpArrayAttr:$async_ops);
  let assemblyFormat = [{
    $ref (`[` $stage^ `]`)? `,` $token $async_ops attr-dict `:` type($ref)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$token,
                   "::mlir::ArrayAttr":$async_ops)>,
    OpBuilder<(ins "::mlir::Value":$ref, "::mlir::Value":$token,
                   "::llvm::ArrayRef<::buddy::aref::AsyncOpKind>":$kinds)>
  ];
  let hasVerifier = 1;
}

// Observe output completion without acquiring a read lease. The absolute
// generation prevents a delayed observer from missing a parity transition.
def ARef_WaitStoreOp : ARef_Op<"wait_store"> {
  let summary = "Wait for actual writeback completion of an output generation";
  let arguments = (ins ARef_Ref:$ref, Index:$generation,
                       DefaultValuedAttr<I64Attr, "1">:$window);
  let assemblyFormat =
      "$ref `,` $generation (`window` `(` $window^ `)`)? attr-dict `:` type($ref)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Lowered Ring-Barrier Operations (produced by --aref-lower)
//===----------------------------------------------------------------------===//

def ARef_InitBarrierOp : ARef_Op<"init_barrier", [
    HasParent<"::buddy::aref::ProgramOp">]> {
  let summary = "Initialize a ring array of Empty or Full stage barriers";
  let arguments = (ins I64Attr:$arrival_count);
  let results = (outs ARef_Barrier:$barrier);
  let assemblyFormat =
      "`count` `(` $arrival_count `)` attr-dict `:` type($barrier)";
  let hasVerifier = 1;
}

def ARef_WaitBarrierOp : ARef_Op<"wait_barrier"> {
  let summary = "Wait on a ring barrier slot for the given parity phase";
  let arguments = (ins ARef_Barrier:$barrier, Index:$stage, Index:$phase);
  let assemblyFormat =
      "$barrier `[` $stage `]` `,` $phase attr-dict `:` type($barrier)";
  let hasVerifier = 1;
}

// Store completion uses monotonic per-slot sequence numbers starting at -1.
// Unlike parity, a completed sequence remains observable after later stores.
def ARef_WaitStoreBarrierOp : ARef_Op<"wait_store_barrier"> {
  let summary = "Wait until a store completion slot reaches a sequence number";
  let arguments = (ins ARef_Barrier:$barrier, Index:$stage, Index:$generation);
  let assemblyFormat =
      "$barrier `[` $stage `]` `,` $generation attr-dict `:` type($barrier)";
  let hasVerifier = 1;
}

def ARef_ArriveStoreBarrierOp : ARef_Op<"arrive_store_barrier"> {
  let summary = "Advance a slot completion sequence after its DMA stores finish";
  let arguments = (ins ARef_Barrier:$barrier, Index:$stage,
                       ARef_AsyncOpArrayAttr:$async_ops);
  let assemblyFormat =
      "$barrier `[` $stage `]` $async_ops attr-dict `:` type($barrier)";
  let hasVerifier = 1;
}

def ARef_ArriveBarrierOp : ARef_Op<"arrive_barrier"> {
  let summary = "Signal hardware or stream arrival on a ring barrier slot";
  let arguments = (ins ARef_Barrier:$barrier, Index:$stage,
                       ARef_AsyncOpArrayAttr:$async_ops);
  let assemblyFormat =
      "$barrier `[` $stage `]` $async_ops attr-dict `:` type($barrier)";
  let hasVerifier = 1;
}

#endif // BUDDY_DIALECT_AREF_TD
