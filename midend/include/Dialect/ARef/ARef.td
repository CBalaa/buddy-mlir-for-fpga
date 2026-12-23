//===- ARef.td - Multi-issuer in-order asynchronous dialect -*- tablegen -*-===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#ifndef BUDDY_DIALECT_AREF_TD
#define BUDDY_DIALECT_AREF_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def ARef_Dialect : Dialect {
  let name = "aref";
  let cppNamespace = "::buddy::aref";
  let summary = "Multi-issuer in-order asynchronous streams and four-state channels";
  let useDefaultTypePrinterParser = 1;
}

class ARef_Type<string name, string spelling> : TypeDef<ARef_Dialect, name> {
  let mnemonic = spelling;
}

def ARef_Ref : ARef_Type<"Ref", "ref"> {
  let summary = "Multi-slot typed data channel shared across issuers";
  let parameters = (ins "int64_t":$depth, "::mlir::MemRefType":$elementType);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def ARef_Lease : ARef_Type<"Lease", "lease"> {
  let summary = "Issuer-local read, write or in-place modify permission";
  let parameters = (ins "::buddy::aref::LeaseKind":$kind);
  let hasCustomAssemblyFormat = 1;
}

def ARef_Token : ARef_Type<"Token", "token"> {
  let summary = "Issuer-local asynchronous completion token";
}

def ARef_ReadLease : Type<
    CPred<"::llvm::isa<::buddy::aref::LeaseType>($_self) && "
          "::llvm::cast<::buddy::aref::LeaseType>($_self).getKind() == "
          "::buddy::aref::LeaseKind::Read">,
    "read ARef lease", "::buddy::aref::LeaseType">,
    BuildableType<"::buddy::aref::LeaseType::get($_builder.getContext(), "
                  "::buddy::aref::LeaseKind::Read)">;

def ARef_WriteLease : Type<
    CPred<"::llvm::isa<::buddy::aref::LeaseType>($_self) && "
          "::llvm::cast<::buddy::aref::LeaseType>($_self).getKind() == "
          "::buddy::aref::LeaseKind::Write">,
    "write ARef lease", "::buddy::aref::LeaseType">,
    BuildableType<"::buddy::aref::LeaseType::get($_builder.getContext(), "
                  "::buddy::aref::LeaseKind::Write)">;

def ARef_ModifyLease : Type<
    CPred<"::llvm::isa<::buddy::aref::LeaseType>($_self) && "
          "::llvm::cast<::buddy::aref::LeaseType>($_self).getKind() == "
          "::buddy::aref::LeaseKind::Modify">,
    "modify ARef lease", "::buddy::aref::LeaseType">,
    BuildableType<"::buddy::aref::LeaseType::get($_builder.getContext(), "
                  "::buddy::aref::LeaseKind::Modify)">;

def ARef_Dependency : AnyTypeOf<[ARef_Lease, ARef_Token]>;

class ARef_Op<string name, list<Trait> traits = []> :
    Op<ARef_Dialect, name, traits>;

def ARef_ProgramOp : ARef_Op<"program", [SingleBlock, NoTerminator]> {
  let summary = "Concurrent multi-issuer in-order asynchronous program scope";
  let arguments = (ins DictionaryAttr:$machine);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "`machine` `(` $machine `)` attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def ARef_WithOp : ARef_Op<"with", [HasParent<"::buddy::aref::ProgramOp">,
                                   SingleBlock, NoTerminator]> {
  let summary = "Strictly in-order instruction stream bound to one engine issuer";
  let arguments = (ins FlatSymbolRefAttr:$engine,
                       DefaultValuedAttr<I64Attr, "0">:$issuer);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$engine (`[` $issuer^ `]`)? attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def ARef_CreateOp : ARef_Op<"create", [HasParent<"::buddy::aref::ProgramOp">]> {
  let summary = "Declare a multi-slot typed logical channel in program scope";
  let results = (outs ARef_Ref:$ref);
  let assemblyFormat = "attr-dict `:` type($ref)";
}

def ARef_DestroyOp : ARef_Op<"destroy", [HasParent<"::buddy::aref::ProgramOp">]> {
  let summary = "Check and retire a channel after all issuer streams complete";
  let arguments = (ins ARef_Ref:$ref);
  let assemblyFormat = "$ref attr-dict `:` type($ref)";
}

def ARef_PutEnterOp : ARef_Op<"put.enter", [
    TypesMatchWith<"slot buffer matches channel element type",
                   "ref", "buffer",
                   "::llvm::cast<::buddy::aref::RefType>($_self).getElementType()">]> {
  let summary = "Wait for an empty slot and acquire an exclusive write lease";
  let arguments = (ins ARef_Ref:$ref, Index:$slot, Index:$generation,
                       Optional<Index>:$readers);
  let results = (outs ARef_WriteLease:$lease, AnyMemRef:$buffer);
  let assemblyFormat = "$ref `[` $slot `]` `gen` $generation "
                       "(`readers` $readers^)? attr-dict `:` type($ref)";
  let hasVerifier = 1;
}

def ARef_PutExitOp : ARef_Op<"put.exit"> {
  let summary = "Register asynchronous publication after all writes complete";
  let arguments = (ins ARef_WriteLease:$lease, Variadic<ARef_Token>:$done);
  let assemblyFormat = "$lease `after` `[` $done `]` attr-dict";
  let hasVerifier = 1;
}

def ARef_ModifyEnterOp : ARef_Op<"modify.enter", [
    TypesMatchWith<"slot buffer matches channel element type",
                   "ref", "buffer",
                   "::llvm::cast<::buddy::aref::RefType>($_self).getElementType()">]> {
  let summary = "Wait for a full single-owner slot and upgrade its generation in place";
  let arguments = (ins ARef_Ref:$ref, Index:$slot, Index:$fromGeneration,
                       Index:$toGeneration, Optional<Index>:$readers);
  let results = (outs ARef_ModifyLease:$lease, AnyMemRef:$buffer);
  let assemblyFormat = "$ref `[` $slot `]` `gen` $fromGeneration `->` $toGeneration "
                       "(`readers` $readers^)? attr-dict `:` type($ref)";
  let hasVerifier = 1;
}

def ARef_ModifyExitOp : ARef_Op<"modify.exit"> {
  let summary = "Register asynchronous publication of an in-place modified generation";
  let arguments = (ins ARef_ModifyLease:$lease, Variadic<ARef_Token>:$done);
  let assemblyFormat = "$lease `after` `[` $done `]` attr-dict";
  let hasVerifier = 1;
}

def ARef_GetEnterOp : ARef_Op<"get.enter", [
    TypesMatchWith<"slot buffer matches channel element type",
                   "ref", "buffer",
                   "::llvm::cast<::buddy::aref::RefType>($_self).getElementType()">]> {
  let summary = "Wait for a published generation and acquire a read lease";
  let arguments = (ins ARef_Ref:$ref, Index:$slot, Index:$generation);
  let results = (outs ARef_ReadLease:$lease, AnyMemRef:$buffer);
  let assemblyFormat = "$ref `[` $slot `]` `gen` $generation attr-dict `:` type($ref)";
  let hasVerifier = 1;
}

def ARef_GetExitOp : ARef_Op<"get.exit"> {
  let summary = "Register asynchronous return of a read lease after reads complete";
  let arguments = (ins ARef_ReadLease:$lease, Variadic<ARef_Token>:$done);
  let assemblyFormat = "$lease `after` `[` $done `]` attr-dict";
  let hasVerifier = 1;
}

def ARef_CopyOp : ARef_Op<"copy", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Enqueue an asynchronous tile transfer in the current issuer FIFO";
  let arguments = (ins AnyMemRef:$source, AnyMemRef:$target,
                       Variadic<ARef_Dependency>:$deps);
  let results = (outs ARef_Token:$done);
  let assemblyFormat = "$source `to` $target (`after` `(` $deps^ `:` type($deps) `)`)? "
                       "attr-dict `:` type($source) `to` type($target)";
  let hasVerifier = 1;
}

def ARef_ExecuteOp : ARef_Op<"execute", [SingleBlock, NoTerminator,
                                         RecursiveMemoryEffects]> {
  let summary = "Enqueue an asynchronous bufferized compute task in the current issuer FIFO";
  let arguments = (ins Variadic<ARef_Dependency>:$deps);
  let results = (outs ARef_Token:$done);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "(`after` `(` $deps^ `:` type($deps) `)`)? attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def ARef_WaitOp : ARef_Op<"wait"> {
  let summary = "Block the current issuer PC until local completion tokens finish";
  let arguments = (ins Variadic<ARef_Token>:$tokens);
  let assemblyFormat = "`[` $tokens `]` attr-dict";
  let hasVerifier = 1;
}

#endif // BUDDY_DIALECT_AREF_TD
