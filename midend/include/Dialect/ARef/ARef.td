//===- ARef.td - Logical asynchronous references --------------*- tablegen -*-===//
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
  let summary = "Logical channels for asynchronous tile producers and consumers";
  let useDefaultTypePrinterParser = 1;
}
class ARef_Type<string name, string spelling> : TypeDef<ARef_Dialect, name> {
  let mnemonic = spelling;
}
def ARef_Ref : ARef_Type<"Ref", "ref">;
def ARef_Lease : ARef_Type<"Lease", "lease">;
def ARef_Token : ARef_Type<"Token", "token">;
def ARef_Dependency : AnyTypeOf<[ARef_Lease, ARef_Token]>;

class ARef_Op<string name, list<Trait> traits = []> :
    Op<ARef_Dialect, name, traits>;

// Channel operations are effectful. A scalar wait, for example, must not
// disappear just because it returns no SSA results.
def ARef_CreateOp : ARef_Op<"create"> {
  let summary = "Create a logical channel with a fixed reader count per version";
  let arguments = (ins I64Attr:$readers);
  let results = (outs ARef_Ref:$ref);
  let assemblyFormat = "`readers` $readers attr-dict";
}
def ARef_DestroyOp : ARef_Op<"destroy"> {
  let summary = "Retire a channel after all borrowed generations are returned";
  let arguments = (ins ARef_Ref:$ref);
  let assemblyFormat = "$ref attr-dict";
}
def ARef_PutEnterOp : ARef_Op<"put.enter"> {
  let summary = "Reserve one logical version for an exclusive writer";
  let arguments = (ins ARef_Ref:$ref, Index:$generation);
  let results = (outs ARef_Lease:$lease);
  let assemblyFormat = "$ref `[` $generation `]` attr-dict";
}
def ARef_PutExitOp : ARef_Op<"put.exit"> {
  let summary = "Publish the channel after completion of all writes";
  let arguments = (ins ARef_Lease:$lease, Variadic<ARef_Token>:$done);
  let results = (outs ARef_Token:$ready);
  let assemblyFormat = "$lease `after` `[` $done `]` attr-dict";
}
def ARef_GetEnterOp : ARef_Op<"get.enter"> {
  let summary = "Read a published version, depending on its readiness token";
  let arguments = (ins ARef_Ref:$ref, Index:$generation, ARef_Token:$ready);
  let results = (outs ARef_Lease:$lease);
  let assemblyFormat = "$ref `[` $generation `]` `after` $ready attr-dict";
}
def ARef_GetExitOp : ARef_Op<"get.exit"> {
  let summary = "Return a read lease after all asynchronous reads complete";
  let arguments = (ins ARef_Lease:$lease, Variadic<ARef_Token>:$done);
  let assemblyFormat = "$lease `after` `[` $done `]` attr-dict";
}
def ARef_CopyOp : ARef_Op<"copy", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Copy a tile after acquiring leases and completing dependencies";
  let arguments = (ins AnyMemRef:$source, AnyMemRef:$target,
                       Variadic<ARef_Dependency>:$deps);
  let results = (outs ARef_Token:$done);
  let assemblyFormat = "$source `to` $target (`after` `(` $deps^ `:` type($deps) `)`)? attr-dict `:` "
      " type($source) `to` type($target)";
  let hasVerifier = 1;
}
def ARef_ExecuteOp : ARef_Op<"execute", [SingleBlock, NoTerminator,
                                       RecursiveMemoryEffects]> {
  let summary = "Execute a bufferized Linalg operation after all dependencies";
  let arguments = (ins Variadic<ARef_Dependency>:$deps);
  let results = (outs ARef_Token:$done);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "(`after` `(` $deps^ `:` type($deps) `)`)? attr-dict-with-keyword $body";
  let hasVerifier = 1;
}
def ARef_AwaitOp : ARef_Op<"await"> {
  let summary = "Wait for completion before synchronous use or return";
  let arguments = (ins Variadic<ARef_Token>:$tokens);
  let assemblyFormat = "`[` $tokens `]` attr-dict";
}
def ARef_DeallocOp : ARef_Op<"dealloc"> {
  let summary = "Retire local storage on completion without blocking submission";
  let description = [{
    Register a deferred release for a local memref.alloc. The dependencies
    must cover all outstanding accesses through the allocation and its views.
    No later use is allowed. Registering the release does not await the tokens.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemFreeAt<0, FullEffect>]>:$memref,
                       Variadic<ARef_Token>:$done);
  let assemblyFormat = "$memref `after` `[` $done `]` attr-dict `:` type($memref)";
  let hasVerifier = 1;
}
#endif
