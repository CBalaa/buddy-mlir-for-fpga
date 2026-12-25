// RUN: buddy-opt %s --split-input-file --aref-verify --verify-diagnostics -o /dev/null

// Valid multi-issuer Triton-style ARef program: @dma[0] produces and @dma[1]
// consumes while an independent transfer runs without artificial dependencies.
module attributes {contract.abi = {args_disjoint = true}} {
  func.func @multi_issuer_lifecycle(%src: memref<8xi8>, %dst0: memref<8xi8>, %dst1: memref<8xi8>) {
    aref.program machine({
      name = "dual-copy",
      engines = {dma = "copy"},
      resources = {
        copy = {num_units = 2 : i64, num_issuers = 2 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 8 : i64, rate = 0 : i64}
      }
    }) {
      %buf = memref.alloc() : memref<1x8xi8>
      %ch = aref.create %buf : <memref<1x8xi8>>
      aref.with @dma[0] {
        %wbuf, %wtok = aref.put.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %src, %wbuf : memref<8xi8> to memref<8xi8>
        aref.put.exit %ch, %wtok [#aref.async_op<dma_load>] : <memref<1x8xi8>>
      }
      aref.with @dma[1] {
        %rbuf, %rtok = aref.get.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        memref.copy %rbuf, %dst0 : memref<8xi8> to memref<8xi8>
        aref.get.exit %ch, %rtok [#aref.async_op<dma_store>] : <memref<1x8xi8>>
        memref.copy %src, %dst1 : memref<8xi8> to memref<8xi8>
      }
    }
    return
  }
}

// -----

func.func @unconsumed_channel(%src: memref<4xi8>) {
  aref.program machine({
    resources = {copy = {num_units = 1 : i64, num_issuers = 1 : i64, latency = 4 : i64, rate = 32 : i64}}
  }) {
    %buf = memref.alloc() : memref<1x4xi8>
    // expected-error @+1 {{ARef channel must have both producer put and consumer get regions}}
    %ch = aref.create %buf : <memref<1x4xi8>>
    aref.with @dma {
      %wbuf, %wtok = aref.put.enter %ch : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %src, %wbuf : memref<4xi8> to memref<4xi8>
      aref.put.exit %ch, %wtok [#aref.async_op<dma_load>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @shared_backing_buffer() {
  aref.program machine({
    resources = {copy = {num_units = 1 : i64, num_issuers = 1 : i64, latency = 4 : i64, rate = 32 : i64}}
  }) {
    %buf = memref.alloc() : memref<1x4xi8>
    %ch0 = aref.create %buf : <memref<1x4xi8>>
    // expected-error @+1 {{backing multi-buffer cannot be shared across multiple aref.create operations}}
    %ch1 = aref.create %buf : <memref<1x4xi8>>
  }
  return
}

// -----

func.func @create_after_stream(%src: memref<4xi8>) {
  aref.program machine({
    resources = {copy = {num_units = 1 : i64, num_issuers = 1 : i64, latency = 4 : i64, rate = 32 : i64}}
  }) {
    %buf = memref.alloc() : memref<1x4xi8>
    aref.with @dma {
      %tmp = memref.alloca() : memref<4xi8>
      memref.copy %src, %tmp : memref<4xi8> to memref<4xi8>
    }
    // expected-error @+1 {{ARef channels and barriers must be declared before 'aref.with' streams}}
    %ch = aref.create %buf : <memref<1x4xi8>>
  }
  return
}
