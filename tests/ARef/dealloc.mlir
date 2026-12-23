// RUN: buddy-opt %s --split-input-file --aref-verify --verify-diagnostics -o /dev/null

// Valid multi-issuer strict in-order program: @dma[0] blocks on aref.wait while
// @dma[1] proceeds independently, and all channels are destroyed at program exit.
module attributes {contract.abi = {args_disjoint = true}} {
  func.func @multi_issuer_lifecycle(%src: memref<8xi8>, %dst0: memref<8xi8>, %dst1: memref<8xi8>) {
    aref.program machine({
      name = "dual-copy",
      engines = {dma = "copy"},
      resources = {
        copy = {num_units = 2 : i64, num_issuers = 2 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 8 : i64, rate = 0 : i64}
      }
    }) {
      %ch = aref.create : !aref.ref<1 x memref<8xi8>>
      aref.with @dma[0] {
        %c0 = arith.constant 0 : index
        %w, %buf = aref.put.enter %ch[%c0] gen %c0 : <1 x memref<8xi8>>
        %t0 = aref.copy %src to %buf after(%w : !aref.lease<write>) : memref<8xi8> to memref<8xi8>
        aref.wait[%t0]
        aref.put.exit %w after[%t0]
        %r, %rbuf = aref.get.enter %ch[%c0] gen %c0 : <1 x memref<8xi8>>
        %t1 = aref.copy %rbuf to %dst0 after(%r : !aref.lease<read>) : memref<8xi8> to memref<8xi8>
        aref.get.exit %r after[%t1]
        aref.wait[%t1]
      }
      aref.with @dma[1] {
        %t2 = aref.copy %src to %dst1 : memref<8xi8> to memref<8xi8>
        aref.wait[%t2]
      }
      aref.destroy %ch : !aref.ref<1 x memref<8xi8>>
    }
    return
  }
}

// -----

func.func @missing_destroy(%src: memref<4xi8>) {
  // expected-error @+1 {{live channel or lease at scope exit}}
  aref.program machine({
    resources = {copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}}
  }) {
    %ch = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.with @dma {
      %tmp = memref.alloca() : memref<4xi8>
      %x = aref.copy %src to %tmp : memref<4xi8> to memref<4xi8>
      aref.wait[%x]
    }
  }
  return
}

// -----

func.func @double_destroy() {
  aref.program machine({
    resources = {copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}}
  }) {
    %ch = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.destroy %ch : !aref.ref<1 x memref<4xi8>>
    // expected-error @+1 {{destroy of unknown or already destroyed ARef channel}}
    aref.destroy %ch : !aref.ref<1 x memref<4xi8>>
  }
  return
}

// -----

func.func @stream_after_destroy(%src: memref<4xi8>) {
  aref.program machine({
    resources = {copy = {num_units = 1 : i64, num_issuers = 1 : i64, queue_depth = 8 : i64, max_inflight = 12 : i64, issue_width = 1 : i64, initiation_interval = 1 : i64, latency = 4 : i64, rate = 32 : i64}}
  }) {
    %ch = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.destroy %ch : !aref.ref<1 x memref<4xi8>>
    // expected-error @+1 {{issuer streams must precede channel destroy operations}}
    aref.with @dma {
      %tmp = memref.alloca() : memref<4xi8>
      %x = aref.copy %src to %tmp : memref<4xi8> to memref<4xi8>
      aref.wait[%x]
    }
  }
  return
}
