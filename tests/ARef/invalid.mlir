// RUN: buddy-opt %s --split-input-file --aref-verify --verify-diagnostics -o /dev/null

func.func @no_write_completion(%a: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %c = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.with @dma {
      %g = arith.constant 0 : index
      %w, %buf = aref.put.enter %c[%g] gen %g : <1 x memref<4xi8>>
      %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
      // expected-error @+1 {{publication lacks write completion}}
      aref.put.exit %w after[]
    }
    aref.destroy %c : !aref.ref<1 x memref<4xi8>>
  }
  return
}

// -----

func.func @wrong_generation(%a: memref<4xi8>, %b: memref<4xi8>) {
  // expected-error @+1 {{deadlock in ARef in-order simulation}}
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %c = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.with @dma {
      %g0 = arith.constant 0 : index
      %g1 = arith.constant 1 : index
      %w, %buf = aref.put.enter %c[%g0] gen %g0 : <1 x memref<4xi8>>
      %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
      aref.put.exit %w after[%t]
      %r, %rbuf = aref.get.enter %c[%g0] gen %g1 : <1 x memref<4xi8>>
      %x = aref.copy %rbuf to %b after(%r : !aref.lease<read>) : memref<4xi8> to memref<4xi8>
      aref.get.exit %r after[%x]
      aref.wait[%x]
    }
    aref.destroy %c : !aref.ref<1 x memref<4xi8>>
  }
  return
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @overwrite_before_readers_return(%a: memref<4xi8>, %b: memref<4xi8>) {
    // expected-error @+1 {{deadlock in ARef in-order simulation}}
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      %c = aref.create : !aref.ref<1 x memref<4xi8>>
      aref.with @dma {
        %g0 = arith.constant 0 : index
        %g1 = arith.constant 1 : index
        %r2 = arith.constant 2 : index
        %w, %buf = aref.put.enter %c[%g0] gen %g0 readers %r2 : <1 x memref<4xi8>>
        %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
        aref.put.exit %w after[%t]
        %r0, %v0 = aref.get.enter %c[%g0] gen %g0 : <1 x memref<4xi8>>
        %x = aref.copy %v0 to %b after(%r0 : !aref.lease<read>) : memref<4xi8> to memref<4xi8>
        aref.get.exit %r0 after[%x]
        %w2, %buf2 = aref.put.enter %c[%g0] gen %g1 : <1 x memref<4xi8>>
        %t2 = aref.copy %a to %buf2 after(%w2 : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
        aref.put.exit %w2 after[%t2]
        aref.wait[%x, %t2]
      }
      aref.destroy %c : !aref.ref<1 x memref<4xi8>>
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @bad_return(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      %c = aref.create : !aref.ref<1 x memref<4xi8>>
      aref.with @dma {
        %g = arith.constant 0 : index
        %w, %buf = aref.put.enter %c[%g] gen %g : <1 x memref<4xi8>>
        %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
        aref.put.exit %w after[%t]
        %r, %rbuf = aref.get.enter %c[%g] gen %g : <1 x memref<4xi8>>
        %x = aref.copy %rbuf to %b after(%r : !aref.lease<read>) : memref<4xi8> to memref<4xi8>
        // expected-error @+1 {{return lacks last read completion}}
        aref.get.exit %r after[%t]
      }
      aref.destroy %c : !aref.ref<1 x memref<4xi8>>
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @missing_reader(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      // expected-error @+1 {{channel destroyed or exited without complete reader returns}}
      %c = aref.create : !aref.ref<1 x memref<4xi8>>
      aref.with @dma {
        %g = arith.constant 0 : index
        %r2 = arith.constant 2 : index
        %w, %buf = aref.put.enter %c[%g] gen %g readers %r2 : <1 x memref<4xi8>>
        %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
        aref.put.exit %w after[%t]
        %r, %rbuf = aref.get.enter %c[%g] gen %g : <1 x memref<4xi8>>
        %x = aref.copy %rbuf to %b after(%r : !aref.lease<read>) : memref<4xi8> to memref<4xi8>
        aref.get.exit %r after[%x]
        aref.wait[%x]
      }
      aref.destroy %c : !aref.ref<1 x memref<4xi8>>
    }
    return
  }
}

// -----

func.func @expired_lease(%a: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %c = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.with @dma {
      %g = arith.constant 0 : index
      %w, %buf = aref.put.enter %c[%g] gen %g : <1 x memref<4xi8>>
      %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
      aref.put.exit %w after[%t]
      // expected-error @+1 {{task uses an expired ARef lease}}
      %x = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
    }
    aref.destroy %c : !aref.ref<1 x memref<4xi8>>
  }
  return
}

// -----

func.func @no_lease(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %c = aref.create : !aref.ref<1 x memref<4xi8>>
    aref.with @dma {
      %g = arith.constant 0 : index
      %w, %buf = aref.put.enter %c[%g] gen %g : <1 x memref<4xi8>>
      %t = aref.copy %a to %buf after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8>
      aref.put.exit %w after[%t]
      // expected-error @+1 {{tile access without a live ARef lease}}
      %x = aref.copy %buf to %b after(%t : !aref.token) : memref<4xi8> to memref<4xi8>
    }
    aref.destroy %c : !aref.ref<1 x memref<4xi8>>
  }
  return
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @no_wait(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      // expected-error @+1 {{asynchronous effect not awaited at scope exit}}
      aref.with @dma {
        %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
      }
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @escape(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      aref.with @dma {
        %g = arith.constant 0 : index
        %g1 = arith.constant 1 : index
        %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
        %loop = scf.for %k = %g to %g1 step %g1 iter_args(%prev = %t) -> (!aref.token) {
          // expected-error @+1 {{ARef value escapes its defining scope}}
          aref.wait[%t]
          scf.yield %prev : !aref.token
        }
        aref.wait[%loop]
      }
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @cross_stream_escape(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({
      resources = {copy = {num_issuers = 2 : i64, num_units = 2 : i64, latency = 4 : i64}}
    }) {
      aref.with @dma[0] {
        %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
        aref.wait[%t]
      }
      aref.with @dma[1] {
        // expected-error @+1 {{unsupported synchronous operation in ARef stream}}
        scf.execute_region {
          scf.yield
        }
      }
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @cross_stream_token(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({
      resources = {copy = {num_issuers = 2 : i64, num_units = 2 : i64, latency = 4 : i64}}
    }) {
      %c0 = arith.constant 0 : index
      aref.with @dma[0] {
        %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
        aref.wait[%t]
      }
      // expected-error @+1 {{duplicate ARef issuer stream for resource 'copy'[0]}}
      aref.with @dma[0] {
      }
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @broken_backedge(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      aref.with @dma {
        %g = arith.constant 0 : index
        %g1 = arith.constant 1 : index
        %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
        %loop = scf.for %k = %g to %g1 step %g1 iter_args(%prev = %t) -> (!aref.token) {
          %x = aref.copy %b to %a after(%prev : !aref.token) : memref<4xi8> to memref<4xi8>
          aref.wait[%x]
          // expected-error @+1 {{broken ARef completion backedge}}
          scf.yield %prev : !aref.token
        }
        aref.wait[%loop]
      }
    }
    return
  }
}

// -----

func.func @incompatible(%a: memref<4xi8>, %b: memref<8xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @dma {
      // expected-error @+1 {{expects compatible source and destination tiles}}
      %t = aref.copy %a to %b : memref<4xi8> to memref<8xi8>
      aref.wait[%t]
    }
  }
  return
}

// -----

func.func @conflicting_aliases(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @dma {
      %tmp = memref.alloca() : memref<4xi8>
      %t = aref.copy %a to %tmp : memref<4xi8> to memref<4xi8>
      %other = memref.alloca() : memref<4xi8>
      // No guarantee that %a and %b are disjoint.
      // expected-error @+1 {{missing completion dependency on a conflicting tile access}}
      %x = aref.copy %other to %b : memref<4xi8> to memref<4xi8>
      aref.wait[%t, %x]
    }
  }
  return
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @mismatched_view(%src: memref<4xi8>, %dst: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      %ch = aref.create : !aref.ref<1 x memref<8xi8>>
      aref.with @dma {
        %g = arith.constant 0 : index
        %w, %slot = aref.put.enter %ch[%g] gen %g : <1 x memref<8xi8>>
        %first = memref.subview %slot[0] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1]>>
        %t = aref.copy %src to %first after(%w : !aref.lease<write>) : memref<4xi8> to memref<4xi8, strided<[1]>>
        aref.put.exit %w after[%t]
        %r, %rslot = aref.get.enter %ch[%g] gen %g : <1 x memref<8xi8>>
        %second = memref.subview %rslot[4] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1], offset: 4>>
        // expected-error @+1 {{reader uses an unpublished tile view}}
        %u = aref.copy %second to %dst after(%r : !aref.lease<read>) : memref<4xi8, strided<[1], offset: 4>> to memref<4xi8>
        aref.get.exit %r after[%u]
        aref.wait[%u]
      }
      aref.destroy %ch : !aref.ref<1 x memref<8xi8>>
    }
    return
  }
}

// -----

func.func @copy_on_matrix(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {matrix = {latency = 1 : i64}}}) {
    aref.with @rvm {
      // expected-error @+1 {{aref.copy requires a copy-capable stream, got 'matrix'}}
      %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
      aref.wait[%t]
    }
  }
  return
}

// -----

func.func @execute_on_copy(%a: memref<4x4xi32>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @dma {
      %z = arith.constant 0 : i32
      // expected-error @+1 {{aref.execute cannot run on a copy stream}}
      %t = aref.execute {
        linalg.fill ins(%z : i32) outs(%a : memref<4x4xi32>)
      }
      aref.wait[%t]
    }
  }
  return
}

// -----

func.func @matmul_on_vector(%a: memref<4x4xi8>, %b: memref<4x4xi8>, %c: memref<4x4xi32>) {
  aref.program machine({resources = {vector = {latency = 1 : i64}}}) {
    aref.with @rvv {
      // expected-error @+1 {{matrix contraction requires a matrix-capable stream}}
      %t = aref.execute {
        linalg.matmul {cast = #linalg.type_fn<cast_signed>}
          ins(%a, %b : memref<4x4xi8>, memref<4x4xi8>) outs(%c : memref<4x4xi32>)
      }
      aref.wait[%t]
    }
  }
  return
}

// -----

func.func @unknown_engine() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    // expected-error @+1 {{unknown ARef engine '@npu'}}
    aref.with @npu {
    }
  }
  return
}

// -----

func.func @issuer_out_of_bounds() {
  aref.program machine({resources = {copy = {num_issuers = 1 : i64, latency = 4 : i64}}}) {
    // expected-error @+1 {{issuer index 2 out of bounds for resource 'copy'}}
    aref.with @dma[2] {
    }
  }
  return
}

// -----

func.func @legacy_ooo_rejected() {
  // expected-error @+1 {{out-of-order fields are unsupported in in-order ARef: copy.issue_policy}}
  aref.program machine({resources = {copy = {issue_policy = "out_of_order", latency = 4 : i64}}}) {
  }
  return
}

// -----

func.func @hidden_effect(%a: memref<4xi8>) {
  aref.program machine({resources = {vector = {latency = 1 : i64}}}) {
    aref.with @rvv {
      %i = arith.constant 0 : index
      // expected-error @+1 {{unexpected effect in Linalg scalar computation}}
      %t = aref.execute {
        linalg.generic {
          indexing_maps = [affine_map<(i) -> (i)>],
          iterator_types = ["parallel"]
        } outs(%a : memref<4xi8>) {
        ^bb0(%x: i8):
          memref.store %x, %a[%i] : memref<4xi8>
          linalg.yield %x : i8
        }
      }
      aref.wait[%t]
    }
  }
  return
}

// -----

func.func @captured_handle(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}, vector = {latency = 1 : i64}}}) {
    aref.with @rvv {
      %z = arith.constant 0 : i8
      %t = aref.execute {
        linalg.fill ins(%z : i8) outs(%a : memref<4xi8>)
      }
      // expected-error @+1 {{captured ARef handle}}
      %u = aref.execute after(%t : !aref.token) {
        linalg.generic {indexing_maps = [affine_map<(i) -> ()>, affine_map<(i) -> (i)>],
                        iterator_types = ["parallel"]}
          ins(%t : !aref.token) outs(%b : memref<4xi8>) {
        ^bb0(%unused: !aref.token, %v: i8):
          linalg.yield %v : i8
        }
      }
      aref.wait[%u]
    }
  }
  return
}

// -----

// expected-error @+1 {{ARef values cannot cross the function ABI}}
func.func private @escape_tuple(tuple<!aref.lease<read>>)

// -----

func.func @zero_divisor() {
  %zero = arith.constant 0 : index
  // expected-error @+1 {{expected index division by a positive constant}}
  %bad = arith.divui %zero, %zero : index
  return
}

// -----

func.func @poison() {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  // expected-error @+1 {{expected index subtraction without overflow flags}}
  %bad = arith.subi %zero, %one overflow<nuw> : index
  return
}
