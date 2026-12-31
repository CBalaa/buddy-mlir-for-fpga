// RUN: buddy-opt %s --split-input-file --aref-verify --verify-diagnostics -o /dev/null

func.func @no_write_in_put(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %slot, %wtok = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      // expected-error @+1 {{publication lacks write access in put region}}
      aref.put.exit %c, %wtok [#aref.async_op<dma_load>] : <memref<1x4xi8>>
    }
    aref.with @storer {
      %rslot, %rtok = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %rslot, %b : memref<4xi8> to memref<4xi8>
      aref.get.exit %c, %rtok [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @no_read_in_get(%a: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %slot, %wtok = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %a, %slot : memref<4xi8> to memref<4xi8>
      aref.put.exit %c, %wtok [#aref.async_op<dma_load>] : <memref<1x4xi8>>
    }
    aref.with @storer {
      %rslot, %rtok = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      // expected-error @+1 {{return lacks read access in get region}}
      aref.get.exit %c, %rtok [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @deadlock_get_before_put() {
    // expected-error @+1 {{deadlock in ARef in-order simulation}}
    aref.program machine({resources = {vector = {latency = 4 : i64}}}) {
      %buf = memref.alloc() : memref<1x4xi8>
      %c = aref.create %buf : <memref<1x4xi8>>
      aref.with @rvv {
        %tmp = memref.alloca() : memref<4xi8>
        %rslot, %rtok = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        linalg.generic {
          indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
          iterator_types = ["parallel"]
        } ins(%rslot : memref<4xi8>) outs(%tmp : memref<4xi8>) {
        ^bb0(%x: i8, %y: i8):
          linalg.yield %x : i8
        }
        aref.get.exit %c, %rtok [#aref.async_op<rvv>] : <memref<1x4xi8>>
        %wslot, %wtok = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        %zero = arith.constant 0 : i8
        linalg.fill ins(%zero : i8) outs(%wslot : memref<4xi8>)
        aref.put.exit %c, %wtok [#aref.async_op<rvv>] : <memref<1x4xi8>>
      }
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @overwrite_before_all_consumers_release(%a: memref<4xi8>, %b: memref<4xi8>, %d: memref<4xi8>) {
    // expected-error @+1 {{deadlock in ARef in-order simulation}}
    aref.program machine({
      resources = {copy = {num_units = 2 : i64, num_storers = 2 : i64, latency = 4 : i64}}
    }) {
      %buf0 = memref.alloc() : memref<1x4xi8>
      %buf1 = memref.alloc() : memref<1x4xi8>
      %c0 = aref.create %buf0 : <memref<1x4xi8>>
      %c1 = aref.create %buf1 : <memref<1x4xi8>>
      aref.with @loader[0] {
        %w0, %wt0 = aref.put.enter %c0 : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %a, %w0 : memref<4xi8> to memref<4xi8>
        aref.put.exit %c0, %wt0 [#aref.async_op<dma_load>] : <memref<1x4xi8>>

        // @storer[1] waits on %c1 before releasing %c0.
        %w0_2, %wt0_2 = aref.put.enter %c0 : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %a, %w0_2 : memref<4xi8> to memref<4xi8>
        aref.put.exit %c0, %wt0_2 [#aref.async_op<dma_load>] : <memref<1x4xi8>>

        %w1, %wt1 = aref.put.enter %c1 : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %a, %w1 : memref<4xi8> to memref<4xi8>
        aref.put.exit %c1, %wt1 [#aref.async_op<dma_load>] : <memref<1x4xi8>>
      }
      aref.with @storer[0] {
        %r0, %rt0 = aref.get.enter %c0 : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %r0, %b : memref<4xi8> to memref<4xi8>
        aref.get.exit %c0, %rt0 [#aref.async_op<dma_store>] : <memref<1x4xi8>>
      }
      aref.with @storer[1] {
        %rg1, %rt1 = aref.get.enter %c1 : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %rg1, %d : memref<4xi8> to memref<4xi8>
        aref.get.exit %c1, %rt1 [#aref.async_op<dma_store>] : <memref<1x4xi8>>

        %rg0, %rt0_1 = aref.get.enter %c0 : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %rg0, %d : memref<4xi8> to memref<4xi8>
        aref.get.exit %c0, %rt0_1 [#aref.async_op<dma_store>] : <memref<1x4xi8>>
      }
    }
    return
  }
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @missing_consumer_release(%a: memref<4xi8>, %b: memref<4xi8>) {
    aref.program machine({
      resources = {copy = {num_units = 2 : i64, num_issuers = 2 : i64, latency = 4 : i64}}
    }) {
      %buf = memref.alloc() : memref<2x4xi8>
      // expected-error @+1 {{ARef channel exited without complete consumer releases}}
      %c = aref.create %buf : <memref<2x4xi8>>
      aref.with @loader[0] {
        %w0, %wt0 = aref.put.enter %c : <memref<2x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %a, %w0 : memref<4xi8> to memref<4xi8>
        aref.put.exit %c, %wt0 [#aref.async_op<dma_load>] : <memref<2x4xi8>>
        %w1, %wt1 = aref.put.enter %c : <memref<2x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %a, %w1 : memref<4xi8> to memref<4xi8>
        aref.put.exit %c, %wt1 [#aref.async_op<dma_load>] : <memref<2x4xi8>>
      }
      aref.with @storer {
        %r0, %rt0 = aref.get.enter %c : <memref<2x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %r0, %b : memref<4xi8> to memref<4xi8>
        aref.get.exit %c, %rt0 [#aref.async_op<dma_store>] : <memref<2x4xi8>>
      }
    }
    return
  }
}

// -----

func.func @use_after_exit(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %slot, %wtok = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %a, %slot : memref<4xi8> to memref<4xi8>
      aref.put.exit %c, %wtok [#aref.async_op<dma_load>] : <memref<1x4xi8>>
      // expected-error @+1 {{tile access uses an exited ARef region}}
      memref.copy %a, %slot : memref<4xi8> to memref<4xi8>
    }
    aref.with @storer {
      %rslot, %rtok = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %rslot, %b : memref<4xi8> to memref<4xi8>
      aref.get.exit %c, %rtok [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @direct_backing_access(%a: memref<1x4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      // expected-error @+1 {{direct access to ARef backing storage outside enter/exit}}
      memref.copy %a, %buf : memref<1x4xi8> to memref<1x4xi8>
      %w, %wt = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
    }
    aref.with @storer {
      %r, %rt = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
    }
  }
  return
}

// -----

func.func @write_in_get_region(%a: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %w, %wt = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %a, %w : memref<4xi8> to memref<4xi8>
      aref.put.exit %c, %wt [#aref.async_op<dma_load>] : <memref<1x4xi8>>
    }
    aref.with @storer {
      %r, %rt = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      // expected-error @+1 {{read region cannot overwrite its ARef tile}}
      memref.copy %a, %r : memref<4xi8> to memref<4xi8>
      aref.get.exit %c, %rt [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @unclosed_enter(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({
    resources = {copy = {num_units = 2 : i64, num_issuers = 2 : i64, latency = 4 : i64}}
  }) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    // expected-error @+1 {{unclosed ARef enter region at stream exit}}
    aref.with @loader[0] {
      %w, %wt = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %a, %w : memref<4xi8> to memref<4xi8>
    }
    aref.with @storer {
      %r, %rt = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %r, %b : memref<4xi8> to memref<4xi8>
      aref.get.exit %c, %rt [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @unbalanced_loop_enter(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({
    resources = {copy = {num_units = 2 : i64, num_issuers = 2 : i64, latency = 4 : i64}}
  }) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader[0] {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      // expected-error @+1 {{unbalanced ARef enter/exit across loop}}
      scf.for %i = %c0 to %c1 step %c1 {
        %w, %wt = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
        memref.copy %a, %w : memref<4xi8> to memref<4xi8>
      }
    }
    aref.with @storer {
      %r, %rt = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %r, %b : memref<4xi8> to memref<4xi8>
      aref.get.exit %c, %rt [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @duplicate_issuer() {
  aref.program machine({
    resources = {copy = {num_issuers = 2 : i64, num_units = 2 : i64, latency = 4 : i64}}
  }) {
    aref.with @loader[0] {
    }
    // expected-error @+1 {{duplicate ARef issuer stream for resource 'copy'[0]}}
    aref.with @loader[0] {
    }
  }
  return
}

// -----

func.func @writeback_on_loader(%dst: memref<8xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @loader {
      %src = memref.alloca() : memref<4xi8>
      %view = memref.subview %dst[4] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1], offset: 4>>
      // expected-error @+1 {{DMA writeback to DDR requires @storer}}
      memref.copy %src, %view : memref<4xi8> to memref<4xi8, strided<[1], offset: 4>>
    }
  }
  return
}

// -----

func.func @writeback_on_copy_alias(%dst: memref<4xi8>) {
  aref.program machine({engines = {alias = "copy"}, resources = {copy = {latency = 4 : i64}}}) {
    aref.with @alias {
      %src = memref.alloca() : memref<4xi8>
      // expected-error @+1 {{DMA writeback to DDR requires @storer}}
      memref.copy %src, %dst : memref<4xi8> to memref<4xi8>
    }
  }
  return
}

// -----

func.func @load_on_storer(%src: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @storer {
      %dst = memref.alloca() : memref<4xi8>
      // expected-error @+1 {{@storer only supports SPM-to-DDR copies}}
      memref.copy %src, %dst : memref<4xi8> to memref<4xi8>
    }
  }
  return
}

// -----

func.func @store_arrival_on_loader() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) : <1>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{#aref.async_op<dma_store> requires @storer}}
      aref.arrive_barrier %bar[%zero] [#aref.async_op<dma_store>] : <1>
    }
  }
  return
}

// -----

func.func @load_arrival_on_storer() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) : <1>
    aref.with @storer {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{#aref.async_op<dma_load> requires a loader stream}}
      aref.arrive_barrier %bar[%zero] [#aref.async_op<dma_load>] : <1>
    }
  }
  return
}

// -----

func.func @unsupported_region_op() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @loader {
      // expected-error @+1 {{unsupported operation in ARef stream}}
      scf.execute_region {
        scf.yield
      }
    }
  }
  return
}

// -----

func.func @wrong_async_op_for_stream(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %c = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %w, %wt = aref.put.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %a, %w : memref<4xi8> to memref<4xi8>
      // expected-error @+1 {{#aref.async_op<rvm_mma> requires a matrix stream, got 'copy'}}
      aref.put.exit %c, %wt [#aref.async_op<rvm_mma>] : <memref<1x4xi8>>
    }
    aref.with @storer {
      %r, %rt = aref.get.enter %c : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %r, %b : memref<4xi8> to memref<4xi8>
      aref.get.exit %c, %rt [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @conflicting_aliases(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @loader {
      %tmp = memref.alloca() : memref<4xi8>
      memref.copy %a, %tmp : memref<4xi8> to memref<4xi8>
    }
    aref.with @storer {
      %other = memref.alloca() : memref<4xi8>
      // No guarantee that %a and %b are disjoint.
      // expected-error @+1 {{missing completion dependency on a conflicting tile access}}
      memref.copy %other, %b : memref<4xi8> to memref<4xi8>
    }
  }
  return
}

// -----

module attributes {contract.abi = {args_disjoint = true}} {
  func.func @mismatched_view(%src: memref<4xi8>, %dst: memref<4xi8>) {
    aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
      %buf = memref.alloc() : memref<1x8xi8>
      %ch = aref.create %buf : <memref<1x8xi8>>
      aref.with @loader {
        %slot, %wt = aref.put.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        %first = memref.subview %slot[0] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1]>>
        memref.copy %src, %first : memref<4xi8> to memref<4xi8, strided<[1]>>
        aref.put.exit %ch, %wt [#aref.async_op<dma_load>] : <memref<1x8xi8>>
      }
      aref.with @storer {
        %rslot, %rt = aref.get.enter %ch : <memref<1x8xi8>> -> memref<8xi8>, !aref.token
        %second = memref.subview %rslot[4] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1], offset: 4>>
        // expected-error @+1 {{reader uses an unpublished tile view}}
        memref.copy %second, %dst : memref<4xi8, strided<[1], offset: 4>> to memref<4xi8>
        aref.get.exit %ch, %rt [#aref.async_op<dma_store>] : <memref<1x8xi8>>
      }
    }
    return
  }
}

// -----

func.func @copy_on_matrix(%a: memref<4xi8>, %b: memref<4xi8>) {
  aref.program machine({resources = {matrix = {latency = 1 : i64}}}) {
    aref.with @rvm {
      // expected-error @+1 {{memref.copy requires a copy-capable stream, got 'matrix'}}
      memref.copy %a, %b : memref<4xi8> to memref<4xi8>
    }
  }
  return
}

// -----

func.func @linalg_on_copy(%a: memref<4x4xi32>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    aref.with @loader {
      %z = arith.constant 0 : i32
      // expected-error @+1 {{Linalg compute cannot run on a copy stream}}
      linalg.fill ins(%z : i32) outs(%a : memref<4x4xi32>)
    }
  }
  return
}

// -----

func.func @matmul_on_vector(%a: memref<4x4xi8>, %b: memref<4x4xi8>, %c: memref<4x4xi32>) {
  aref.program machine({resources = {vector = {latency = 1 : i64}}}) {
    aref.with @rvv {
      // expected-error @+1 {{matrix contraction requires a matrix-capable stream}}
      linalg.matmul {cast = #linalg.type_fn<cast_signed>}
        ins(%a, %b : memref<4x4xi8>, memref<4x4xi8>) outs(%c : memref<4x4xi32>)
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
    aref.with @loader[2] {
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
      // expected-error @+1 {{unexpected side effect or captured ARef handle in Linalg body}}
      linalg.generic {
        indexing_maps = [affine_map<(i) -> (i)>],
        iterator_types = ["parallel"]
      } outs(%a : memref<4xi8>) {
      ^bb0(%x: i8):
        memref.store %x, %a[%i] : memref<4xi8>
        linalg.yield %x : i8
      }
    }
  }
  return
}

// -----

// expected-error @+1 {{ARef values cannot cross the function ABI}}
func.func private @escape_tuple(tuple<!aref.token>)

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

// -----

func.func @store_wait_on_vector(%src: memref<4xi8>, %dst: memref<4xi8>) {
  aref.program machine({resources = {copy = {latency = 4 : i64}, vector = {latency = 1 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %out = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %slot, %token = aref.put.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %src, %slot : memref<4xi8> to memref<4xi8>
      aref.put.exit %out, %token [#aref.async_op<dma_load>] : <memref<1x4xi8>>
    }
    aref.with @rvv {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a loader or matrix stream}}
      aref.wait_store %out, %zero : <memref<1x4xi8>>
    }
    aref.with @storer {
      %slot, %token = aref.get.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %slot, %dst : memref<4xi8> to memref<4xi8>
      aref.get.exit %out, %token [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @store_wait_without_storer() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %out = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a final output channel with one @storer consumer}}
      aref.wait_store %out, %zero : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @store_wait_multiple_storers(%src: memref<4xi8>, %dst0: memref<4xi8>, %dst1: memref<4xi8>) {
  aref.program machine({resources = {copy = {num_storers = 2 : i64, latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %out = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %slot, %token = aref.put.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %src, %slot : memref<4xi8> to memref<4xi8>
      aref.put.exit %out, %token [#aref.async_op<dma_load>] : <memref<1x4xi8>>
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a final output channel with one @storer consumer}}
      aref.wait_store %out, %zero : <memref<1x4xi8>>
    }
    aref.with @storer[0] {
      %slot, %token = aref.get.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %slot, %dst0 : memref<4xi8> to memref<4xi8>
      aref.get.exit %out, %token [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
    aref.with @storer[1] {
      %slot, %token = aref.get.enter %out : <memref<1x4xi8>> -> memref<4xi8>, !aref.token
      memref.copy %slot, %dst1 : memref<4xi8> to memref<4xi8>
      aref.get.exit %out, %token [#aref.async_op<dma_store>] : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @store_wait_negative_generation() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %out = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %negative = arith.constant -1 : index
      // expected-error @+1 {{expected nonnegative output generation}}
      aref.wait_store %out, %negative : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @store_wait_zero_window() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %out = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{expected positive output window}}
      aref.wait_store %out, %zero window(0) : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @store_wait_negative_window() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %buf = memref.alloc() : memref<1x4xi8>
    %out = aref.create %buf : <memref<1x4xi8>>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{expected positive output window}}
      aref.wait_store %out, %zero window(-1) : <memref<1x4xi8>>
    }
  }
  return
}

// -----

func.func @store_wait_parity_barrier() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "empty"} : <1>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a store-completion barrier with count(1) and initial sequence -1}}
      aref.wait_store_barrier %bar[%zero], %zero : <1>
    }
  }
  return
}

// -----

func.func @store_wait_negative_sequence() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
    aref.with @loader {
      %zero = arith.constant 0 : index
      %negative = arith.constant -1 : index
      // expected-error @+1 {{expected nonnegative store-completion sequence}}
      aref.wait_store_barrier %bar[%zero], %negative : <1>
    }
  }
  return
}

// -----

func.func @store_wait_stage_bounds() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <2>
    aref.with @loader {
      %zero = arith.constant 0 : index
      %two = arith.constant 2 : index
      // expected-error @+1 {{store-completion stage is out of bounds}}
      aref.wait_store_barrier %bar[%two], %zero : <2>
    }
  }
  return
}

// -----

func.func @store_arrival_stage_bounds() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
    aref.with @storer {
      %negative = arith.constant -1 : index
      // expected-error @+1 {{store-completion stage is out of bounds}}
      aref.arrive_store_barrier %bar[%negative] [#aref.async_op<dma_store>] : <1>
    }
  }
  return
}

// -----

func.func @lowered_store_wait_on_vector() {
  aref.program machine({resources = {copy = {latency = 4 : i64}, vector = {latency = 1 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
    aref.with @rvv {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a loader or matrix stream}}
      aref.wait_store_barrier %bar[%zero], %zero : <1>
    }
  }
  return
}

// -----

func.func @store_completion_wrong_initial_sequence() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = 0 : i64} : <1>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a store-completion barrier with count(1) and initial sequence -1}}
      aref.wait_store_barrier %bar[%zero], %zero : <1>
    }
  }
  return
}

// -----

func.func @store_completion_wrong_count() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(2) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{requires a store-completion barrier with count(1) and initial sequence -1}}
      aref.wait_store_barrier %bar[%zero], %zero : <1>
    }
  }
  return
}

// -----

func.func @store_sequence_arrival_on_loader() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
    aref.with @loader {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{#aref.async_op<dma_store> requires @storer}}
      aref.arrive_store_barrier %bar[%zero] [#aref.async_op<dma_store>] : <1>
    }
  }
  return
}

// -----

func.func @store_sequence_arrival_with_load() {
  aref.program machine({resources = {copy = {latency = 4 : i64}}}) {
    %bar = aref.init_barrier count(1) {aref.barrier_role = "store_completion", aref.initial_sequence = -1 : i64} : <1>
    aref.with @storer {
      %zero = arith.constant 0 : index
      // expected-error @+1 {{expected only DMA store completions}}
      aref.arrive_store_barrier %bar[%zero] [#aref.async_op<dma_load>] : <1>
    }
  }
  return
}
