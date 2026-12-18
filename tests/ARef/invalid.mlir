// RUN: buddy-opt %s --split-input-file --aref-verify --verify-diagnostics -o /dev/null

func.func @no_write_completion(%a: memref<4xi8>, %b: memref<4xi8>) {
  %g = arith.constant 0 : index
  %c = aref.create readers 1
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  // expected-error @+1 {{publication lacks write completion}}
  %p = aref.put.exit %w after[]
  return
}

// -----

func.func @wrong_generation(%a: memref<4xi8>, %b: memref<4xi8>) {
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %c = aref.create readers 1
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  // expected-error @+1 {{read must depend on the matching published generation}}
  %r = aref.get.enter %c[%g1] after %p
  return
}

// -----

func.func @overwrite(%a: memref<4xi8>) {
  %b = memref.alloca() : memref<4xi8>
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %c = aref.create readers 2
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  %r0 = aref.get.enter %c[%g] after %p
  %r1 = aref.get.enter %c[%g] after %p
  %x = aref.copy %b to %a after(%r0 : !aref.lease) : memref<4xi8> to memref<4xi8>
  aref.get.exit %r0 after[%x]
  // expected-error @+1 {{overwrite before all readers have returned}}
  %next = aref.put.enter %c[%g1]
  return
}

// -----

func.func @bad_return(%a: memref<4xi8>) {
  %b = memref.alloca() : memref<4xi8>
  %g = arith.constant 0 : index
  %c = aref.create readers 1
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  %r = aref.get.enter %c[%g] after %p
  %x = aref.copy %b to %a after(%r : !aref.lease) : memref<4xi8> to memref<4xi8>
  // expected-error @+1 {{return lacks last read completion}}
  aref.get.exit %r after[%p]
  return
}

// -----

func.func @missing_reader(%a: memref<4xi8>) {
  %b = memref.alloca() : memref<4xi8>
  %g = arith.constant 0 : index
  %c = aref.create readers 2
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  %r = aref.get.enter %c[%g] after %p
  %x = aref.copy %b to %a after(%r : !aref.lease) : memref<4xi8> to memref<4xi8>
  aref.get.exit %r after[%x]
  // expected-error @+1 {{channel destroyed without complete reader returns}}
  aref.destroy %c
  return
}

// -----

func.func @expired(%a: memref<4xi8>, %b: memref<4xi8>) {
  %g = arith.constant 0 : index
  %c = aref.create readers 1
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  // expected-error @+1 {{task uses an expired ARef lease}}
  %x = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  return
}

// -----

func.func @no_lease(%a: memref<4xi8>, %b: memref<4xi8>) {
  %g = arith.constant 0 : index
  %c = aref.create readers 1
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %b after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  // expected-error @+1 {{tile access without a live ARef lease}}
  %x = aref.copy %b to %a after(%p : !aref.token) : memref<4xi8> to memref<4xi8>
  return
}

// -----

// expected-error @+1 {{asynchronous effect not awaited at scope exit}}
func.func @no_wait(%a: memref<4xi8>, %b: memref<4xi8>) {
  %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
  return
}

// -----

func.func @escape(%a: memref<4xi8>, %b: memref<4xi8>) {
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
  %loop = scf.for %k = %g to %g1 step %g1 iter_args(%prev = %t) -> (!aref.token) {
    // expected-error @+1 {{ARef value escapes its defining scope}}
    aref.await[%t]
    scf.yield %prev : !aref.token
  }
  return
}

// -----

func.func @broken_backedge(%a: memref<4xi8>, %b: memref<4xi8>) {
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
  %loop = scf.for %k = %g to %g1 step %g1 iter_args(%prev = %t) -> (!aref.token) {
    %x = aref.copy %b to %a after(%prev : !aref.token) : memref<4xi8> to memref<4xi8>
    aref.await[%x]
    // expected-error @+1 {{broken ARef completion backedge}}
    scf.yield %prev : !aref.token
  }
  return
}

// -----

func.func @dealloc_before_loop_done(%a: memref<4xi8>) {
  %tmp = memref.alloc() : memref<4xi8>
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %t = aref.copy %a to %tmp : memref<4xi8> to memref<4xi8>
  %loop = scf.for %k = %g to %g1 step %g1 iter_args(%prev = %t) -> (!aref.token) {
    %x = aref.copy %tmp to %a after(%prev : !aref.token) : memref<4xi8> to memref<4xi8>
    scf.yield %x : !aref.token
  }
  aref.await[%t]
  // expected-error @+1 {{deallocation before completion of asynchronous accesses}}
  memref.dealloc %tmp : memref<4xi8>
  return
}

// -----

func.func @incorrect_stage(%a: memref<4xi8>, %b: memref<4xi8>) attributes {aref.prefetch = 1 : i64} {
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %t = aref.copy %a to %b : memref<4xi8> to memref<4xi8>
  %loop = scf.for %k = %g to %g1 step %g1 iter_args(%prev = %t) -> (!aref.token) {
    // expected-error @+1 {{prefetch depends on a later pipeline stage}}
    %x = aref.copy %a to %b after(%prev : !aref.token) {aref.stage = 0 : i64} : memref<4xi8> to memref<4xi8>
    scf.yield %x : !aref.token
  } {aref.stages = 2 : i64}
  return
}

// -----

func.func @incompatible(%a: memref<4xi8>, %b: memref<8xi8>) {
  // expected-error @+1 {{expects compatible source and destination tiles}}
  %t = aref.copy %a to %b : memref<4xi8> to memref<8xi8>
  return
}

// -----

func.func @conflicting_aliases(%a: memref<4xi8>, %b: memref<4xi8>) {
  %tmp = memref.alloca() : memref<4xi8>
  %t = aref.copy %a to %tmp : memref<4xi8> to memref<4xi8>
  %other = memref.alloca() : memref<4xi8>
  // No guarantee that %a and %b are disjoint.
  // expected-error @+1 {{missing completion dependency on a conflicting tile access}}
  %x = aref.copy %other to %b : memref<4xi8> to memref<4xi8>
  return
}

// -----

func.func @unrelated_return(%a: memref<4xi8>) {
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %tile = memref.alloca() : memref<4xi8>
  %other = memref.alloca() : memref<4xi8>
  %out = memref.alloca() : memref<4xi8>
  %c = aref.create readers 1
  %w = aref.put.enter %c[%g]
  %t = aref.copy %a to %tile after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  %r = aref.get.enter %c[%g] after %p
  %x = aref.copy %tile to %out after(%r : !aref.lease) : memref<4xi8> to memref<4xi8>
  aref.get.exit %r after[%x]
  %next = aref.put.enter %c[%g1]
  // The reserve orders writes made through %next only.
  // expected-error @+1 {{missing completion dependency on a conflicting tile access}}
  %y = aref.copy %other to %out : memref<4xi8> to memref<4xi8>
  return
}

// -----

func.func @hidden_effect(%a: memref<4xi8>) {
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
  return
}

// -----

// Reserving the allocation does not publish its other half.
func.func @mismatched_view(%src: memref<4xi8>, %dst: memref<4xi8>) {
  %g = arith.constant 0 : index
  %slot = memref.alloca() : memref<8xi8>
  %first = memref.subview %slot[0] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1]>>
  %second = memref.subview %slot[4] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1], offset: 4>>
  %ch = aref.create readers 1
  %w = aref.put.enter %ch[%g]
  %t = aref.copy %src to %first after(%w : !aref.lease) : memref<4xi8> to memref<4xi8, strided<[1]>>
  %p = aref.put.exit %w after[%t]
  %r = aref.get.enter %ch[%g] after %p
  // expected-error @+1 {{reader uses an unpublished tile view}}
  %u = aref.copy %second to %dst after(%r : !aref.lease) : memref<4xi8, strided<[1], offset: 4>> to memref<4xi8>
  return
}

// -----

func.func @alias_while_published(%src: memref<4xi8>, %alias: memref<4xi8>) {
  %g = arith.constant 0 : index
  %slot = memref.alloca() : memref<4xi8>
  %ch = aref.create readers 1
  %w = aref.put.enter %ch[%g]
  %t = aref.copy %slot to %src after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  // Ordering a task after publication does not grant write permission.
  // expected-error @+1 {{access may alias a live external ARef tile}}
  %x = aref.copy %slot to %alias after(%p : !aref.token) : memref<4xi8> to memref<4xi8>
  return
}

// -----

func.func @deallocate_subview() {
  %slot = memref.alloc() : memref<8xi8>
  %second = memref.subview %slot[4] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1], offset: 4>>
  // expected-error @+1 {{expected deallocation of a local heap tile}}
  memref.dealloc %second : memref<4xi8, strided<[1], offset: 4>>
  return
}

// -----

func.func @stale_lifetime(%src: memref<4xi8>, %dst: memref<4xi8>) {
  %slot = memref.alloca() : memref<4xi8>
  %g = arith.constant 0 : index
  // expected-error @+1 {{ARef lifetime disagrees with actual read tasks}}
  %c = aref.create readers 1 {aref.first_use = 1 : i64, aref.last_read = 1 : i64}
  %w = aref.put.enter %c[%g]
  %t = aref.copy %src to %slot after(%w : !aref.lease) : memref<4xi8> to memref<4xi8>
  %p = aref.put.exit %w after[%t]
  %r = aref.get.enter %c[%g] after %p
  %u = aref.copy %slot to %dst after(%r : !aref.lease) : memref<4xi8> to memref<4xi8>
  %x = aref.copy %slot to %dst after(%r, %u : !aref.lease, !aref.token) : memref<4xi8> to memref<4xi8>
  aref.get.exit %r after[%x]
  aref.destroy %c
  aref.await[%x]
  return
}

// -----

func.func @nested_init(%src: memref<4xi8>) {
  %g = arith.constant 0 : index
  %g1 = arith.constant 1 : index
  %ub = arith.constant 4 : index
  %buf = memref.alloca() : memref<4xi8>
  %t = aref.copy %src to %buf : memref<4xi8> to memref<4xi8>
  %loop = scf.for %k = %g to %ub step %g1 iter_args(%prev = %t) -> (!aref.token) {
    %x = aref.copy %buf to %src after(%prev : !aref.token) : memref<4xi8> to memref<4xi8>
    aref.await[%x]
    // expected-error @+1 {{missing carried loop initialization dependency}}
    %nested = scf.for %j = %g to %g1 step %g1 iter_args(%last = %prev) -> (!aref.token) {
      scf.yield %last : !aref.token
    }
    scf.yield %nested : !aref.token
  }
  aref.await[%loop]
  return
}

// -----

// expected-error @+1 {{ARef operations require a top-level func.func scope}}
%r = aref.create readers 1

// -----

// expected-error @+1 {{ARef values cannot cross the function ABI}}
func.func private @escape_tuple(tuple<!aref.lease>)

// -----

func.func @view_after_free() {
  %slot = memref.alloc() : memref<8xi8>
  memref.dealloc %slot : memref<8xi8>
  // expected-error @+1 {{access after deallocation}}
  %view = memref.subview %slot[0] [4] [1] : memref<8xi8> to memref<4xi8, strided<[1]>>
  return
}

// -----

// A generic Linalg scalar operand can have an arbitrary type. Capturing the
// token in the payload leaves a dangling value when the task is inlined.
func.func @capture(%a: memref<4xi8>, %b: memref<4xi8>) {
  %dst = memref.alloca() : memref<4xi8>
  %t = aref.copy %a to %dst : memref<4xi8> to memref<4xi8>
  // expected-error @+1 {{captured ARef handle}}
  %u = aref.execute after(%t : !aref.token) {
    linalg.generic {indexing_maps = [affine_map<(i) -> ()>,affine_map<(i)->(i)>],
                    iterator_types = ["parallel"]}
    ins(%t : !aref.token)
    outs(%b : memref<4xi8>) {
    ^bb0(%unused: !aref.token, %v: i8):
      linalg.yield %v : i8
    }
  }
  aref.await[%u]
  return
}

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
