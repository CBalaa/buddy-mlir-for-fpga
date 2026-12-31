// RUN: buddy-opt %s --split-input-file --verify-diagnostics -o /dev/null

// Removed store-window operations must be regenerated as ordinary channel
// lifetimes. Reject old IR explicitly instead of silently dropping its waits.

func.func @removed_wait_store() {
  // expected-error @+1 {{unregistered operation 'aref.wait_store'}}
  "aref.wait_store"() : () -> ()
  return
}

// -----

func.func @removed_wait_store_barrier() {
  // expected-error @+1 {{unregistered operation 'aref.wait_store_barrier'}}
  "aref.wait_store_barrier"() : () -> ()
  return
}

// -----

func.func @removed_arrive_store_barrier() {
  // expected-error @+1 {{unregistered operation 'aref.arrive_store_barrier'}}
  "aref.arrive_store_barrier"() : () -> ()
  return
}
