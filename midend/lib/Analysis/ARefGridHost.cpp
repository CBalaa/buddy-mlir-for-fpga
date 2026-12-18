//===- ARefGridHost.cpp - Execute the original Contract launch on a host --===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARefGemmInternal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

namespace buddy::aref {

// The launch verifier has checked the finite grid, entry ABI and all views.
// Execute each program's actual branch and reduction, so the host comparison
// can detect mistakes in reconstructing a whole-matrix GEMM from the grid.
void wrapGridForHost(func::FuncOp fn, const GemmSpec &spec) {
  OpBuilder b(fn);
  Location loc = fn.getLoc();
  Block &program = fn.front();
  auto grid = fn->getAttrOfType<DenseI32ArrayAttr>("contract.grid");

  // Each program and each reduction step owns its private allocations.
  // Some frontends rely on implicit reclamation at the end of the scope.
  fn.walk([&](memref::AllocOp alloc) {
    if (llvm::none_of(alloc->getUsers(), [](Operation *user) {
          return isa<memref::DeallocOp>(user);
        })) {
      b.setInsertionPoint(alloc->getBlock()->getTerminator());
      memref::DeallocOp::create(b, alloc.getLoc(), alloc);
    }
  });

  auto inputs = gridTypes(b, spec);
  Block *entry = b.createBlock(&program, inputs, {loc, loc, loc});
  for (auto [arg, ranked] :
       llvm::zip(program.getArguments().take_front(3), entry->getArguments())) {
    Value unranked = memref::CastOp::create(b, loc, arg.getType(), ranked);
    arg.replaceAllUsesWith(unranked);
  }

  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  Value lengths[3], ids[3];
  for (unsigned axis = 0; axis < 3; ++axis)
    lengths[axis] = arith::ConstantIndexOp::create(b, loc, grid[axis]);
  func::ReturnOp::create(b, loc);
  b.setInsertionPoint(entry->getTerminator());
  for (unsigned axis = 0; axis < 3; ++axis) {
    if (grid[axis] == 1) {
      ids[axis] = zero;
      continue;
    }
    auto loop = scf::ForOp::create(b, loc, zero, lengths[axis], one);
    ids[axis] = loop.getInductionVar();
    b.setInsertionPoint(loop.getBody()->getTerminator());
  }

  for (BlockArgument arg : program.getArguments().drop_front(3)) {
    auto info = fn.getArgAttrOfType<DictionaryAttr>(arg.getArgNumber(),
                                                    "contract.program");
    int64_t axis = info.getAs<IntegerAttr>("axis").getInt();
    Value value = info.getAs<StringAttr>("role").getValue() == "program_id"
                      ? ids[axis]
                      : lengths[axis];
    if (!arg.getType().isIndex())
      value = arith::IndexCastOp::create(b, loc, arg.getType(), value);
    arg.replaceAllUsesWith(value);
  }
  program.getTerminator()->erase();
  b.getInsertionBlock()->getOperations().splice(b.getInsertionPoint(),
                                                program.getOperations());
  program.erase();
  fn.setFunctionType(b.getFunctionType(inputs, {}));
  fn.removeArgAttrsAttr();
  // Original scope and value IDs are specific to one grid invocation.
  fn.walk([](Operation *op) {
    for (NamedAttribute attr : op->getDiscardableAttrDictionary())
      if (attr.getName().strref().starts_with("contract."))
        op->removeAttr(attr.getName());
  });
}

} // namespace buddy::aref
