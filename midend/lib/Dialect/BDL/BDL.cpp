//===- BDL.cpp - BDL dialect and issue stream serialization ---------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "BDL/BDLPlan.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace buddy::bdl;

#include "BDL/BDLDialect.cpp.inc"

#define GET_OP_CLASSES
#include "BDL/BDL.h.inc"
#define GET_OP_CLASSES
#include "BDL/BDL.cpp.inc"

void BDLDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "BDL/BDL.cpp.inc"
      >();
}

namespace {
// Both serializations use the same closed schema. In particular an extra DMA
// event role, or a missing zero-valued register number, must be rejected.
struct Writer {
  Builder b;
  NamedAttrList fields;

  explicit Writer(MLIRContext *ctx) : b(ctx) {}
  void operator()(StringRef key, int64_t v) {
    fields.set(key, b.getI64IntegerAttr(v));
  }
  void operator()(StringRef key, bool v) { fields.set(key, b.getBoolAttr(v)); }
  void operator()(StringRef key, const std::string &v) {
    fields.set(key, b.getStringAttr(v));
  }
  DictionaryAttr dict() { return fields.getDictionary(b.getContext()); }
};

struct Reader {
  DictionaryAttr dict;
  unsigned consumed = 0;
  void operator()(StringRef key, int64_t &v) {
    if (auto a = dict.getAs<IntegerAttr>(key);
        a && a.getType().isSignlessInteger(64)) {
      ++consumed;
      v = a.getInt();
    } else {
      bad = true;
    }
  }
  void operator()(StringRef key, bool &v) {
    if (auto a = dict.getAs<BoolAttr>(key)) {
      ++consumed;
      v = a.getValue();
    } else {
      bad = true;
    }
  }
  void operator()(StringRef key, std::string &v) {
    if (auto a = dict.getAs<StringAttr>(key)) {
      ++consumed;
      v = a.str();
    } else {
      bad = true;
    }
  }
  bool bad = false;
  bool valid() const { return !bad && consumed == dict.size(); }
};

template <typename IO, typename P> void config(IO &io, P &p) {
  io("m", p.m);
  io("n", p.n);
  io("k", p.k);
  io("tm", p.tm);
  io("tn", p.tn);
  io("tk", p.tk);
  io("depth", p.depth);
  io("groups", p.groups);
  io("nk", p.nk);
  io("init", p.init);
  io("inplace", p.inplace);
  io("relu", p.relu);
  io("resident", p.resident);
  io("mode", p.mode);
  io("banks", p.banks);
  if constexpr (std::is_same_v<IO, Reader>) {
    if (io.dict.get("gemm_schedule"))
      io("gemm_schedule", p.gemmSchedule);
  } else if (p.gemmSchedule != "legacy") {
    io("gemm_schedule", p.gemmSchedule);
  }
  if constexpr (std::is_same_v<IO, Reader>) {
    if (io.dict.get("k_order"))
      io("k_order", p.kOrder);
  } else if (p.kOrder != "forward") {
    io("k_order", p.kOrder);
  }
  if constexpr (std::is_same_v<IO, Reader>) {
    if (io.dict.get("hoist_zero_slice"))
      io("hoist_zero_slice", p.hoistZeroSlice);
  } else if (p.hoistZeroSlice)
    io("hoist_zero_slice", p.hoistZeroSlice);
  bool v2;
  if constexpr (std::is_same_v<IO, Reader>)
    v2 = bool(io.dict.get("pipeline"));
  else
    v2 = !p.pipeline.empty();
  if (v2) {
    io("pipeline", p.pipeline);
    io("order", p.order);
    io("b_first", p.bFirst);
    io("inputs_first", p.inputsFirst);
    io("retire_at", p.retireAt);
    if constexpr (std::is_same_v<IO, Reader>) {
      if (io.dict.get("event_consumer"))
        io("event_consumer", p.eventConsumer);
      if (io.dict.get("panel_pipeline"))
        io("panel_pipeline", p.panelPipeline);
      if (io.dict.get("reuse_b_registers"))
        io("reuse_b_registers", p.reuseBRegisters);
      if (io.dict.get("join_c_product"))
        io("join_c_product", p.joinCProduct);
      if (io.dict.get("defer_drain"))
        io("defer_drain", p.deferDrain);
    } else {
      if (p.eventConsumer != "rvm")
        io("event_consumer", p.eventConsumer);
      if (p.panelPipeline != "off")
        io("panel_pipeline", p.panelPipeline);
      if (p.reuseBRegisters)
        io("reuse_b_registers", p.reuseBRegisters);
      if (p.joinCProduct)
        io("join_c_product", p.joinCProduct);
      if (p.deferDrain)
        io("defer_drain", p.deferDrain);
    }
    bool independent;
    if constexpr (std::is_same_v<IO, Reader>)
      independent = bool(io.dict.get("drain_at"));
    else
      independent = p.independent();
    if (independent) {
      io("drain_at", p.drainAt);
      io("prefetch_at", p.prefetchAt);
      io("writeback_at", p.writebackAt);
      io("writeback_wait_at", p.writebackWaitAt);
      io("input_stages", p.inputStages);
      io("acc_groups", p.accGroups);
      io("interleave_cd", p.interleaveCD);
      io("input_events", p.inputEvents);
      // Omit opt-in features for backward-compatible plan round trips.
      auto optional = [&](StringRef key, auto &value) {
        if constexpr (std::is_same_v<IO, Reader>) {
          if (io.dict.get(key))
            io(key, value);
        } else if (value) {
          io(key, value);
        }
      };
      optional("last_use", p.lastUse);
      optional("retain_b", p.retainB);
      optional("acc_handoff", p.accHandoff);
      if constexpr (std::is_same_v<IO, Reader>) {
        if (io.dict.get("handoff_steps"))
          io("handoff_steps", p.handoffSteps);
      } else if (p.handoffSteps != 1) {
        io("handoff_steps", p.handoffSteps);
      }
      optional("pin_first_a", p.pinFirstA);
      optional("direct_cd", p.directCD);
      if constexpr (std::is_same_v<IO, Reader>)
        io.bad |= p.handoffSteps != 1 &&
                  (p.handoffSteps != 2 || !supportsTwoStepHandoff(p));
    }
    if constexpr (std::is_same_v<IO, Reader>)
      io.bad |= p.pipeline.empty() || independent != p.independent();
  }
}

template <typename IO, typename I> bool issue(IO &io, I &i) {
  StringRef op = i.op;
  if (op == "dma.load" || op == "dma.store") {
    io("desc", i.desc);
    io("id", i.id);
    io("panel", i.panel);
    io("addr", i.addr);
    io("role", i.role);
    io("first", i.first);
  } else if (op == "event.wait") {
    io("id", i.id);
    io("count", i.count);
    io("first", i.first);
  } else if (op == "event.bind" || op == "event.clear" || op == "event.ack" ||
             op == "event.unbind" || op == "rvm.arrive" || op == "rvv.arrive") {
    io("id", i.id);
  } else if (op == "rvm.load" || op == "rvm.store") {
    io("reg", i.reg);
    io("addr", i.addr);
    io("stride", i.stride);
    io("role", i.role);
    if (op == "rvm.load") {
      if constexpr (std::is_same_v<IO, Reader>) {
        if (io.dict.get("first"))
          io("first", i.first);
      } else if (i.first) {
        io("first", i.first);
      }
    }
  } else if (op == "rvm.mma" || op == "rvm.mul") {
    io("reg", i.reg);
    io("lhs", i.lhs);
    io("rhs", i.rhs);
  } else if (op == "rvv.add") {
    io("addr", i.addr);
    io("lhs", i.lhs);
    io("rhs", i.rhs);
    io("count", i.count);
  } else if (op == "rvv.relu") {
    io("addr", i.addr);
    io("count", i.count);
  } else if (op == "tile.begin") {
    io("delta", i.delta);
  } else if (op == "repeat.begin") {
    io("count", i.count);
  } else {
    return op == "rvm.config" || op == "rvv.fence" || op == "repeat.end" ||
           op == "tile.end";
  }
  return true;
}

FailureOr<BDLPlan> checked(ModuleOp module, BDLPlan &&p) {
  if (std::string error = verifyPlan(p); !error.empty())
    return module.emitError("BDL verification failed: ") << error;
  return std::move(p);
}
} // namespace

void buddy::bdl::writePlan(ModuleOp module, const BDLPlan &plan) {
  auto *ctx = module.getContext();
  Writer cfg(ctx);
  config(cfg, plan);
  SmallVector<Attribute> instructions;
  for (const Instruction &i : plan.program) {
    Writer w(ctx);
    w("op", i.op);
    issue(w, i);
    instructions.push_back(w.dict());
  }
  cfg.fields.set("program", ArrayAttr::get(ctx, instructions));
  module->setAttr("bdl.plan", cfg.dict());
}

FailureOr<BDLPlan> buddy::bdl::readPlan(ModuleOp module) {
  auto attr = module->getAttrOfType<DictionaryAttr>("bdl.plan");
  auto stream = attr ? attr.getAs<ArrayAttr>("program") : ArrayAttr();
  if (!stream)
    return module.emitError("expected bdl.plan with a program array");
  BDLPlan p;
  Reader cfg{attr, 1};
  config(cfg, p);
  if (!cfg.valid())
    return module.emitError("malformed BDL plan configuration");
  for (Attribute item : stream) {
    auto dict = dyn_cast<DictionaryAttr>(item);
    if (!dict)
      return module.emitError("expected a dictionary in bdl.plan.program");
    Instruction &i = p.program.emplace_back();
    Reader reader{dict};
    reader("op", i.op);
    if (!issue(reader, i) || !reader.valid())
      return module.emitError("malformed BDL issue fields for ") << i.op;
  }
  return checked(module, std::move(p));
}

void buddy::bdl::emitProgram(ModuleOp module, const BDLPlan &plan) {
  auto *ctx = module.getContext();
  Writer cfg(ctx);
  config(cfg, plan);
  module->removeAttr("bdl.plan");
  module->removeAttr("bdl.mapped_from");
  // Neither the entry signature nor the v1 value IDs exist after emission.
  // Keep the source ABI and producer on the planned ARef module only.
  for (NamedAttribute attr : module->getAttrs())
    if (attr.getName().strref().starts_with("contract."))
      module->removeAttr(attr.getName());
  module.getBody()->clear();
  auto builder = OpBuilder::atBlockEnd(module.getBody());
  auto program = ProgramOp::create(builder, module.getLoc(), cfg.dict());
  builder.createBlock(&program.getBody());
  for (const Instruction &i : plan.program) {
    Writer w(ctx);
    issue(w, i);
    OperationState st(module.getLoc(), "bdl." + i.op);
    st.addAttributes(w.fields);
    builder.create(st);
  }
}

FailureOr<BDLPlan> buddy::bdl::readProgram(ModuleOp module) {
  if (!llvm::hasSingleElement(*module.getBody()) ||
      !isa<ProgramOp>(module.getBody()->front()) || module->hasAttr("bdl.plan"))
    return module.emitError("expected a single bdl.program");
  auto program = cast<ProgramOp>(module.getBody()->front());
  BDLPlan p;
  Reader cfg{program.getConfig()};
  config(cfg, p);
  if (!cfg.valid() || program->getAttrs().size() != 1 ||
      !llvm::hasSingleElement(program.getBody()) ||
      program.getBody().front().getNumArguments())
    return program.emitOpError("malformed BDL program");
  for (Operation &op : program.getBody().front()) {
    StringRef name = op.getName().getStringRef();
    Instruction &i = p.program.emplace_back();
    if (!name.consume_front("bdl."))
      return op.emitOpError("expected a BDL issue");
    i.op = name.str();
    Reader reader{op.getAttrDictionary()};
    if (!issue(reader, i) || !reader.valid())
      return op.emitOpError("malformed BDL issue fields");
  }
  return checked(module, std::move(p));
}
