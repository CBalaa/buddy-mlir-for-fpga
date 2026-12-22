//===- ARefSchedule.cpp - Materialize and replay scheduled ARef -----------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "Analysis/ARefSchedule.h"
#include "ARef/ARef.h"
#include "ARefReport.h"
#include "Analysis/ARefGemm.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;
namespace buddy::aref {
namespace {
namespace json = llvm::json;
constexpr StringLiteral attrName = "aref.schedule";

// Configuration is embedded by value. Moving the scheduled module or
// changing the original configuration file cannot change its behavior.
Machine defaults() {
  Machine m;
  for (auto name : {"copy", "matrix", "vector"}) {
    auto &r = m.resources[name];
    r.outOfOrder = StringRef(name) != "vector";
    r.windowSize = r.outOfOrder ? 8 : 1;
  }
  m.resources["copy"].latency = 4;
  m.resources["copy"].rate = 32;
  m.resources["matrix"].rate = 512;
  m.resources["vector"].rate = 8;
  return m;
}

using Field = int64_t Resource::*;
const std::pair<StringLiteral, Field> fields[] = {
    {"num_units", &Resource::numUnits},
    {"num_issuers", &Resource::numIssuers},
    {"issue_width", &Resource::issueWidth},
    {"queue_depth", &Resource::queueDepth},
    {"max_inflight", &Resource::maxInflight},
    {"window_size", &Resource::windowSize},
    {"latency", &Resource::latency},
    {"initiation_interval", &Resource::initiationInterval},
    {"rate", &Resource::rate}};

json::Object describe(const Machine &m) {
  json::Object resources;
  for (auto &[name, r] : m.resources) {
    json::Object obj;
    for (auto &[key, field] : fields)
      obj[key] = r.*field;
    obj["issue_policy"] = r.outOfOrder ? "out_of_order" : "in_order";
    resources[name] = std::move(obj);
  }
  return json::Object{{"resources", std::move(resources)}};
}

LogicalResult configure(func::FuncOp fn, StringRef text, Machine &machine) {
  auto value = json::parse(text);
  if (!value)
    return fn.emitError("invalid ARef machine JSON: ")
           << llvm::toString(value.takeError());
  auto *obj = value->getAsObject();
  auto *resources = obj ? obj->getObject("resources") : nullptr;
  if (!resources || resources->empty())
    return fn.emitError("expected ARef resources object");
  for (auto &item : *obj)
    if (item.first != "resources" && item.first != "name")
      return fn.emitError("unknown ARef machine field: ") << item.first.str();
  for (auto &item : *resources) {
    StringRef name = item.first;
    auto *opts = item.second.getAsObject();
    if (name.empty() || !opts)
      return fn.emitError("invalid ARef resource: ") << name;
    auto &r = machine.resources[name.str()];
    for (auto &[key, val] : *opts) {
      if (key == "issue_policy") {
        auto policy = val.getAsString();
        if (!policy || (*policy != "in_order" && *policy != "out_of_order"))
          return fn.emitError("expected in_order or out_of_order");
        r.outOfOrder = *policy == "out_of_order";
        continue;
      }
      StringRef fieldName = key;
      auto field =
          llvm::find_if(fields, [&](auto &f) { return f.first == fieldName; });
      auto n = val.getAsInteger();
      if (field == std::end(fields) || !n || *n < (key == "rate" ? 0 : 1))
        return fn.emitError("invalid ARef machine field ")
               << name << "." << key.str();
      r.*(field->second) = *n;
    }
  }
  return success();
}

LogicalResult checkOptions(func::FuncOp fn, const ScheduleOptions &o) {
  if (o.pipeline != "serial" && o.pipeline != "intra" &&
      o.pipeline != "inter" && o.pipeline != "both")
    return fn.emitError("expected serial, intra, inter or both");
  if (o.order != "nm" && o.order != "mn")
    return fn.emitError("expected nm or mn traversal");
  if (o.tm <= 0 || o.tn <= 0 || o.tm > INT64_MAX / 4 / o.tn || o.depth <= 0 ||
      o.window <= 0)
    return fn.emitError("invalid ARef tile size, depth or window");
  return success();
}

LogicalResult readOptions(func::FuncOp fn, ScheduleOptions &o) {
  auto a = fn->getAttrOfType<DictionaryAttr>(attrName);
  if (!a)
    return fn.emitError("expected a scheduled ARef function");
  auto pipeline = a.getAs<StringAttr>("pipeline");
  auto order = a.getAs<StringAttr>("order");
  auto m = a.getAs<StringAttr>("machine");
  auto reuse = a.getAs<BoolAttr>("reuse");
  auto get = [&](StringRef name, int64_t &v) {
    auto attr = a.getAs<IntegerAttr>(name);
    if (!attr || !attr.getType().isSignlessInteger(64))
      return false;
    v = attr.getInt();
    return true;
  };
  if (!pipeline || !order || !m || !reuse || !get("tile_m", o.tm) ||
      !get("tile_n", o.tn) || !get("depth", o.depth) ||
      !get("window", o.window))
    return fn.emitError("malformed ARef schedule options");
  o.pipeline = pipeline.str();
  o.order = order.str();
  o.reuse = reuse.getValue();
  if (failed(configure(fn, m.getValue(), o.machine)))
    return failure();
  return checkOptions(fn, o);
}

// Instantiate bounded pieces of the iteration domain. The end of each
// chunk joins outstanding work, including readers of the last generation.
// The common case fits in one piece, regardless of queue/window settings.
template <class Consume>
LogicalResult visit(func::FuncOp fn, const ScheduleOptions &o, Consume consume,
                    bool firstOnly = false) {
  Graph domain;
  if (failed(buildGraph(fn, o, domain, {0, 0})))
    return failure();
  constexpr int64_t limit = 16384;
  int64_t span = std::min(limit, std::max<int64_t>(1, domain.panelCount));
  int64_t batch = limit / span;
  if (batch >= o.window)
    batch -= batch % o.window;
  int64_t t = 0;
  do {
    int64_t tiles = std::min(batch, domain.tileCount - t);
    int64_t k = 0;
    do {
      int64_t count = std::min(span, domain.panelCount - k);
      Graph graph;
      if (failed(buildGraph(fn, o, graph, {t, tiles, k, count})))
        return failure();
      Schedule s;
      if (auto error = scheduleGraph(graph, o.machine, s); !error.empty())
        return fn.emitError("cannot schedule ARef: ") << error;
      if (failed(consume(graph, s)))
        return failure();
      if (firstOnly)
        return success();
      k += count;
    } while (k < domain.panelCount);
    t += tiles;
  } while (t < domain.tileCount);
  return success();
}

// The issue prefix makes the assigned streams visible in textual IR. The
// complete trace is reproducible from the source, versioned algorithm and
// model. Check every placement, including those beyond the printed prefix.
FailureOr<DictionaryAttr> materialize(func::FuncOp fn, const ScheduleOptions &o,
                                      ScheduleReport *report = nullptr) {
  Builder b(fn.getContext());
  NamedAttrList attrs;
  std::string machine;
  llvm::raw_string_ostream(machine) << json::Value(describe(o.machine));
  attrs.set("machine", b.getStringAttr(machine));
  attrs.set("pipeline", b.getStringAttr(o.pipeline));
  attrs.set("order", b.getStringAttr(o.order));
  attrs.set("reuse", b.getBoolAttr(o.reuse));
  auto integer = [&](StringRef key, int64_t n) {
    attrs.set(key, b.getI64IntegerAttr(n));
  };
  integer("version", 2);
  integer("tile_m", o.tm);
  integer("tile_n", o.tn);
  integer("depth", o.depth);
  integer("window", o.window);
  llvm::SHA256 hash;
  int64_t makespan = 0, nodes = 0, chunks = 0;
  std::map<std::string, SmallVector<int64_t>> streams;
  auto consume = [&](Graph &g, Schedule &s) -> LogicalResult {
    if (report) {
      if (!report->add(g, s))
        return fn.emitError(
            "ARef report exceeds the supported time or index range");
    }
    SmallVector<int64_t> order(g.nodes.size());
    for (auto [id, p] : llvm::enumerate(s.placements))
      order[p.sequence] = id;
    for (int64_t id : order) {
      const Node &n = g.nodes[id];
      const auto &p = s.placements[id];
      if (!n.resource.empty()) {
        auto &stream = streams[n.resource];
        if (stream.size() < 16)
          stream.push_back(nodes + id);
      }
      SmallString<256> line;
      llvm::raw_svector_ostream os(line);
      os << id << ' ' << n.kind << ' ' << n.resource << ' ' << n.buffer;
      for (int64_t v :
           {n.source, n.m, n.n, n.panel, n.k, n.rows, n.cols, n.width, n.work,
            n.generation, n.readers, n.inputA, n.inputB, p.issuer, p.unit,
            p.dispatch, p.issue, p.start, p.end})
        os << ' ' << v;
      for (int64_t d : n.deps)
        os << ' ' << d;
      os << '\n';
      hash.update(line);
    }
    if (llvm::AddOverflow(makespan, s.makespan, makespan) ||
        llvm::AddOverflow(nodes, int64_t(g.nodes.size()), nodes))
      return fn.emitError("ARef schedule extent overflow");
    ++chunks;
    return success();
  };
  if (failed(visit(fn, o, consume)))
    return failure();
  NamedAttrList prefix;
  for (auto &[key, ids] : streams)
    prefix.set(key, b.getDenseI64ArrayAttr(ids));
  attrs.set("issue_prefix", prefix.getDictionary(fn.getContext()));
  attrs.set("trace_digest", b.getStringAttr(llvm::toHex(hash.final(), true)));
  integer("makespan", makespan);
  integer("nodes", nodes);
  integer("chunks", chunks);
  return attrs.getDictionary(fn.getContext());
}

LogicalResult applySchedule(func::FuncOp fn, const ScheduleOptions &o) {
  if (failed(checkOptions(fn, o)))
    return failure();
  fn.walk([](Operation *op) {
    for (auto name : {"aref.prefetch", "aref.stages", "aref.stage"})
      op->removeAttr(name);
  });
  if ((o.pipeline == "both" || o.pipeline == "intra") && o.depth > 1)
    projectLegacyStages(fn);
  auto a = materialize(fn, o);
  if (failed(a))
    return failure();
  fn->setAttr(attrName, *a);
  return success();
}

// Compare input elements eliminated by sharing within each stripe of the
// logical output window. K is a common factor, including for a ragged tail.
StringRef traversal(func::FuncOp fn, const ScheduleOptions &o) {
  if (o.tm <= 0 || o.tn <= 0 || o.window <= 1 || !o.reuse ||
      o.pipeline == "serial" || o.pipeline == "intra")
    return "nm";
  ScopedDiagnosticHandler ignore(fn.getContext(),
                                 [](Diagnostic &) { return success(); });
  auto spec = analyzeGemm(fn);
  if (failed(spec))
    return "nm";
  auto saved = [&](int64_t size, int64_t step, int64_t other) {
    auto tiles = llvm::divideCeil(size, step);
    return (tiles - llvm::divideCeil(tiles, o.window)) * double(other);
  };
  return saved(spec->n, o.tn, spec->m) > saved(spec->m, o.tm, spec->n) ? "mn"
                                                                       : "nm";
}

struct SchedulePass : PassWrapper<SchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SchedulePass)
  SchedulePass() = default;
  SchedulePass(const SchedulePass &other) : PassWrapper(other) {}
  StringRef getArgument() const final { return "aref-schedule"; }
  StringRef getDescription() const final {
    return "Schedule an ARef task graph on independent issue streams";
  }
  Option<std::string> pipeline{*this, "pipeline", llvm::cl::init("both")};
  Option<std::string> order{*this, "order", llvm::cl::init("nm")};
  Option<std::string> machine{*this, "machine",
                              llvm::cl::desc("Ideal machine JSON file")};
  Option<int64_t> tm{*this, "tile-m", llvm::cl::init(32)};
  Option<int64_t> tn{*this, "tile-n", llvm::cl::init(32)};
  Option<int64_t> depth{*this, "depth", llvm::cl::init(2)};
  Option<int64_t> window{*this, "window", llvm::cl::init(4)};
  Option<bool> reuse{*this, "reuse", llvm::cl::init(true)};
  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (failed(verifyARef(module)))
      return signalPassFailure();
    ScheduleOptions o{
        pipeline.getValue(), order.getValue(), tm, tn, depth, window, reuse,
        defaults()};
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      if (!machine.getValue().empty()) {
        auto config = llvm::MemoryBuffer::getFile(machine.getValue());
        if (!config) {
          fn.emitError("cannot open ARef machine: ")
              << config.getError().message();
          return signalPassFailure();
        }
        if (failed(configure(fn, (*config)->getBuffer(), o.machine)))
          return signalPassFailure();
      }
      if (order.getValue() == "auto")
        o.order = traversal(fn, o).str();
      if (failed(applySchedule(fn, o)))
        return signalPassFailure();
    }
  }
};

enum class Action { Verify, Print, Simulate };
template <Action mode>
struct InspectPass : PassWrapper<InspectPass<mode>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InspectPass)
  StringRef getArgument() const final {
    return mode == Action::Verify  ? "aref-schedule-verify"
           : mode == Action::Print ? "aref-print-schedule"
                                   : "aref-simulate";
  }
  StringRef getDescription() const final {
    return "Check or replay the scheduled task streams";
  }
  void runOnOperation() final {
    ModuleOp module = this->getOperation();
    if (failed(verifyARef(module)))
      return this->signalPassFailure();
    json::Array reports;
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      ScheduleOptions o;
      if (failed(readOptions(fn, o)))
        return this->signalPassFailure();
      if constexpr (mode == Action::Verify)
        continue;
      ScheduleReport report;
      if (failed(materialize(fn, o, &report)))
        return this->signalPassFailure();
      auto obj = report.take();
      obj["kernel"] = fn.getName();
      obj["machine"] = describe(o.machine);
      obj["pipeline"] = o.pipeline;
      obj["order"] = o.order;
      obj["tile_m"] = o.tm;
      obj["tile_n"] = o.tn;
      obj["depth"] = o.depth;
      obj["window"] = o.window;
      obj["reuse"] = o.reuse;
      reports.push_back(std::move(obj));
    }
    if constexpr (mode != Action::Verify) {
      if (reports.size() == 1)
        llvm::errs() << reports.front() << '\n';
      else
        llvm::errs() << json::Value(std::move(reports)) << '\n';
    }
  }
};
} // namespace

LogicalResult refreshSchedule(func::FuncOp fn) {
  ScheduleOptions o;
  if (fn->hasAttr(attrName)) {
    if (failed(readOptions(fn, o)))
      return failure();
  } else {
    o.machine = defaults();
  }
  return applySchedule(fn, o);
}

LogicalResult verifyScheduled(func::FuncOp fn) {
  ScheduleOptions o;
  if (failed(readOptions(fn, o)))
    return failure();
  auto expected = materialize(fn, o);
  if (failed(expected))
    return failure();
  if (*expected != fn->getAttr(attrName))
    return fn.emitError("stale or malformed ARef schedule: graph or machine "
                        "disagrees with issue trace");
  return success();
}

LogicalResult firstSlice(func::FuncOp fn, ScheduleSlice &slice) {
  if (failed(readOptions(fn, slice.options)))
    return failure();
  return visit(
      fn, slice.options,
      [&](Graph &g, Schedule &s) {
        slice.graph = std::move(g);
        slice.schedule = std::move(s);
        return success();
      },
      true);
}

void registerARefSchedulePasses() {
  PassRegistration<SchedulePass>();
  PassRegistration<InspectPass<Action::Verify>>();
  PassRegistration<InspectPass<Action::Print>>();
  PassRegistration<InspectPass<Action::Simulate>>();
}
} // namespace buddy::aref
