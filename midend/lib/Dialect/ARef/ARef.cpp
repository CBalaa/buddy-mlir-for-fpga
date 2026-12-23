//===- ARef.cpp - Multi-issuer in-order asynchronous dialect --------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <set>

using namespace mlir;
using namespace buddy::aref;

#include "ARef/ARefDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "ARef/ARefTypes.cpp.inc"

#define GET_OP_CLASSES
#include "ARef/ARef.cpp.inc"

void ARefDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "ARef/ARefTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "ARef/ARef.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Type Parsing, Printing & Verification
//===----------------------------------------------------------------------===//

LogicalResult RefType::verify(function_ref<InFlightDiagnostic()> emitError,
                              int64_t depth, MemRefType elementType) {
  if (depth < 1)
    return emitError() << "expected positive ARef channel depth, got " << depth;
  if (!elementType || elementType.getRank() < 1 ||
      !elementType.hasStaticShape() || elementType.getMemorySpace() ||
      !elementType.getLayout().isIdentity())
    return emitError()
           << "expected a static identity-layout ARef slot memref, got "
           << elementType;
  int64_t count = 1;
  for (int64_t dim : elementType.getShape()) {
    if (dim < 0 || llvm::MulOverflow(count, dim, count))
      return emitError() << "ARef slot shape overflows signed extent";
  }
  return success();
}

Type RefType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  int64_t depth = 0;
  MemRefType elementType;
  if (parser.parseLess() || parser.parseInteger(depth) ||
      parser.parseKeyword("x") || parser.parseType(elementType) ||
      parser.parseGreater())
    return Type();
  return parser.getChecked<RefType>(loc, parser.getContext(), depth,
                                    elementType);
}

void RefType::print(AsmPrinter &printer) const {
  printer << "<" << getDepth() << " x " << getElementType() << ">";
}

Type LeaseType::parse(AsmParser &parser) {
  StringRef kw;
  if (parser.parseLess() || parser.parseKeyword(&kw) || parser.parseGreater())
    return Type();
  LeaseKind kind;
  if (kw == "read")
    kind = LeaseKind::Read;
  else if (kw == "write")
    kind = LeaseKind::Write;
  else if (kw == "modify")
    kind = LeaseKind::Modify;
  else {
    parser.emitError(parser.getNameLoc(),
                     "expected read, write or modify ARef lease");
    return Type();
  }
  return get(parser.getContext(), kind);
}

void LeaseType::print(AsmPrinter &printer) const {
  StringRef kw = getKind() == LeaseKind::Read    ? "read"
                 : getKind() == LeaseKind::Write ? "write"
                                                 : "modify";
  printer << "<" << kw << ">";
}

//===----------------------------------------------------------------------===//
// Abstract Machine Configuration Helpers
//===----------------------------------------------------------------------===//

namespace {
using Field = int64_t Resource::*;
constexpr std::pair<StringLiteral, Field> kResourceFields[] = {
    {"num_issuers", &Resource::numIssuers},
    {"num_units", &Resource::numUnits},
    {"issue_width", &Resource::issueWidth},
    {"queue_depth", &Resource::queueDepth},
    {"max_inflight", &Resource::maxInflight},
    {"latency", &Resource::latency},
    {"initiation_interval", &Resource::initiationInterval},
    {"rate", &Resource::rate},
};

void populateDefaultEngines(Machine &machine) {
  constexpr std::pair<StringLiteral, StringLiteral> kDefaults[] = {
      {"dma", "copy"}, {"rvm", "matrix"}, {"rvv", "vector"}};
  for (auto [eng, res] : kDefaults) {
    if (machine.resources.count(res.str()) && !machine.engines.count(eng.str()))
      machine.engines[eng.str()] = res.str();
  }
}

LogicalResult requireStreamScope(Operation *op) {
  if (!op->getParentOfType<WithOp>())
    return op->emitOpError("must reside inside an 'aref.with' stream");
  return success();
}

LogicalResult checkLocalStreamValues(Operation *op) {
  WithOp stream = op->getParentOfType<WithOp>();
  if (!stream)
    return op->emitOpError("must reside inside an 'aref.with' stream");
  for (Value v : op->getOperands()) {
    if (!isa<buddy::aref::LeaseType, buddy::aref::TokenType>(v.getType()))
      continue;
    Region *defRegion = v.getParentRegion();
    if (!defRegion || !stream->isAncestor(defRegion->getParentOp()))
      return op->emitOpError(
          "cannot reference an ARef lease or token from another stream");
  }
  return success();
}
} // namespace

Machine buddy::aref::defaultMachine() {
  Machine m;
  m.name = "in-order-issuers-offline-estimate";
  m.resources["copy"].latency = 4;
  m.resources["copy"].rate = 32;
  m.resources["matrix"].latency = 1;
  m.resources["matrix"].rate = 512;
  m.resources["vector"].latency = 1;
  m.resources["vector"].rate = 8;
  populateDefaultEngines(m);
  return m;
}

DictionaryAttr buddy::aref::machineToAttr(MLIRContext *ctx,
                                          const Machine &machine) {
  Builder b(ctx);
  NamedAttrList top;
  if (!machine.name.empty())
    top.set("name", b.getStringAttr(machine.name));

  NamedAttrList engines;
  for (const auto &[eng, res] : machine.engines)
    engines.set(eng, b.getStringAttr(res));
  if (!engines.empty())
    top.set("engines", engines.getDictionary(ctx));

  NamedAttrList resources;
  for (const auto &[name, r] : machine.resources) {
    NamedAttrList fields;
    for (auto [key, member] : kResourceFields)
      fields.set(key, b.getI64IntegerAttr(r.*member));
    resources.set(name, fields.getDictionary(ctx));
  }
  top.set("resources", resources.getDictionary(ctx));
  return top.getDictionary(ctx);
}

LogicalResult buddy::aref::parseMachineAttr(Operation *op, DictionaryAttr attr,
                                            Machine &machine) {
  machine = Machine{};
  if (!attr)
    return op->emitError("expected an ARef machine dictionary attribute");
  for (NamedAttribute item : attr) {
    StringRef key = item.getName().strref();
    if (key == "name") {
      auto str = dyn_cast<StringAttr>(item.getValue());
      if (!str)
        return op->emitError("expected string ARef machine name");
      machine.name = str.str();
    } else if (key == "engines") {
      auto dict = dyn_cast<DictionaryAttr>(item.getValue());
      if (!dict)
        return op->emitError("expected dictionary for ARef machine engines");
      for (NamedAttribute e : dict) {
        auto target = dyn_cast<StringAttr>(e.getValue());
        if (e.getName().strref().empty() || !target ||
            target.getValue().empty())
          return op->emitError("invalid ARef engine binding: ")
                 << e.getName().strref();
        machine.engines[e.getName().str()] = target.str();
      }
    } else if (key == "resources") {
      auto dict = dyn_cast<DictionaryAttr>(item.getValue());
      if (!dict || dict.empty())
        return op->emitError("expected non-empty ARef resources dictionary");
      for (NamedAttribute resItem : dict) {
        StringRef resName = resItem.getName().strref();
        auto opts = dyn_cast<DictionaryAttr>(resItem.getValue());
        if (resName.empty() || !opts)
          return op->emitError("invalid ARef resource: ") << resName;
        Resource &r = machine.resources[resName.str()];
        for (NamedAttribute f : opts) {
          StringRef fName = f.getName().strref();
          if (fName == "issue_policy" || fName == "window_size")
            return op->emitError(
                       "out-of-order fields are unsupported in in-order ARef: ")
                   << resName << "." << fName;
          auto it = llvm::find_if(kResourceFields, [&](const auto &entry) {
            return entry.first == fName;
          });
          auto val = dyn_cast<IntegerAttr>(f.getValue());
          if (it == std::end(kResourceFields) || !val ||
              !val.getType().isSignlessInteger(64) ||
              val.getInt() < (fName == "rate" ? 0 : 1))
            return op->emitError("invalid ARef machine field ")
                   << resName << "." << fName;
          r.*(it->second) = val.getInt();
        }
      }
    } else {
      return op->emitError("unknown ARef machine field: ") << key;
    }
  }
  populateDefaultEngines(machine);
  if (std::string err = machine.validate(); !err.empty())
    return op->emitError(err);
  return success();
}

LogicalResult buddy::aref::parseMachineJson(Operation *op, StringRef text,
                                            Machine &machine) {
  machine = Machine{};
  auto parsed = llvm::json::parse(text);
  if (!parsed)
    return op->emitError("invalid ARef machine JSON: ")
           << llvm::toString(parsed.takeError());
  const auto *obj = parsed->getAsObject();
  const auto *resources = obj ? obj->getObject("resources") : nullptr;
  if (!resources || resources->empty())
    return op->emitError("expected ARef resources object");
  for (const auto &item : *obj) {
    StringRef key = item.first;
    if (key == "name") {
      auto s = item.second.getAsString();
      if (!s)
        return op->emitError("expected string ARef machine name");
      machine.name = s->str();
    } else if (key == "engines") {
      const auto *engs = item.second.getAsObject();
      if (!engs)
        return op->emitError("expected object for ARef machine engines");
      for (const auto &[eng, resVal] : *engs) {
        StringRef engName = eng;
        auto res = resVal.getAsString();
        if (engName.empty() || !res || res->empty())
          return op->emitError("invalid ARef engine binding: ") << engName;
        machine.engines[engName.str()] = res->str();
      }
    } else if (key != "resources") {
      return op->emitError("unknown ARef machine field: ") << key;
    }
  }
  for (const auto &item : *resources) {
    StringRef resName = item.first;
    const auto *opts = item.second.getAsObject();
    if (resName.empty() || !opts)
      return op->emitError("invalid ARef resource: ") << resName;
    Resource &r = machine.resources[resName.str()];
    for (const auto &[key, val] : *opts) {
      StringRef fName = key;
      if (fName == "issue_policy" || fName == "window_size")
        return op->emitError(
                   "out-of-order fields are unsupported in in-order ARef: ")
               << resName << "." << fName;
      auto it = llvm::find_if(kResourceFields, [&](const auto &entry) {
        return entry.first == fName;
      });
      auto n = val.getAsInteger();
      if (it == std::end(kResourceFields) || !n ||
          *n < (fName == "rate" ? 0 : 1))
        return op->emitError("invalid ARef machine field ")
               << resName << "." << fName;
      r.*(it->second) = *n;
    }
  }
  populateDefaultEngines(machine);
  if (std::string err = machine.validate(); !err.empty())
    return op->emitError(err);
  return success();
}

llvm::json::Object buddy::aref::machineToJson(const Machine &machine) {
  llvm::json::Object resources;
  for (const auto &[name, r] : machine.resources) {
    llvm::json::Object obj;
    for (auto [key, member] : kResourceFields)
      obj[key] = r.*member;
    resources[name] = std::move(obj);
  }
  llvm::json::Object out;
  if (!machine.name.empty())
    out["name"] = machine.name;
  if (!machine.engines.empty()) {
    llvm::json::Object engines;
    for (const auto &[eng, res] : machine.engines)
      engines[eng] = res;
    out["engines"] = std::move(engines);
  }
  out["resources"] = std::move(resources);
  return out;
}

FailureOr<std::string> buddy::aref::resolveStreamResource(WithOp stream,
                                                          const Machine &m) {
  std::string res = m.resolveEngine(stream.getEngine().str());
  if (res.empty())
    return stream.emitOpError("unknown ARef engine '@")
           << stream.getEngine() << "'";
  int64_t idx = stream.getIssuer();
  int64_t limit = m.resources.at(res).numIssuers;
  if (idx < 0 || idx >= limit)
    return stream.emitOpError("issuer index ")
           << idx << " out of bounds for resource '" << res
           << "' (num_issuers = " << limit << ")";
  return res;
}

//===----------------------------------------------------------------------===//
// Operation Verifiers
//===----------------------------------------------------------------------===//

LogicalResult ProgramOp::verify() {
  Machine m;
  if (failed(parseMachineAttr(getOperation(), getMachine(), m)))
    return failure();
  std::set<std::pair<std::string, int64_t>> seenIssuers;
  bool sawWith = false, sawDestroy = false;
  for (Operation &op : getBody().front()) {
    if (auto stream = dyn_cast<WithOp>(op)) {
      if (sawDestroy)
        return stream.emitOpError(
            "issuer streams must precede channel destroy operations");
      sawWith = true;
      auto res = resolveStreamResource(stream, m);
      if (failed(res))
        return failure();
      if (!seenIssuers.emplace(*res, stream.getIssuer()).second)
        return stream.emitOpError("duplicate ARef issuer stream for resource '")
               << *res << "'[" << stream.getIssuer() << "]";
    } else if (isa<CreateOp>(op)) {
      if (sawWith || sawDestroy)
        return op.emitOpError(
            "channels must be created before issuer streams in aref.program");
    } else if (isa<DestroyOp>(op)) {
      sawDestroy = true;
    } else if (isa<ViewLikeOpInterface>(op)) {
      if (!isMemoryEffectFree(&op) || op.getNumRegions())
        return op.emitOpError("expected a pure view operation in aref.program");
    } else if (!isa<arith::ConstantOp>(op)) {
      return op.emitOpError("unsupported operation directly in aref.program");
    }
  }
  return success();
}

LogicalResult WithOp::verify() {
  auto program = dyn_cast<ProgramOp>(getOperation()->getParentOp());
  if (!program)
    return emitOpError("must reside directly inside 'aref.program'");
  Machine m;
  if (failed(parseMachineAttr(program, program.getMachine(), m)))
    return failure();
  return success(succeeded(resolveStreamResource(*this, m)));
}

LogicalResult PutEnterOp::verify() { return requireStreamScope(*this); }

LogicalResult PutExitOp::verify() { return checkLocalStreamValues(*this); }

LogicalResult ModifyEnterOp::verify() { return requireStreamScope(*this); }

LogicalResult ModifyExitOp::verify() { return checkLocalStreamValues(*this); }

LogicalResult GetEnterOp::verify() { return requireStreamScope(*this); }

LogicalResult GetExitOp::verify() { return checkLocalStreamValues(*this); }

LogicalResult WaitOp::verify() { return checkLocalStreamValues(*this); }

void CopyOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  effects.emplace_back(MemoryEffects::Read::get(),
                       &getOperation()->getOpOperand(0));
  effects.emplace_back(MemoryEffects::Write::get(),
                       &getOperation()->getOpOperand(1));
}

LogicalResult CopyOp::verify() {
  if (failed(checkLocalStreamValues(*this)))
    return failure();
  auto src = getSource().getType();
  auto dst = getTarget().getType();
  if (src.getElementType() != dst.getElementType() ||
      failed(verifyCompatibleShape(src, dst)))
    return emitOpError("expects compatible source and destination tiles");
  return success();
}

LogicalResult ExecuteOp::verify() {
  if (failed(checkLocalStreamValues(*this)))
    return failure();
  Block &body = getBody().front();
  if (!body.getArguments().empty())
    return emitOpError("execute body must not take block arguments");
  auto handle = [](Type type) {
    return isa<buddy::aref::RefType, buddy::aref::LeaseType,
               buddy::aref::TokenType>(type);
  };
  unsigned linalgCount = 0;
  for (Operation &top : body) {
    if (llvm::any_of(top.getOperandTypes(), handle) ||
        llvm::any_of(top.getResultTypes(), handle))
      return emitOpError("unexpected captured ARef handle in execute body");
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(top)) {
      if (top.getNumResults() || !linalgOp.hasPureBufferSemantics())
        return emitOpError(
            "expects bufferized Linalg operations without SSA results");
      ++linalgCount;
      WalkResult inner = top.walk([&](Operation *nested) {
        if (llvm::any_of(nested->getOperandTypes(), handle) ||
            llvm::any_of(nested->getResultTypes(), handle))
          return WalkResult::interrupt();
        if (nested == &top || isa<linalg::YieldOp>(nested))
          return WalkResult::advance();
        if (!isMemoryEffectFree(nested) ||
            llvm::any_of(nested->getOperandTypes(),
                         llvm::IsaPred<BaseMemRefType>))
          return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (inner.wasInterrupted())
        return emitOpError("unexpected effect in Linalg scalar computation or "
                           "captured ARef handle");
    } else if (isa<ViewLikeOpInterface>(top)) {
      if (!isMemoryEffectFree(&top) || top.getNumRegions())
        return emitOpError("expected pure view operation in execute body");
    } else if (!isa<arith::ConstantOp>(top)) {
      return emitOpError(
          "expected bufferized Linalg, pure view or constant in execute body");
    }
  }
  if (!linalgCount)
    return emitOpError("expects at least one bufferized Linalg operation");
  return success();
}
