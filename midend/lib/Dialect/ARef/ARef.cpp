//===- ARef.cpp - Triton-style asynchronous references --------------------===//
//
// Licensed under the Apache License, Version 2.0. See LICENSE for details.
//
//===----------------------------------------------------------------------===//

#include "ARef/ARef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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
#include "ARef/ARefEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "ARef/ARefAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "ARef/ARefTypes.cpp.inc"

#define GET_OP_CLASSES
#include "ARef/ARef.cpp.inc"

void ARefDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "ARef/ARefAttrs.cpp.inc"
      >();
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
                              ArrayRef<MemRefType> bufferTypes) {
  if (bufferTypes.empty())
    return emitError() << "expected at least one multi-buffered memref in ARef";
  int64_t expectedDepth = -1;
  for (MemRefType ty : bufferTypes) {
    if (!ty || ty.getRank() < 2 || !ty.hasStaticShape() ||
        !ty.getLayout().isIdentity())
      return emitError() << "expected a static identity-layout multi-buffered "
                            "memref of rank >= 2, got "
                         << ty;
    int64_t depth = ty.getDimSize(0);
    if (depth < 1)
      return emitError() << "expected positive ARef stage depth, got " << depth;
    if (expectedDepth < 0)
      expectedDepth = depth;
    else if (depth != expectedDepth)
      return emitError() << "mismatched leading stage depth across ARef "
                            "buffers ("
                         << depth << " vs " << expectedDepth << ")";
    int64_t count = 1;
    for (int64_t dim : ty.getShape()) {
      if (dim < 0 || llvm::MulOverflow(count, dim, count))
        return emitError() << "ARef buffer shape overflows signed extent";
    }
  }
  return success();
}

MemRefType RefType::getSlotType(size_t index) const {
  MemRefType ty = getBufferTypes()[index];
  return MemRefType::get(ty.getShape().drop_front(1), ty.getElementType(),
                         MemRefLayoutAttrInterface{}, ty.getMemorySpace());
}

SmallVector<MemRefType> RefType::getSlotTypes() const {
  SmallVector<MemRefType> slots;
  slots.reserve(getBufferTypes().size());
  for (size_t i = 0, e = getBufferTypes().size(); i < e; ++i)
    slots.push_back(getSlotType(i));
  return slots;
}

Type RefType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseLess())
    return Type();
  SmallVector<MemRefType> buffers;
  do {
    MemRefType ty;
    if (parser.parseType(ty))
      return Type();
    buffers.push_back(ty);
  } while (succeeded(parser.parseOptionalComma()));
  if (parser.parseGreater())
    return Type();
  return parser.getChecked<RefType>(loc, parser.getContext(), buffers);
}

void RefType::print(AsmPrinter &printer) const {
  printer << "<";
  llvm::interleaveComma(getBufferTypes(), printer);
  printer << ">";
}

LogicalResult BarrierType::verify(function_ref<InFlightDiagnostic()> emitError,
                                  int64_t depth) {
  if (depth < 1)
    return emitError() << "expected positive ARef barrier depth, got " << depth;
  return success();
}

//===----------------------------------------------------------------------===//
// AsyncOp Attribute Helpers
//===----------------------------------------------------------------------===//

ArrayAttr buddy::aref::makeAsyncOpArrayAttr(MLIRContext *ctx,
                                            ArrayRef<AsyncOpKind> kinds) {
  SmallVector<Attribute> attrs;
  attrs.reserve(kinds.size());
  for (AsyncOpKind kind : kinds)
    attrs.push_back(AsyncOpAttr::get(ctx, kind));
  return ArrayAttr::get(ctx, attrs);
}

SmallVector<AsyncOpKind> buddy::aref::parseAsyncOpArrayAttr(ArrayAttr attr) {
  SmallVector<AsyncOpKind> kinds;
  if (!attr)
    return kinds;
  kinds.reserve(attr.size());
  for (Attribute item : attr)
    kinds.push_back(cast<AsyncOpAttr>(item).getValue());
  return kinds;
}

//===----------------------------------------------------------------------===//
// Abstract Machine Configuration Helpers
//===----------------------------------------------------------------------===//

namespace {
using Field = int64_t Resource::*;
constexpr std::pair<StringLiteral, Field> kResourceFields[] = {
    {"num_issuers", &Resource::numIssuers},
    {"num_storers", &Resource::numStorers},
    {"num_units", &Resource::numUnits},
    {"issue_width", &Resource::issueWidth},
    {"queue_depth", &Resource::queueDepth},
    {"max_inflight", &Resource::maxInflight},
    {"latency", &Resource::latency},
    {"initiation_interval", &Resource::initiationInterval},
    {"rate", &Resource::rate},
};

void populateDefaultEngines(Machine &machine) {
  // Older machine descriptions specify only the input issuer count.
  // Adding the output queue does not change the number of execution units.
  if (auto it = machine.resources.find("copy");
      it != machine.resources.end() && !it->second.numStorers)
    it->second.numStorers = 1;
  constexpr std::pair<StringLiteral, StringLiteral> kDefaults[] = {
      {"loader", "copy"},
      {"storer", "copy"},
      {"rvm", "matrix"},
      {"rvv", "vector"}};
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

LogicalResult verifyStoreCompletionBarrier(Operation *op, Value barrier,
                                           Value stage) {
  if (failed(requireStreamScope(op)))
    return failure();
  auto init = barrier.getDefiningOp<InitBarrierOp>();
  auto program = op->getParentOfType<ProgramOp>();
  if (!init || !program || init->getParentOp() != program.getOperation())
    return op->emitOpError("requires a store-completion barrier declared in "
                           "the same aref.program");
  auto role = init->getAttrOfType<StringAttr>("aref.barrier_role");
  auto initial = init->getAttrOfType<IntegerAttr>("aref.initial_sequence");
  if (!role || role.getValue() != "store_completion" || !initial ||
      initial.getInt() != -1 || init.getArrivalCountAttr().getInt() != 1)
    return op->emitOpError(
        "requires a store-completion barrier with count(1) and initial "
        "sequence -1");
  if (auto c = stage.getDefiningOp<arith::ConstantIndexOp>();
      c && (c.value() < 0 ||
            c.value() >= cast<BarrierType>(barrier.getType()).getDepth()))
    return op->emitOpError("store-completion stage is out of bounds");
  return success();
}

LogicalResult checkLocalStreamTokens(Operation *op) {
  WithOp stream = op->getParentOfType<WithOp>();
  if (!stream)
    return op->emitOpError("must reside inside an 'aref.with' stream");
  for (Value v : op->getOperands()) {
    if (!isa<buddy::aref::TokenType>(v.getType()))
      continue;
    Region *defRegion = v.getParentRegion();
    if (!defRegion || !stream->isAncestor(defRegion->getParentOp()))
      return op->emitOpError(
          "cannot reference an ARef token from another stream");
  }
  return success();
}

LogicalResult verifySlotResults(Operation *op, Value refVal,
                                ValueRange slotResults) {
  auto refTy = cast<RefType>(refVal.getType());
  SmallVector<MemRefType> expected = refTy.getSlotTypes();
  if (slotResults.size() != expected.size())
    return op->emitOpError("expected ")
           << expected.size() << " slot buffer result(s) for " << refTy
           << ", got " << slotResults.size();
  for (auto [got, exp] : llvm::zip(slotResults.getTypes(), expected)) {
    if (got != exp)
      return op->emitOpError("slot buffer type ")
             << got << " does not match expected " << exp;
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
      if (key != "num_storers" || name == "copy")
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
              (fName == "num_storers" && resName != "copy") ||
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

LogicalResult buddy::aref::parseProgramMachine(ProgramOp program,
                                               Machine &machine) {
  if (auto attr = program.getMachine())
    return parseMachineAttr(program, *attr, machine);
  machine = defaultMachine();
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
          (fName == "num_storers" && resName != "copy") ||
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
      if (key != "num_storers" || name == "copy")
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
  const Resource &r = m.resources.at(res);
  bool storer = stream.getEngine() == "storer";
  int64_t limit = storer ? r.numStorers : r.numIssuers;
  if (idx < 0 || idx >= limit)
    return stream.emitOpError("issuer index ")
           << idx << " out of bounds for resource '" << res << "' ("
           << (storer ? "num_storers" : "num_issuers") << " = " << limit << ")";
  return res;
}

int64_t buddy::aref::resolveStreamIssuer(WithOp stream, const Machine &m) {
  if (stream.getEngine() == "storer")
    return m.resources.at("copy").issuerIndex(true, stream.getIssuer());
  return stream.getIssuer();
}

//===----------------------------------------------------------------------===//
// Operation Builders & Verifiers
//===----------------------------------------------------------------------===//

DictionaryAttr ProgramOp::getEffectiveMachineAttr() {
  if (auto attr = getMachine())
    return *attr;
  return machineToAttr(getContext(), defaultMachine());
}

LogicalResult ProgramOp::verify() {
  Machine m;
  if (failed(parseProgramMachine(*this, m)))
    return failure();
  std::set<std::pair<std::string, int64_t>> seenIssuers;
  bool sawWith = false;
  for (Operation &op : getBody().front()) {
    if (auto stream = dyn_cast<WithOp>(op)) {
      sawWith = true;
      auto res = resolveStreamResource(stream, m);
      if (failed(res))
        return failure();
      int64_t index = resolveStreamIssuer(stream, m);
      if (!seenIssuers.emplace(*res, index).second)
        return stream.emitOpError("duplicate ARef issuer stream for resource '")
               << *res << "'[" << stream.getIssuer() << "]";
    } else if (isa<CreateOp, InitBarrierOp>(op)) {
      if (sawWith)
        return op.emitOpError("ARef channels and barriers must be declared "
                              "before 'aref.with' streams");
    } else if (isa<memref::AllocOp, memref::AllocaOp>(op)) {
      if (sawWith)
        return op.emitOpError("multi-buffered backing allocations in "
                              "'aref.program' must precede 'aref.with' "
                              "streams");
    } else if (isa<memref::DeallocOp>(op)) {
      if (!sawWith)
        return op.emitOpError("backing deallocations in 'aref.program' must "
                              "follow 'aref.with' streams");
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
  if (failed(parseProgramMachine(program, m)))
    return failure();
  return success(succeeded(resolveStreamResource(*this, m)));
}

void CreateOp::build(OpBuilder &builder, OperationState &state,
                     ValueRange buffers) {
  SmallVector<MemRefType> types;
  types.reserve(buffers.size());
  for (Value buf : buffers)
    types.push_back(cast<MemRefType>(buf.getType()));
  auto refTy = RefType::get(builder.getContext(), types);
  build(builder, state, refTy, buffers);
}

LogicalResult CreateOp::verify() {
  if (getBuffers().empty())
    return emitOpError("expected at least one multi-buffered memref operand");
  return success();
}

void BufferOp::build(OpBuilder &builder, OperationState &state, Value ref,
                     Value token) {
  SmallVector<MemRefType> slots = cast<RefType>(ref.getType()).getSlotTypes();
  SmallVector<Type> resTypes(slots.begin(), slots.end());
  build(builder, state, resTypes, ref, token, Value());
}

LogicalResult BufferOp::verify() {
  if (failed(checkLocalStreamTokens(*this)))
    return failure();
  return verifySlotResults(*this, getRef(), getBuffers());
}

void PutEnterOp::build(OpBuilder &builder, OperationState &state, Value ref) {
  build(builder, state, ref, Value(), Value());
}

void PutEnterOp::build(OpBuilder &builder, OperationState &state, Value ref,
                       Value stage, Value phase) {
  SmallVector<MemRefType> slots = cast<RefType>(ref.getType()).getSlotTypes();
  SmallVector<Type> bufTypes(slots.begin(), slots.end());
  build(builder, state, bufTypes, TokenType::get(builder.getContext()), ref,
        stage, phase);
}

LogicalResult PutEnterOp::verify() {
  if (failed(requireStreamScope(*this)))
    return failure();
  if (static_cast<bool>(getStage()) != static_cast<bool>(getPhase()))
    return emitOpError("stage and phase must both be present or both omitted");
  return verifySlotResults(*this, getRef(), getBuffers());
}

void PutExitOp::build(OpBuilder &builder, OperationState &state, Value ref,
                      Value token, ArrayAttr asyncOps) {
  build(builder, state, ref, token, Value(), asyncOps);
}

void PutExitOp::build(OpBuilder &builder, OperationState &state, Value ref,
                      Value token, ArrayRef<AsyncOpKind> kinds) {
  build(builder, state, ref, token, Value(),
        makeAsyncOpArrayAttr(builder.getContext(), kinds));
}

LogicalResult PutExitOp::verify() {
  if (failed(checkLocalStreamTokens(*this)))
    return failure();
  if (getAsyncOps().empty())
    return emitOpError("expected at least one #aref.async_op attribute");
  return success();
}

void GetEnterOp::build(OpBuilder &builder, OperationState &state, Value ref) {
  build(builder, state, ref, Value(), Value());
}

void GetEnterOp::build(OpBuilder &builder, OperationState &state, Value ref,
                       Value stage, Value phase) {
  SmallVector<MemRefType> slots = cast<RefType>(ref.getType()).getSlotTypes();
  SmallVector<Type> bufTypes(slots.begin(), slots.end());
  build(builder, state, bufTypes, TokenType::get(builder.getContext()), ref,
        stage, phase);
}

LogicalResult GetEnterOp::verify() {
  if (failed(requireStreamScope(*this)))
    return failure();
  if (static_cast<bool>(getStage()) != static_cast<bool>(getPhase()))
    return emitOpError("stage and phase must both be present or both omitted");
  return verifySlotResults(*this, getRef(), getBuffers());
}

void GetExitOp::build(OpBuilder &builder, OperationState &state, Value ref,
                      Value token, ArrayAttr asyncOps) {
  build(builder, state, ref, token, Value(), asyncOps);
}

void GetExitOp::build(OpBuilder &builder, OperationState &state, Value ref,
                      Value token, ArrayRef<AsyncOpKind> kinds) {
  build(builder, state, ref, token, Value(),
        makeAsyncOpArrayAttr(builder.getContext(), kinds));
}

LogicalResult GetExitOp::verify() {
  if (failed(checkLocalStreamTokens(*this)))
    return failure();
  if (getAsyncOps().empty())
    return emitOpError("expected at least one #aref.async_op attribute");
  return success();
}

LogicalResult WaitStoreOp::verify() {
  if (failed(requireStreamScope(*this)))
    return failure();
  if (getWindowAttr().getInt() <= 0)
    return emitOpError("expected positive output window");
  if (auto c = getGeneration().getDefiningOp<arith::ConstantIndexOp>();
      c && c.value() < 0)
    return emitOpError("expected nonnegative output generation");
  return success();
}

LogicalResult WaitStoreBarrierOp::verify() {
  if (failed(verifyStoreCompletionBarrier(*this, getBarrier(), getStage())))
    return failure();
  if (auto c = getGeneration().getDefiningOp<arith::ConstantIndexOp>();
      c && c.value() < 0)
    return emitOpError("expected nonnegative store-completion sequence");
  return success();
}

LogicalResult ArriveStoreBarrierOp::verify() {
  if (failed(verifyStoreCompletionBarrier(*this, getBarrier(), getStage())))
    return failure();
  if (getAsyncOps().empty() ||
      !llvm::all_of(parseAsyncOpArrayAttr(getAsyncOps()), [](AsyncOpKind kind) {
        return kind == AsyncOpKind::DMAStore;
      }))
    return emitOpError("expected only DMA store completions");
  return success();
}

LogicalResult InitBarrierOp::verify() {
  if (getArrivalCount() < 1)
    return emitOpError("expected positive barrier arrival count, got ")
           << getArrivalCount();
  return success();
}

LogicalResult WaitBarrierOp::verify() { return requireStreamScope(*this); }

LogicalResult ArriveBarrierOp::verify() {
  if (failed(requireStreamScope(*this)))
    return failure();
  if (getAsyncOps().empty())
    return emitOpError("expected at least one #aref.async_op attribute");
  return success();
}
