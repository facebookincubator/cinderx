// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/hir.h"

#include "cinderx/Common/log.h"
#include "cinderx/Jit/threaded_compile.h"

#include <algorithm>
#include <ranges>
#include <span>

namespace cinderx::jit::hir {

LiveValuesBase::LiveValuesBase(Opcode op) : Instr(op) {}

LiveValuesBase::LiveValuesBase(const LiveValuesBase& other)
    : Instr(other), live_regs_{other.liveRegs()} {}

const std::vector<RegState>& LiveValuesBase::liveRegs() const {
  return live_regs_;
}

std::vector<RegState>& LiveValuesBase::liveRegs() {
  return live_regs_;
}

bool LiveValuesBase::visitUses(const std::function<bool(Register*&)>& func) {
  if (!Instr::visitUses(func)) {
    return false;
  }
  for (RegState& reg_state : live_regs_) {
    if (!func(reg_state.reg)) {
      return false;
    }
  }
  return true;
}

void LiveValuesBase::sortLiveRegs() {
  std::sort(
      live_regs_.begin(),
      live_regs_.end(),
      [](const RegState& a, const RegState& b) {
        return a.reg->id() < b.reg->id();
      });

  if constexpr (kDebug) {
    auto it = std::adjacent_find(
        live_regs_.begin(),
        live_regs_.end(),
        [](const RegState& a, const RegState& b) { return a.reg == b.reg; });
    JIT_DCHECK(it == live_regs_.end(), "Register {} is live twice", *it->reg);
  }
}

namespace {

std::optional<Opcode> opcodeForDeoptDescr(DeoptDescr descr) {
  switch (descr) {
#define OPCODE_CASE(name)         \
  case DeoptDescr::kOpcode##name: \
    return Opcode::k##name;
    FOREACH_DEOPT_DESCR_OPCODE(OPCODE_CASE)
#undef OPCODE_CASE
    default:
      return std::nullopt;
  }
}

} // namespace

DeoptDescr deoptDescrForOpcode(Opcode op) {
  switch (op) {
#define DESCR_CASE(name) \
  case Opcode::k##name:  \
    return DeoptDescr::kOpcode##name;
    FOREACH_DEOPT_DESCR_OPCODE(DESCR_CASE)
#undef DESCR_CASE
    default:
      break;
  }
  JIT_ABORT("No DeoptDescr for opcode {}", hirOpcodeName(op));
}

bool deoptDescrIsOpcode(DeoptDescr descr) {
  return opcodeForDeoptDescr(descr).has_value();
}

std::string_view deoptDescrPrefix(DeoptDescr descr) {
  if (std::optional<Opcode> op = opcodeForDeoptDescr(descr)) {
    return hirOpcodeName(*op);
  }
  switch (descr) {
    case DeoptDescr::kNone:
      return "";
    case DeoptDescr::kLoadGlobal:
      return "LOAD_GLOBAL: ";
    case DeoptDescr::kUnpackSequence:
      return "UNPACK_SEQUENCE";
    case DeoptDescr::kImportFromModule:
      return "IMPORT_FROM module: ";
    case DeoptDescr::kImportFrom:
      return "IMPORT_FROM: ";
    case DeoptDescr::kImportName:
      return "IMPORT_NAME: __import__";
    case DeoptDescr::kImportNameFull:
      return "IMPORT_NAME full: ";
    case DeoptDescr::kImportNameReturned:
      return "IMPORT_NAME returned: ";
    case DeoptDescr::kFuncCodeSwap:
      return "func_code swap";
    case DeoptDescr::kSplitDictDeoptPatcher:
      return "SplitDictDeoptPatcher";
    case DeoptDescr::kDictValuesCheck:
      return "dict values check";
    case DeoptDescr::kMemberDescriptorAttribute:
      return "member descriptor attribute";
    case DeoptDescr::kPropertyAttribute:
      return "property attribute";
    case DeoptDescr::kGenericDescriptorAttribute:
      return "generic descriptor attribute";
    case DeoptDescr::kTpDescrGetSet:
      return "tp_descr_get/tp_descr_set";
    case DeoptDescr::kPythonMethod:
      return "Python method";
    case DeoptDescr::kInlineValuesValid:
      return "inline values are valid";
    case DeoptDescr::kTypeCall:
      return "type call";
    default:
      break;
  }
  JIT_ABORT("Unknown DeoptDescr {}", static_cast<int>(descr));
}

bool deoptDescrHasName(DeoptDescr descr) {
  switch (descr) {
    case DeoptDescr::kLoadGlobal:
    case DeoptDescr::kImportFromModule:
    case DeoptDescr::kImportFrom:
    case DeoptDescr::kImportNameFull:
    case DeoptDescr::kImportNameReturned:
      return true;
    default:
      return false;
  }
}

std::string deoptDescrString(DeoptDescr descr, BorrowedRef<> name) {
  JIT_CHECK(descr != DeoptDescr::kNone, "kNone has no description prefix");
  std::string result{deoptDescrPrefix(descr)};
  if (deoptDescrHasName(descr)) {
    const char* utf8 = name != nullptr ? PyUnicode_AsUTF8(name) : nullptr;
    if (utf8 == nullptr) {
      PyErr_Clear();
      utf8 = "<unknown>";
    }
    result += utf8;
  }
  return result;
}

DeoptBase::DeoptBase(Opcode op)
    : LiveValuesBase(op), descr_{deoptDescrForOpcode(op)} {}

DeoptBase::DeoptBase(Opcode op, const FrameState& frame)
    : LiveValuesBase(op), descr_{deoptDescrForOpcode(op)} {
  setFrameState(frame);
}

DeoptBase::DeoptBase(const DeoptBase& other)
    : LiveValuesBase(other),
      guilty_reg_{other.guiltyReg()},
      nonce_{other.nonce()},
      descr_{other.descr()},
      descr_name_{other.descrName()} {
  if (FrameState* copy_fs = other.frameState()) {
    setFrameState(std::make_unique<FrameState>(*copy_fs));
  }
}

DeoptBase* DeoptBase::asDeoptBase() {
  return this;
}

const DeoptBase* DeoptBase::asDeoptBase() const {
  return this;
}

CallSiteLiveValuesBase::CallSiteLiveValuesBase(Opcode op)
    : LiveValuesBase(op) {}

CallSiteLiveValuesBase::CallSiteLiveValuesBase(
    const CallSiteLiveValuesBase& other)
    : LiveValuesBase(other) {}

CallSiteLiveValuesBase* CallSiteLiveValuesBase::asCallSiteLiveValuesBase() {
  return this;
}

const CallSiteLiveValuesBase* CallSiteLiveValuesBase::asCallSiteLiveValuesBase()
    const {
  return this;
}

bool DeoptBase::visitUses(const std::function<bool(Register*&)>& func) {
  if (!LiveValuesBase::visitUses(func)) {
    return false;
  }
  if (auto fs = frameState()) {
    if (!fs->visitUses(func)) {
      return false;
    }
  }
  if (guilty_reg_ != nullptr) {
    if (!func(guilty_reg_)) {
      return false;
    }
  }
  return true;
}

void DeoptBase::setFrameState(std::unique_ptr<FrameState> state) {
  frame_state_ = std::move(state);
}

void DeoptBase::setFrameState(const FrameState& state) {
  frame_state_ = std::make_unique<FrameState>(state);
}

FrameState* DeoptBase::frameState() const {
  return frame_state_.get();
}

std::unique_ptr<FrameState> DeoptBase::takeFrameState() {
  return std::move(frame_state_);
}

int DeoptBase::nonce() const {
  return nonce_;
}

void DeoptBase::setNonce(int nonce) {
  nonce_ = nonce;
}

DeoptDescr DeoptBase::descr() const {
  return descr_;
}

BorrowedRef<> DeoptBase::descrName() const {
  return descr_name_;
}

void DeoptBase::setDescr(DeoptDescr descr) {
  descr_ = descr;
  descr_name_ = nullptr;
}

void DeoptBase::setDescr(
    DeoptDescr descr,
    BorrowedRef<> name,
    Environment& env) {
  JIT_CHECK(
      deoptDescrHasName(descr),
      "description kind {} takes no name",
      deoptDescrPrefix(descr));
  JIT_CHECK(name != nullptr, "description name must not be null");
  // Record the borrowed name in the environment so it is forwarded to
  // the CodeRuntime, which keeps it alive for as long as the compiled
  // code (and the DeoptMetadata copied from this instruction) can
  // render it, even if the owning code object goes away first.
  env.addReference(name);
  descr_ = descr;
  descr_name_ = name;
}

std::string DeoptBase::descrString() const {
  return deoptDescrString(descr_, descr_name_);
}

Register* DeoptBase::guiltyReg() const {
  return guilty_reg_;
}

void DeoptBase::setGuiltyReg(Register* reg) {
  guilty_reg_ = reg;
}

std::string_view CallCFunc::funcName() const {
  switch (func_) {
#define FUNC_NAME(V, ...) \
  case Func::k##V:        \
    return #V;
    CallCFunc_FUNCS(FUNC_NAME)
#undef FUNC_NAME
        default : break;
  }
  return "<unknown CallCFunc>";
}

void Phi::setArgs(const std::unordered_map<BasicBlock*, Register*>& args) {
  // Can't resize a phi, the operands have already been allocated inline.
  JIT_THROW_IF(
      numOperands() != args.size(),
      "Trying to update phi with {} arguments to one with {} arguments",
      numOperands(),
      args.size());

  basic_blocks_.clear();
  basic_blocks_.reserve(args.size());

  for (auto& kv : args) {
    basic_blocks_.push_back(kv.first);
  }

  std::ranges::sort(basic_blocks_, {}, &BasicBlock::id);

  std::size_t i = 0;
  for (auto& block : basic_blocks_) {
    auto args_iter = args.find(block);
    JIT_THROW_IF(
        args_iter == args.end(),
        "Setting args for phi, block {} not found in input map",
        block->id);
    operandAt(i) = args_iter->second;
    i++;
  }
}

void Phi::setArgs(std::span<std::tuple<BasicBlock*, Register*>> args) {
  // Can't resize a phi, the operands have already been allocated inline.
  JIT_THROW_IF(
      numOperands() != args.size(),
      "Trying to update phi with {} arguments to one with {} arguments",
      numOperands(),
      args.size());

  JIT_DCHECK(
      std::ranges::is_sorted(
          args,
          [](const auto& a, const auto& b) {
            return std::get<0>(a)->id < std::get<0>(b)->id;
          }),
      "Phi must be created with a (block,value) list sorted by block ID");

  basic_blocks_.clear();
  basic_blocks_.reserve(args.size());

  for (size_t i = 0; i < args.size(); ++i) {
    basic_blocks_.push_back(std::get<0>(args[i]));
    operandAt(i) = std::get<1>(args[i]);
  }
}

std::size_t Phi::blockIndex(const BasicBlock* block) const {
  auto it = std::lower_bound(
      basic_blocks_.begin(), basic_blocks_.end(), block, [](auto b1, auto b2) {
        return b1->id < b2->id;
      });
  JIT_DCHECK(it != basic_blocks_.end(), "Bad CFG");
  JIT_DCHECK(*it == block, "Bad CFG");
  return std::distance(basic_blocks_.begin(), it);
}

void Phi::replacePredecessor(BasicBlock* old_pred, BasicBlock* new_pred) {
  auto it = std::lower_bound(
      basic_blocks_.begin(),
      basic_blocks_.end(),
      old_pred->id,
      [](auto block, int id) { return block->id < id; });
  if (it == basic_blocks_.end() || *it != old_pred) {
    return;
  }

  std::size_t i = std::distance(basic_blocks_.begin(), it);
  Register* value = getOperand(i);

  // Move the updated pair left until block IDs are sorted.
  while (i > 0 && new_pred->id < basic_blocks_[i - 1]->id) {
    basic_blocks_[i] = basic_blocks_[i - 1];
    operandAt(i) = getOperand(i - 1);
    --i;
  }

  // Move the updated pair right until block IDs are sorted.
  while (i + 1 < basic_blocks_.size() &&
         basic_blocks_[i + 1]->id < new_pred->id) {
    basic_blocks_[i] = basic_blocks_[i + 1];
    operandAt(i) = getOperand(i + 1);
    ++i;
  }

  basic_blocks_[i] = new_pred;
  operandAt(i) = value;
}

Edge::Edge(const Edge& other) {
  setFrom(other.from_);
  setTo(other.to_);
}

Edge::~Edge() {
  setFrom(nullptr);
  setTo(nullptr);
}

BasicBlock* Edge::from() const {
  return from_;
}

BasicBlock* Edge::to() const {
  return to_;
}

void Edge::setFrom(BasicBlock* new_from) {
  if (from_) {
    from_->out_edges_.erase(this);
  }
  if (new_from) {
    new_from->out_edges_.insert(this);
  }
  from_ = new_from;
}

void Edge::setTo(BasicBlock* new_to) {
  if (to_) {
    to_->in_edges_.erase(this);
  }
  if (new_to) {
    new_to->in_edges_.insert(this);
  }
  to_ = new_to;
}

void* Instr::allocate(std::size_t fixed_size, std::size_t num_operands) {
  auto variable_size = num_operands * kPointerSize;
  char* ptr = static_cast<char*>(
      calloc(variable_size + fixed_size + sizeof(std::size_t), 1));
  ptr += variable_size;
  *reinterpret_cast<size_t*>(ptr) = num_operands;
  ptr += sizeof(std::size_t);
  return ptr;
}

void* Instr::operator new(std::size_t count, void* ptr) {
  return ::operator new(count, ptr);
}

void Instr::operator delete(void* ptr) {
  auto instr = static_cast<Instr*>(ptr);
  free(instr->base());
}

Instr::Instr(Opcode opcode) : opcode_{opcode} {}

Instr::Instr(const Instr& other)
    : opcode_(other.opcode()),
      bytecode_offset_{other.bytecodeOffset()},
      outputs_{other.outputs_} {}

std::string_view Instr::opname() const {
  return hirOpcodeName(opcode());
}

std::size_t Instr::numOperands() const {
  return *(reinterpret_cast<const std::size_t*>(this) - 1);
}

Register* Instr::getOperand(std::size_t i) const {
  return const_cast<Instr*>(this)->operandAt(i);
}

std::span<Register* const> Instr::getOperands() const {
  return {operands(), numOperands()};
}

void Instr::setOperand(std::size_t i, Register* reg) {
  operandAt(i) = reg;
}

bool Instr::visitUses(const std::function<bool(Register*&)>& func) {
  auto num_uses = numOperands();
  for (std::size_t i = 0; i < num_uses; i++) {
    if (!func(operandAt(i))) {
      return false;
    }
  }
  return true;
}

bool Instr::visitUses(const std::function<bool(Register*)>& func) const {
  return const_cast<Instr*>(this)->visitUses(
      [&func](Register*& reg) { return func(reg); });
}

bool Instr::uses(Register* needle) const {
  bool found = false;
  visitUses([&](const Register* reg) {
    if (reg == needle) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

void Instr::replaceUsesOf(Register* orig, Register* replacement) {
  visitUses([&](Register*& reg) {
    if (reg == orig) {
      reg = replacement;
    }
    return true;
  });
}

Register* Instr::output(std::size_t i) const {
  size_t total_outputs = hir::numOutputs(opcode());
  JIT_THROW_IF(
      i >= total_outputs,
      "{} cannot get output {} (total: {})",
      opname(),
      i,
      total_outputs);
  return outputs_[i];
}

void Instr::setOutput(Register* dst) {
  setOutput(0, dst);
}

std::size_t Instr::numOutputs() const {
  return std::ranges::count_if(
      outputs_, [](const Register* reg) { return reg != nullptr; });
}

void Instr::setOutput(std::size_t i, Register* dst) {
  size_t total_outputs = hir::numOutputs(opcode());
  JIT_THROW_IF(
      i >= total_outputs,
      "{} cannot set output {} (total: {})",
      opname(),
      i,
      total_outputs);
  JIT_THROW_IF(
      i > 0 && dst != nullptr && outputs_[i - 1] == nullptr,
      "Output {} of {} set before output {}",
      i,
      opname(),
      i - 1);
  JIT_THROW_IF(
      dst == nullptr && i + 1 < total_outputs && outputs_[i + 1] != nullptr,
      "Cannot clear output {} of {} while output {} is set",
      i,
      opname(),
      i + 1);

  Register*& slot = outputs_[i];
  if (slot != nullptr) {
    slot->setInstr(nullptr);
  }
  if (dst != nullptr) {
    dst->setInstr(this);
  }
  slot = dst;
}

std::span<Register*> Instr::outputs() {
  return {outputs_.data(), numOutputs()};
}

std::span<Register* const> Instr::outputs() const {
  return const_cast<Instr*>(this)->outputs();
}

bool Instr::isTerminator() const {
  switch (opcode()) {
    case Opcode::kBranch:
    case Opcode::kDeopt:
    case Opcode::kCondBranch:
    case Opcode::kCondBranchIterNotDone:
    case Opcode::kCondBranchCheckType:
    case Opcode::kRaise:
    case Opcode::kRaiseUnhandled:
    case Opcode::kRaiseAwaitableError:
    case Opcode::kRaiseStatic:
    case Opcode::kReturn:
    case Opcode::kUnreachable:
      return true;
    default:
      return false;
  }
}

std::size_t Instr::numEdges() const {
  return edges().size();
}

Edge* Instr::edge(std::size_t i) {
  return const_cast<Edge*>(const_cast<const Instr*>(this)->edge(i));
}

const Edge* Instr::edge(std::size_t i) const {
  auto es = edges();
  JIT_CHECK(
      i < es.size(),
      "Trying to access edge {} of {} but it only has {}",
      i,
      opname(),
      es.size());
  return &es[i];
}

std::span<const Edge> Instr::edges() const {
  return {};
}

BasicBlock* Instr::successor(std::size_t i) const {
  return edge(i)->to();
}

void Instr::setSuccessor(std::size_t i, BasicBlock* to) {
  edge(i)->setTo(to);
}

bool Instr::isReplayable() const {
  switch (opcode()) {
    case Opcode::kAssign:
    case Opcode::kAtQuiescentState:
    case Opcode::kBitCast:
    case Opcode::kBuildString:
    case Opcode::kCast:
    case Opcode::kCheckErrOccurred:
    case Opcode::kCheckExc:
    case Opcode::kCheckField:
    case Opcode::kCheckFreevar:
    case Opcode::kCheckNeg:
    case Opcode::kCheckSequenceBounds:
    case Opcode::kCheckVar:
    case Opcode::kCIntToCBool:
    case Opcode::kDoubleBinaryOp:
    case Opcode::kFormatValue:
    case Opcode::kFormatWithSpec:
    case Opcode::kGuard:
    case Opcode::kGuardIs:
    case Opcode::kGuardType:
    case Opcode::kHintType:
    case Opcode::kIndexUnbox:
    case Opcode::kIntBinaryOp:
    case Opcode::kPrimitiveConvert:
    case Opcode::kIsCompactLong:
    case Opcode::kIsNegativeAndErrOccurred:
    case Opcode::kLoadArg:
    case Opcode::kLoadArrayItem:
    case Opcode::kLoadCellItem:
    case Opcode::kLoadConst:
    case Opcode::kLoadCurrentFunc:
    case Opcode::kLoadFrame:
    case Opcode::kLoadEvalBreaker:
    case Opcode::kLoadField:
    case Opcode::kLoadFieldAddress:
    case Opcode::kLoadRecompileCounterAddr:
    case Opcode::kLoadFunctionIndirect:
    case Opcode::kLoadGlobalCached:
    case Opcode::kLoadSplitDictItem:
    case Opcode::kLoadTupleItem:
    case Opcode::kLoadTypeAttrCacheEntryType:
    case Opcode::kLoadTypeAttrCacheEntryValue:
    case Opcode::kLoadTypeMethodCacheEntryType:
    case Opcode::kLoadTypeMethodCacheEntryValue:
    case Opcode::kLoadVarObjectSize:
    case Opcode::kLongCompare:
    case Opcode::kPrimitiveBox:
    case Opcode::kPrimitiveBoxBool:
    case Opcode::kPrimitiveCompare:
    case Opcode::kPrimitiveUnaryOp:
    case Opcode::kPrimitiveUnbox:
    case Opcode::kUnaryNot:
    case Opcode::kRaise:
    case Opcode::kRaiseUnhandled:
    case Opcode::kRaiseStatic:
    case Opcode::kProfileUseTypes:
    case Opcode::kRefineType:
    case Opcode::kTagIfDeferred:
    case Opcode::kStealCellItem:
    case Opcode::kUpdatePrevInstr:
    case Opcode::kUnicodeCompare:
    case Opcode::kUnicodeConcat:
    case Opcode::kUnicodeEqual:
    case Opcode::kUnicodeSubscr:
    case Opcode::kUseObj:
    case Opcode::kUseType: {
      return true;
    }
    case Opcode::kBatchDecref:
    case Opcode::kBeginInlinedFunction:
    case Opcode::kBinaryOp:
    case Opcode::kBranch:
    case Opcode::kBuildSlice:
    case Opcode::kBuildInterpolation:
    case Opcode::kBuildTemplate:
    case Opcode::kCallCFunc:
    case Opcode::kCallEx:
    case Opcode::kCallInd:
    case Opcode::kCallIntrinsic:
    case Opcode::kCallMethod:
    case Opcode::kCallStatic:
    case Opcode::kCallStaticRetVoid:
    case Opcode::kCompare:
    case Opcode::kCompareBool:
    case Opcode::kCondBranch:
    case Opcode::kCondBranchCheckType:
    case Opcode::kCondBranchIterNotDone:
    case Opcode::kConvertValue:
    case Opcode::kCopyDictWithoutKeys:
    case Opcode::kDecref:
    case Opcode::kDeleteAttr:
    case Opcode::kDeleteGlobal:
    case Opcode::kDeleteSubscr:
    case Opcode::kDeopt:
    case Opcode::kDeoptPatchpoint:
    case Opcode::kDictMerge:
    case Opcode::kDictSubscr:
    case Opcode::kLoadMappingArg:
    case Opcode::kLoadInd:
    case Opcode::kDictUpdate:
    case Opcode::kEagerImportName:
    case Opcode::kEndGeneratorFrame:
    case Opcode::kEndInlinedFunction:
    case Opcode::kFillTypeAttrCache:
    case Opcode::kFillTypeMethodCache:
    case Opcode::kFloatBinaryOp:
    case Opcode::kGetAIter:
    case Opcode::kGetANext:
    case Opcode::kGetIter:
    case Opcode::kGetLength:
    case Opcode::kGetTuple:
    case Opcode::kImportName:
    case Opcode::kImportFrom:
    case Opcode::kInPlaceOp:
    case Opcode::kIncref:
    case Opcode::kInitialYield:
    case Opcode::kClearFrameLocals:
    case Opcode::kInitFrameCellVars:
    case Opcode::kMaterializeFrameLocals:
    case Opcode::kInvokeIterNext:
    case Opcode::kInvokeStaticFunction:
    case Opcode::kIsInstance:
    case Opcode::kIsTruthy:
    case Opcode::kListAppend:
    case Opcode::kListExtend:
    case Opcode::kListSubscr:
    case Opcode::kLoadAttr:
    case Opcode::kLoadAttrSpecial:
    case Opcode::kLoadAttrSuper:
    case Opcode::kLoadGlobal:
    case Opcode::kLoadMethod:
    case Opcode::kLoadModuleAttrCached:
    case Opcode::kLoadModuleMethodCached:
    case Opcode::kLoadMethodSuper:
    case Opcode::kLoadSpecial:
    case Opcode::kLongBinaryOp:
    case Opcode::kInitListElements:
    case Opcode::kInitTupleElements:
    case Opcode::kMaterializeRef:
    case Opcode::kMakeCell:
    case Opcode::kMakeCheckedDict:
    case Opcode::kMakeCheckedList:
    case Opcode::kMakeDict:
    case Opcode::kMakeFunction:
    case Opcode::kMakeList:
    case Opcode::kMakeSet:
    case Opcode::kMakeTuple:
    case Opcode::kMakeTupleFromList:
    case Opcode::kMatchClass:
    case Opcode::kMatchKeys:
    case Opcode::kMergeSetUnpack:
    case Opcode::kPhi:
    case Opcode::kRaiseAwaitableError:
    case Opcode::kReturn:
    case Opcode::kRunPeriodicTasks:
    case Opcode::kSend:
    case Opcode::kSetCellItem:
    case Opcode::kSwapCellItem:
    case Opcode::kSetCurrentAwaiter:
    case Opcode::kSetDictItem:
    case Opcode::kSetSetItem:
    case Opcode::kSetUpdate:
    case Opcode::kSetFunctionAttr:
    case Opcode::kStoreField:
    case Opcode::kSnapshot:
    case Opcode::kStoreArrayItem:
    case Opcode::kStoreAttr:
    case Opcode::kStoreSubscr:
    case Opcode::kToBool:
    case Opcode::kTpAlloc:
    case Opcode::kUnaryOp:
    case Opcode::kUnicodeRepeat:
    case Opcode::kUnpackExToTuple:
    case Opcode::kReserveStack:
    case Opcode::kUnpackSequence:
    case Opcode::kUnreachable:
    case Opcode::kVectorCall:
    case Opcode::kYieldValue:
    case Opcode::kXDecref:
    case Opcode::kXIncref: {
      return false;
    }
  }
  JIT_ABORT("Bad opcode {}", static_cast<int>(opcode()));
}

void Instr::setBlock(BasicBlock* block) {
  block_ = block;
  if (isTerminator()) {
    for (std::size_t i = 0, n = numEdges(); i < n; ++i) {
      edge(i)->setFrom(block);
    }
  }
}

void Instr::insertBefore(Instr& instr) {
  JIT_THROW_IF(
      instr.block() == nullptr, "Inserting before unlinked instruction");
  instr.block()->insertBefore(instr, *this);
}

void Instr::insertAfter(Instr& instr) {
  JIT_THROW_IF(
      instr.block() == nullptr, "Inserting after unlinked instruction");
  instr.block()->insertAfter(instr, *this);
}

void Instr::replaceWith(Instr& instr) {
  JIT_THROW_IF(block_ == nullptr, "Replacing unlinked instruction");
  block()->replace(*this, instr);
}

void Instr::expandInto(const std::vector<Instr*>& expansion) {
  JIT_THROW_IF(block_ == nullptr, "Expanding unlinked instruction");
  block()->expand(*this, {expansion.data(), expansion.size()});
}

void Instr::link(BasicBlock* block) {
  JIT_CHECK(block_ == nullptr, "Instr is already linked");
  setBlock(block);
}

void Instr::unlink() {
  JIT_CHECK(block_ != nullptr, "Instr isn't linked");
  block_->remove(*this);
}

BasicBlock* Instr::block() const {
  return block_;
}

BCOffset Instr::bytecodeOffset() const {
  return bytecode_offset_;
}

void Instr::setBytecodeOffset(BCOffset off) {
  bytecode_offset_ = off;
}

void Instr::copyBytecodeOffset(const Instr& instr) {
  setBytecodeOffset(instr.bytecodeOffset());
}

const FrameState* Instr::getDominatingFrameState() const {
  if (block_ == nullptr) {
    return nullptr;
  }
  auto rend = block()->crend();
  auto it = block()->const_reverse_iterator_to(*this);
  for (it++; it != rend; it++) {
    if (it->isSnapshot()) {
      auto snapshot = static_cast<const Snapshot*>(&*it);
      return snapshot->frameState();
    }
    if (!it->isReplayable()) {
      return nullptr;
    }
  }
  return nullptr;
}

DeoptBase* Instr::asDeoptBase() {
  return nullptr;
}

const DeoptBase* Instr::asDeoptBase() const {
  return nullptr;
}

CallSiteLiveValuesBase* Instr::asCallSiteLiveValuesBase() {
  return nullptr;
}

const CallSiteLiveValuesBase* Instr::asCallSiteLiveValuesBase() const {
  return nullptr;
}

void* Instr::base() {
  return reinterpret_cast<char*>(this) - (numOperands() * kPointerSize) -
      sizeof(size_t);
}

Register** Instr::operands() {
  return static_cast<Register**>(base());
}

Register* const* Instr::operands() const {
  return const_cast<Instr*>(this)->operands();
}

Register*& Instr::operandAt(std::size_t i) {
  JIT_DCHECK(
      i < numOperands(),
      "Operand {} out of range for {} (max is {})",
      i,
      opname(),
      numOperands() - 1);
  return operands()[i];
}

std::span<const Edge> Branch::edges() const {
  return std::span{&edge_, 1};
}

std::span<const Edge> CondBranchBase::edges() const {
  // Depends on the struct layout.  We expect false_edge_ to follow immediately
  // after true_edge_.
  return std::span{&true_edge_, 2};
}

bool isLoadMethodBase(const Instr& instr) {
  return dynamic_cast<const LoadMethodBase*>(&instr) != nullptr;
}

bool isAnyLoadMethod(const Register& reg) {
  // The instruction defining reg, if reg is its primary output.
  auto primary_def = [](const Register* r) -> const Instr* {
    const Instr* def = r->instr();
    return def != nullptr && def->output() == r ? def : nullptr;
  };
  const Instr* instr = primary_def(&reg);
  if (instr == nullptr) {
    return false;
  }
  if (isLoadMethodBase(*instr) || instr->isLoadMethodSuper()) {
    return true;
  }
  if (!instr->isPhi() || instr->numOperands() != 2) {
    return false;
  }
  const Instr* arg1 = primary_def(instr->getOperand(0));
  const Instr* arg2 = primary_def(instr->getOperand(1));
  if (arg1 == nullptr || arg2 == nullptr) {
    return false;
  }
  return (arg1->isLoadTypeMethodCacheEntryValue() &&
          arg2->isFillTypeMethodCache()) ||
      (arg2->isLoadTypeMethodCacheEntryValue() &&
       arg1->isFillTypeMethodCache());
}

bool isPassthrough(const Instr& instr) {
  switch (instr.opcode()) {
    case Opcode::kAssign:
    case Opcode::kBitCast:
    case Opcode::kCheckErrOccurred:
    case Opcode::kCheckExc:
    case Opcode::kCheckField:
    case Opcode::kCheckFreevar:
    case Opcode::kCheckNeg:
    case Opcode::kCheckVar:
    case Opcode::kGuardIs:
    case Opcode::kGuardType:
    case Opcode::kRefineType:
    case Opcode::kTagIfDeferred:
    case Opcode::kUseObj:
    case Opcode::kUseType:
      return true;

    // Cast is pass-through except when we are casting to float, in which case
    // we may coerce an incoming int to a new float.
    case Opcode::kCast:
      return (static_cast<const Cast*>(&instr))->pytype() != &PyFloat_Type;

    case Opcode::kBinaryOp:
    case Opcode::kBuildSlice:
    case Opcode::kBuildString:
    case Opcode::kBuildInterpolation:
    case Opcode::kBuildTemplate:
    case Opcode::kCallCFunc:
    case Opcode::kCallEx:
    case Opcode::kCallInd:
    case Opcode::kCallIntrinsic:
    case Opcode::kCallMethod:
    case Opcode::kCallStatic:
    case Opcode::kLoadRecompileCounterAddr:
    case Opcode::kCallStaticRetVoid:
    case Opcode::kCheckSequenceBounds:
    case Opcode::kCIntToCBool:
    case Opcode::kCompare:
    case Opcode::kCompareBool:
    case Opcode::kConvertValue:
    case Opcode::kCopyDictWithoutKeys:
    case Opcode::kDictMerge:
    case Opcode::kDictSubscr:
    case Opcode::kLoadMappingArg:
    case Opcode::kDictUpdate:
    case Opcode::kDoubleBinaryOp:
    case Opcode::kEagerImportName:
    case Opcode::kFillTypeAttrCache:
    case Opcode::kFillTypeMethodCache:
    case Opcode::kFloatBinaryOp:
    case Opcode::kFormatValue:
    case Opcode::kFormatWithSpec:
    case Opcode::kGetAIter:
    case Opcode::kGetANext:
    case Opcode::kGetIter:
    case Opcode::kGetLength:
    case Opcode::kGetTuple:
    case Opcode::kImportFrom:
    case Opcode::kImportName:
    case Opcode::kInPlaceOp:
    case Opcode::kIndexUnbox:
    case Opcode::kInitialYield:
    case Opcode::kIntBinaryOp:
    case Opcode::kPrimitiveConvert:
    case Opcode::kInvokeIterNext:
    case Opcode::kInvokeStaticFunction:
    case Opcode::kIsCompactLong:
    case Opcode::kIsInstance:
    case Opcode::kIsNegativeAndErrOccurred:
    case Opcode::kIsTruthy:
    case Opcode::kListAppend:
    case Opcode::kListExtend:
    case Opcode::kListSubscr:
    case Opcode::kLoadArg:
    case Opcode::kLoadArrayItem:
    case Opcode::kLoadAttr:
    case Opcode::kLoadAttrSpecial:
    case Opcode::kLoadAttrSuper:
    case Opcode::kLoadCellItem:
    case Opcode::kLoadConst:
    case Opcode::kLoadCurrentFunc:
    case Opcode::kLoadFrame:
    case Opcode::kLoadEvalBreaker:
    case Opcode::kLoadField:
    case Opcode::kLoadFieldAddress:
    case Opcode::kLoadFunctionIndirect:
    case Opcode::kLoadGlobal:
    case Opcode::kLoadGlobalCached:
    case Opcode::kLoadInd:
    case Opcode::kLoadMethod:
    case Opcode::kLoadMethodSuper:
    case Opcode::kLoadSpecial:
    case Opcode::kLoadModuleAttrCached:
    case Opcode::kLoadModuleMethodCached:
    case Opcode::kLoadSplitDictItem:
    case Opcode::kLoadTupleItem:
    case Opcode::kLoadTypeAttrCacheEntryType:
    case Opcode::kLoadTypeAttrCacheEntryValue:
    case Opcode::kLoadTypeMethodCacheEntryType:
    case Opcode::kLoadTypeMethodCacheEntryValue:
    case Opcode::kLoadVarObjectSize:
    case Opcode::kMaterializeRef:
    case Opcode::kLongBinaryOp:
    case Opcode::kLongCompare:
    case Opcode::kMakeCell:
    case Opcode::kMakeCheckedDict:
    case Opcode::kMakeCheckedList:
    case Opcode::kMakeDict:
    case Opcode::kMakeFunction:
    case Opcode::kMakeList:
    case Opcode::kMakeSet:
    case Opcode::kMakeTuple:
    case Opcode::kMakeTupleFromList:
    case Opcode::kMatchClass:
    case Opcode::kMatchKeys:
    case Opcode::kMergeSetUnpack:
    case Opcode::kPhi:
    case Opcode::kPrimitiveBox:
    case Opcode::kPrimitiveBoxBool:
    case Opcode::kPrimitiveCompare:
    case Opcode::kPrimitiveUnaryOp:
    case Opcode::kPrimitiveUnbox:
    case Opcode::kUnaryNot:
    case Opcode::kRunPeriodicTasks:
    case Opcode::kSend:
    case Opcode::kSetCurrentAwaiter:
    case Opcode::kSetDictItem:
    case Opcode::kSetSetItem:
    case Opcode::kSetUpdate:
    case Opcode::kStealCellItem:
    case Opcode::kSwapCellItem:
    case Opcode::kStoreArrayItem:
    case Opcode::kStoreAttr:
    case Opcode::kStoreSubscr:
    case Opcode::kToBool:
    case Opcode::kTpAlloc:
    case Opcode::kUnaryOp:
    case Opcode::kUnicodeCompare:
    case Opcode::kUnicodeConcat:
    case Opcode::kUnicodeEqual:
    case Opcode::kUnicodeRepeat:
    case Opcode::kUnicodeSubscr:
    case Opcode::kUnpackExToTuple:
    case Opcode::kReserveStack:
    case Opcode::kUnpackSequence:
    case Opcode::kVectorCall:
    case Opcode::kYieldValue:
      return false;

    case Opcode::kBatchDecref:
    case Opcode::kBeginInlinedFunction:
    case Opcode::kBranch:
    case Opcode::kAtQuiescentState:
    case Opcode::kCondBranch:
    case Opcode::kCondBranchCheckType:
    case Opcode::kCondBranchIterNotDone:
    case Opcode::kDecref:
    case Opcode::kDeleteAttr:
    case Opcode::kDeleteGlobal:
    case Opcode::kDeleteSubscr:
    case Opcode::kDeopt:
    case Opcode::kDeoptPatchpoint:
    case Opcode::kEndGeneratorFrame:
    case Opcode::kEndInlinedFunction:
    case Opcode::kGuard:
    case Opcode::kHintType:
    case Opcode::kIncref:
    case Opcode::kClearFrameLocals:
    case Opcode::kInitFrameCellVars:
    case Opcode::kMaterializeFrameLocals:
    case Opcode::kInitListElements:
    case Opcode::kInitTupleElements:
    case Opcode::kRaise:
    case Opcode::kRaiseUnhandled:
    case Opcode::kRaiseAwaitableError:
    case Opcode::kRaiseStatic:
    case Opcode::kProfileUseTypes:
    case Opcode::kReturn:
    case Opcode::kSetCellItem:
    case Opcode::kSetFunctionAttr:
    case Opcode::kSnapshot:
    case Opcode::kStoreField:
    case Opcode::kUpdatePrevInstr:
    case Opcode::kUnreachable:
    case Opcode::kXDecref:
    case Opcode::kXIncref:
      JIT_ABORT("Opcode {} has no output", instr.opname());
  }
  JIT_ABORT("Bad opcode {}", static_cast<int>(instr.opcode()));
}

Register* modelReg(Register* reg) {
  auto orig_reg = reg;
  // Even though GuardIs is a passthrough, it verifies that a runtime value is a
  // specific object, breaking the dependency on the instruction that produced
  // the runtime value
  while (isPassthrough(*reg->instr()) && !(reg->instr()->isGuardIs())) {
    reg = reg->instr()->getOperand(0);
    JIT_DCHECK(reg != orig_reg, "Hit cycle while looking for model reg");
  }
  return reg;
}

BasicBlock::BasicBlock(int id) : id{id} {}

BasicBlock::~BasicBlock() {
  JIT_DCHECK(
      in_edges_.empty(), "Attempt to destroy a block with in-edges, {}", id);
  clear();
  JIT_DCHECK(
      out_edges_.empty(), "out_edges not empty after deleting all instrs");
}

Instr* BasicBlock::append(Instr* instr) {
  instrs_.pushBack(*instr);
  instr->link(this);
  return instr;
}

void BasicBlock::remove(Instr& instr) {
  JIT_THROW_IF(
      instr.block() != this, "Removing instr but it isn't in this block");
  instrs_.remove(instr);
  instr.setBlock(nullptr);
}

void BasicBlock::retargetPreds(BasicBlock* target) {
  JIT_THROW_IF(target == this, "Can't retarget to self");
  for (auto it = in_edges_.begin(); it != in_edges_.end();) {
    auto edge = *it;
    ++it;
    const_cast<Edge*>(edge)->setTo(target);
  }
}

void BasicBlock::becomeUnreachable() {
  // Collect all branches leading to this block.  Has to be a set in case a
  // predecessor block has more than one edge leading to this block, such as
  // `CondBranch C, B1, B1`.
  std::unordered_set<Instr*> pred_branches;
  pred_branches.reserve(in_edges_.size());
  for (const Edge* edge : in_edges_) {
    BasicBlock* predecessor = edge->from();
    pred_branches.emplace(predecessor->getTerminator());
  }

  for (Instr* branch : pred_branches) {
    switch (branch->opcode()) {
      case Opcode::kBranch:
        branch->replaceWith(*Unreachable::create());
        break;
      case Opcode::kCondBranch:
      case Opcode::kCondBranchCheckType:
      case Opcode::kCondBranchIterNotDone: {
        // Find the other successor that doesn't match this block.
        BasicBlock* target = nullptr;
        for (size_t i = 0; i < 2; ++i) {
          if (branch->successor(i) == this) {
            target = branch->successor(1 - i);
            break;
          }
        }

        JIT_THROW_IF(
            target == nullptr,
            "Expecting branch {} to have {} in successor list [{}, {}]",
            branch->opname(),
            id,
            branch->successor(0)->id,
            branch->successor(1)->id);

        // Handle case where conditional branch had this block as both
        // successors.
        if (target != this) {
          branch->replaceWith(*Branch::create(target));
        } else {
          branch->replaceWith(*Unreachable::create());
        }

        break;
      }
      default:
        JIT_THROW(
            "Unexpected branch instruction {} in block {}",
            branch->opname(),
            id);
    }

    delete branch;
  }

  JIT_THROW_IF(
      in_edges_.size() != 0,
      "Made block {} unreachable, but it still has in edges",
      id);
}

void BasicBlock::push_front(Instr* instr) {
  instrs_.pushFront(*instr);
  instr->link(this);
}

Instr* BasicBlock::pop_front() {
  Instr* result = &(instrs_.extractFront());
  result->setBlock(nullptr);
  return result;
}

void BasicBlock::insertBefore(Instr& existing, Instr& new_instr) {
  JIT_THROW_IF(existing.block() != this, "Existing instr isn't in this block");
  insert(&new_instr, instrs_.iterator_to(existing));
}

void BasicBlock::insertAfter(Instr& existing, Instr& new_instr) {
  JIT_THROW_IF(existing.block() != this, "Existing instr isn't in this block");
  insert(&new_instr, std::next(instrs_.iterator_to(existing)));
}

void BasicBlock::replace(Instr& existing, Instr& new_instr) {
  insertBefore(existing, new_instr);
  new_instr.setBytecodeOffset(existing.bytecodeOffset());
  remove(existing);
}

void BasicBlock::expand(Instr& existing, std::span<Instr* const> expansion) {
  Instr* last = &existing;
  for (Instr* new_instr : expansion) {
    insertAfter(*last, *new_instr);
    new_instr->setBytecodeOffset(existing.bytecodeOffset());
    last = new_instr;
  }
  remove(existing);
}

void BasicBlock::insert(Instr* instr, Instr::List::iterator it) {
  // If the instruction doesn't come with a bytecode offset, try to take one
  // from an adjacent instruction.
  if (instr->bytecodeOffset() == -1) {
    if (it != instrs_.begin()) {
      instr->setBytecodeOffset(std::prev(it)->bytecodeOffset());
    } else if (it != instrs_.end()) {
      instr->setBytecodeOffset(it->bytecodeOffset());
    }
  }

  instrs_.insert(*instr, it);
  instr->link(this);
}

BasicBlock* BasicBlock::successor(std::size_t i) const {
  return getTerminator()->successor(i);
}

void BasicBlock::setSuccessor(std::size_t i, BasicBlock* succ) {
  getTerminator()->setSuccessor(i, succ);
}

void BasicBlock::clear() {
  while (!instrs_.isEmpty()) {
    Instr* instr = &(instrs_.extractFront());
    delete instr;
  }
}

bool BasicBlock::empty() const {
  return instrs_.isEmpty();
}

size_t BasicBlock::size() const {
  return instrs_.size();
}

Instr& BasicBlock::front() {
  return instrs_.front();
}

const Instr& BasicBlock::front() const {
  return instrs_.front();
}

Instr& BasicBlock::back() {
  return instrs_.back();
}

const Instr& BasicBlock::back() const {
  return instrs_.back();
}

Instr::List::iterator BasicBlock::iterator_to(Instr& instr) {
  return instrs_.iterator_to(instr);
}

Instr::List::const_iterator BasicBlock::const_iterator_to(
    const Instr& instr) const {
  return instrs_.const_iterator_to(instr);
}

Instr::List::iterator BasicBlock::begin() {
  return instrs_.begin();
}

Instr::List::const_iterator BasicBlock::begin() const {
  return instrs_.begin();
}

Instr::List::iterator BasicBlock::end() {
  return instrs_.end();
}

Instr::List::const_iterator BasicBlock::end() const {
  return instrs_.end();
}

Instr::List::reverse_iterator BasicBlock::reverse_iterator_to(Instr& instr) {
  return instrs_.reverse_iterator_to(instr);
}

Instr::List::const_reverse_iterator BasicBlock::const_reverse_iterator_to(
    const Instr& instr) const {
  return instrs_.const_reverse_iterator_to(instr);
}

Instr::List::reverse_iterator BasicBlock::rbegin() {
  return instrs_.rbegin();
}

Instr::List::const_reverse_iterator BasicBlock::rbegin() const {
  return instrs_.rbegin();
}

Instr::List::reverse_iterator BasicBlock::rend() {
  return instrs_.rend();
}

Instr::List::const_reverse_iterator BasicBlock::rend() const {
  return instrs_.rend();
}

Instr::List::const_reverse_iterator BasicBlock::crend() const {
  return instrs_.crend();
}

Instr* BasicBlock::getTerminator() {
  if (instrs_.isEmpty()) {
    return nullptr;
  }
  return &instrs_.back();
}

const Instr* BasicBlock::getTerminator() const {
  return const_cast<BasicBlock*>(this)->getTerminator();
}

const std::unordered_set<const Edge*>& BasicBlock::inEdges() const {
  return in_edges_;
}

const std::unordered_set<const Edge*>& BasicBlock::outEdges() const {
  return out_edges_;
}

Snapshot* BasicBlock::entrySnapshot() {
  for (auto& instr : instrs_) {
    if (instr.isPhi()) {
      continue;
    }
    if (instr.isSnapshot()) {
      return static_cast<Snapshot*>(&instr);
    }
    return nullptr;
  }
  return nullptr;
}

void BasicBlock::fixupPhis(BasicBlock* old_pred, BasicBlock* new_pred) {
  // This won't work correctly if this block has two incoming edges from the
  // same block, but we already can't handle that correctly with our current Phi
  // setup.

  forEachPhi([&](Phi& phi) { phi.replacePredecessor(old_pred, new_pred); });
}

void BasicBlock::removePhiPredecessor(BasicBlock* old_pred) {
  for (auto it = instrs_.begin(); it != instrs_.end();) {
    auto& instr = *it;
    ++it;
    if (!instr.isPhi()) {
      break;
    }

    auto phi = static_cast<Phi*>(&instr);
    auto num_operands = phi->numOperands();
    std::vector<std::tuple<BasicBlock*, Register*>> args;
    args.reserve(num_operands);
    for (size_t i = 0; i < num_operands; ++i) {
      BasicBlock* block = phi->basicBlocks()[i];
      if (block != old_pred) {
        args.emplace_back(block, phi->getOperand(i));
      }
    }
    phi->replaceWith(*Phi::create(phi->output(), args));
    delete phi;
  }
}

namespace {

template <typename Op>
constexpr Op parseOpName(
    std::string_view name,
    std::span<const std::string_view> op_names,
    std::string_view op_type) {
  auto it = std::ranges::find(op_names, name);
  if (it != op_names.end()) {
    return static_cast<Op>(it - op_names.begin());
  }
  JIT_ABORT("Invalid {} '{}'", op_type, name);
}

} // namespace

constexpr std::array<std::string_view, kNumCompareOps> kCompareOpNames = {
#define OP_STR(NAME) #NAME,
    FOREACH_COMPARE_OP(OP_STR)
#undef OP_STR
};

std::string_view GetCompareOpName(CompareOp op) {
  return kCompareOpNames[static_cast<int>(op)];
}

CompareOp ParseCompareOpName(std::string_view name) {
  return parseOpName<CompareOp>(name, kCompareOpNames, "CompareOp");
}

constexpr std::array<std::string_view, kNumPrimitiveCompareOps>
    kPrimitiveCompareOpNames = {
#define OP_STR(NAME) #NAME,
        FOREACH_PRIMITIVE_COMPARE_OP(OP_STR)
#undef OP_STR
};

std::string_view GetPrimitiveCompareOpName(PrimitiveCompareOp op) {
  return kPrimitiveCompareOpNames[static_cast<int>(op)];
}

PrimitiveCompareOp ParsePrimitiveCompareOpName(std::string_view name) {
  return parseOpName<PrimitiveCompareOp>(
      name, kPrimitiveCompareOpNames, "PrimitiveCompareOp");
}

std::optional<PrimitiveCompareOp> toPrimitiveCompareOp(CompareOp op) {
  switch (op) {
    case CompareOp::kLessThan:
      return PrimitiveCompareOp::kLessThan;
    case CompareOp::kLessThanEqual:
      return PrimitiveCompareOp::kLessThanEqual;
    case CompareOp::kLessThanUnsigned:
      return PrimitiveCompareOp::kLessThanUnsigned;
    case CompareOp::kLessThanEqualUnsigned:
      return PrimitiveCompareOp::kLessThanEqualUnsigned;
    case CompareOp::kEqual:
      return PrimitiveCompareOp::kEqual;
    case CompareOp::kNotEqual:
      return PrimitiveCompareOp::kNotEqual;
    case CompareOp::kGreaterThan:
      return PrimitiveCompareOp::kGreaterThan;
    case CompareOp::kGreaterThanEqual:
      return PrimitiveCompareOp::kGreaterThanEqual;
    case CompareOp::kGreaterThanUnsigned:
      return PrimitiveCompareOp::kGreaterThanUnsigned;
    case CompareOp::kGreaterThanEqualUnsigned:
      return PrimitiveCompareOp::kGreaterThanEqualUnsigned;
    default:
      return std::nullopt;
  }
}

constexpr std::array<std::string_view, kNumBinaryOpKinds> kBinaryOpNames = {
#define OP_STR(NAME) #NAME,
    FOREACH_BINARY_OP_KIND(OP_STR)
#undef OP_STR
};

std::string_view GetBinaryOpName(BinaryOpKind op) {
  return kBinaryOpNames[static_cast<int>(op)];
}

BinaryOpKind ParseBinaryOpName(std::string_view name) {
  return parseOpName<BinaryOpKind>(name, kBinaryOpNames, "BinaryOpKind");
}

constexpr std::array<std::string_view, kNumUnaryOpKinds> kUnaryOpNames = {
#define OP_STR(NAME) #NAME,
    FOREACH_UNARY_OP_KIND(OP_STR)
#undef OP_STR
};

std::string_view GetUnaryOpName(UnaryOpKind op) {
  return kUnaryOpNames[static_cast<int>(op)];
}

UnaryOpKind ParseUnaryOpName(std::string_view name) {
  return parseOpName<UnaryOpKind>(name, kUnaryOpNames, "UnaryOpKind");
}

constexpr std::array<std::string_view, kNumPrimitiveUnaryOpKinds>
    kPrimitiveUnaryOpNames = {
#define OP_STR(NAME) #NAME,
        FOREACH_PRIMITIVE_UNARY_OP_KIND(OP_STR)
#undef OP_STR
};

std::string_view GetPrimitiveUnaryOpName(PrimitiveUnaryOpKind op) {
  return kPrimitiveUnaryOpNames[static_cast<int>(op)];
}

PrimitiveUnaryOpKind ParsePrimitiveUnaryOpName(std::string_view name) {
  return parseOpName<PrimitiveUnaryOpKind>(
      name, kPrimitiveUnaryOpNames, "PrimitiveUnaryOpKind");
}

// NB: This needs to be in the order that the values appear in the InPlaceOpKind
// enum
constexpr std::array<std::string_view, kNumInPlaceOpKinds> kInPlaceOpNames = {
#define OP_STR(NAME) #NAME,
    FOREACH_INPLACE_OP_KIND(OP_STR)
#undef OP_STR
};

std::string_view GetInPlaceOpName(InPlaceOpKind op) {
  return kInPlaceOpNames[static_cast<int>(op)];
}

InPlaceOpKind ParseInPlaceOpName(std::string_view name) {
  return parseOpName<InPlaceOpKind>(name, kInPlaceOpNames, "InPlaceOpKind");
}

BinaryOpKind toBinaryOpKind(InPlaceOpKind op) {
  switch (op) {
    case InPlaceOpKind::kAdd:
      return BinaryOpKind::kAdd;
    case InPlaceOpKind::kAnd:
      return BinaryOpKind::kAnd;
    case InPlaceOpKind::kFloorDivide:
      return BinaryOpKind::kFloorDivide;
    case InPlaceOpKind::kLShift:
      return BinaryOpKind::kLShift;
    case InPlaceOpKind::kMatrixMultiply:
      return BinaryOpKind::kMatrixMultiply;
    case InPlaceOpKind::kModulo:
      return BinaryOpKind::kModulo;
    case InPlaceOpKind::kMultiply:
      return BinaryOpKind::kMultiply;
    case InPlaceOpKind::kOr:
      return BinaryOpKind::kOr;
    case InPlaceOpKind::kPower:
      return BinaryOpKind::kPower;
    case InPlaceOpKind::kRShift:
      return BinaryOpKind::kRShift;
    case InPlaceOpKind::kSubtract:
      return BinaryOpKind::kSubtract;
    case InPlaceOpKind::kTrueDivide:
      return BinaryOpKind::kTrueDivide;
    case InPlaceOpKind::kXor:
      return BinaryOpKind::kXor;
  }
  JIT_THROW("Unknown InPlaceOpKind {}", static_cast<int>(op));
}

// NB: This needs to be in the order that the values appear in the FunctionAttr
// enum
static const char* gFunctionFields[] = {
    "func_closure",
    "func_annotations",
    "func_kwdefaults",
    "func_defaults",
    "func_annotate",
};

TypedArgument::TypedArgument(
    long locals_idx,
    BorrowedRef<PyTypeObject> pytype,
    int optional,
    int exact,
    Type jit_type)
    : locals_idx(locals_idx),
      pytype(pytype),
      optional(optional),
      exact(exact),
      jit_type(jit_type),
      thread_safe_flags(pytype->tp_flags & kThreadSafeFlagsMask) {}

const char* functionFieldName(FunctionAttr field) {
  return gFunctionFields[static_cast<int>(field)];
}

unsigned long TypedArgument::threadSafeTpFlags() const {
  JIT_DCHECK(
      thread_safe_flags == (pytype->tp_flags & kThreadSafeFlagsMask),
      "thread safe flags changed");
  return thread_safe_flags;
}

Environment::~Environment() {
  // Serialize as we modify the ref-count of objects which may be widely
  // accessible.
  if (strong_references_.size()) {
    ThreadedCompileGILHolder guard;
    strong_references_.clear();
  }
}

Register* Environment::allocateRegister() {
  auto id = next_register_id_++;
  while (registers_.contains(id)) {
    id = next_register_id_++;
  }
  auto res = registers_.emplace(id, std::make_unique<Register>(id));
  return res.first->second.get();
}

Register* Environment::getRegister(int id) {
  auto it = registers_.find(id);
  if (it == registers_.end()) {
    return nullptr;
  }
  return it->second.get();
}

const Environment::RegisterMap& Environment::getRegisters() const {
  return registers_;
}

Register* Environment::addRegister(std::unique_ptr<Register> reg) {
  auto id = reg->id();
  auto res = registers_.emplace(id, std::move(reg));
  JIT_CHECK(res.second, "Register {} already in map", id);
  return res.first->second.get();
}

BorrowedRef<> Environment::addReference(BorrowedRef<> obj) {
  return references_.emplace(obj).first->get();
}

BorrowedRef<> Environment::addReference(Ref<>&& obj) {
  if (obj == nullptr) {
    return nullptr;
  }
  // emplace() would destroy an equal reference already in the set, so drop
  // the duplicate here instead: on a background compile that decref runs
  // detached and needs the lock, which the common case then avoids.
  if (auto it = strong_references_.find(obj); it != strong_references_.end()) {
    releaseDuringCompile(std::move(obj));
    return it->get();
  }
  return strong_references_.emplace(std::move(obj)).first->get();
}

const Environment::ReferenceSet& Environment::references() const {
  return references_;
}

Environment::StrongReferenceSet&& Environment::stealStrongReferences() {
  return std::move(strong_references_);
}

const char* const kFailureTypeMsgs[] = {
#define FAILURE_TYPE_MSG(failure, msg) msg,
    FOREACH_FAILURE_TYPE(FAILURE_TYPE_MSG)
#undef NAME_FAILURE_TYPE
};

const char* const kFailureTypeNames[] = {
#define NAME_TYPE(failure, msg) #failure,
    FOREACH_FAILURE_TYPE(NAME_TYPE)
#undef NAME_TYPE
};

const char* getInlineFailureMessage(InlineFailureType failure_type) {
  return kFailureTypeMsgs[static_cast<size_t>(failure_type)];
}

const char* getInlineFailureName(InlineFailureType failure_type) {
  return kFailureTypeNames[static_cast<size_t>(failure_type)];
}

std::ostream& operator<<(std::ostream& os, OperandType op) {
  switch (op.kind) {
    case Constraint::kType:
      return os << op.type;
    case Constraint::kOptObjectOrCIntOrCBool:
      return os << "(OptObject, CInt, CBool)";
    case Constraint::kOptObjectOrCInt:
      return os << "(OptObject, CInt)";
    case Constraint::kTupleExactOrCPtr:
      return os << "(TupleExact, CPtr)";
    case Constraint::kListOrChkList:
      return os << "(List, chklist)";
    case Constraint::kDictOrChkDict:
      return os << "(Dict, chkdict)";
    case Constraint::kMatchAllAsCInt:
      return os << "CInt";
    case Constraint::kMatchAllAsCIntOrCBool:
      return os << "(CInt, CBool)";
    case Constraint::kMatchAllAsPrimitive:
      return os << "Primitive";
  }
  JIT_ABORT("unknown constraint");
}

const FrameState* get_frame_state(const Instr& instr) {
  if (instr.isSnapshot()) {
    return static_cast<const Snapshot&>(instr).frameState();
  }
  if (instr.isBeginInlinedFunction()) {
    return static_cast<const BeginInlinedFunction&>(instr).callerFrameState();
  }
  if (auto db = instr.asDeoptBase()) {
    return db->frameState();
  }
  return nullptr;
}

FrameState* get_frame_state(Instr& instr) {
  return const_cast<FrameState*>(
      get_frame_state(const_cast<const Instr&>(instr)));
}

} // namespace cinderx::jit::hir
