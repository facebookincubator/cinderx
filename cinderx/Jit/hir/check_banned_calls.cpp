// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/check_banned_calls.h"

#include "cinderx/Common/log.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/hir/pass.h"

#include <algorithm>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace cinderx::jit::hir {

namespace {

// A builtin that can read the calling frame's locals. Both take
// (source, globals=None, locals=None).
struct FrameReadingBuiltin {
  std::string_view name;
  // Fewest arguments the builtin accepts. Calls with fewer raise before reading
  // the frame, so they aren't rewritten.
  std::size_t min_args;
};

constexpr FrameReadingBuiltin kFrameReadingBuiltins[] = {
    {"exec", 1},
    {"eval", 1},
};

// Positions of the namespace arguments of exec() and eval().
constexpr std::size_t kGlobalsArg = 1;
constexpr std::size_t kLocalsArg = 2;

const FrameReadingBuiltin* findFrameReadingBuiltin(std::string_view name) {
  for (const FrameReadingBuiltin& builtin : kFrameReadingBuiltins) {
    if (builtin.name == name) {
      return &builtin;
    }
  }
  return nullptr;
}

// If `callable` is known to be a frame-reading builtin, return it.
const FrameReadingBuiltin* frameReadingBuiltin(Register* callable) {
  Type type = callable->type();
  if (type.hasObjectSpec()) {
    PyObject* obj = type.objectSpec();
    if (!PyCFunction_Check(obj)) {
      return nullptr;
    }
    auto name = getContext()->builtins().find(
        reinterpret_cast<PyCFunctionObject*>(obj)->m_ml);
    return name.has_value() ? findFrameReadingBuiltin(*name) : nullptr;
  }

  // Globals that can't be cached are loaded with no type information, so fall
  // back to checking the name being loaded.
  Instr* def = callable->instr();
  if (def != nullptr && def->isLoadGlobal()) {
    return findFrameReadingBuiltin(
        unicodeAsString(static_cast<LoadGlobal*>(def)->name()));
  }
  return nullptr;
}

// The arguments a call passes, excluding its kwnames tuple.
struct CallArgs {
  std::vector<Register*> args;
  // Some of the arguments are passed by keyword. Which ones isn't tracked.
  bool has_kwargs{false};
};

// The arguments `instr` passes from operand `first` on.
CallArgs callArgs(const Instr& instr, std::size_t first, CallFlags flags) {
  CallArgs call;
  call.has_kwargs = flags & CallFlags::KwArgs;
  std::size_t end = instr.numOperands() - (call.has_kwargs ? 1 : 0);
  for (std::size_t i = first; i < end; ++i) {
    call.args.push_back(instr.getOperand(i));
  }
  return call;
}

bool couldBeNone(Register* reg) {
  return reg->type().couldBe(TNoneType);
}

// Whether exec() or eval() passed `call`'s arguments could read the calling
// frame's locals. They do when globals and locals are both omitted or None: a
// non-None globals is also used as the locals.
bool mayReadFrameLocals(const CallArgs& call) {
  const std::vector<Register*>& args = call.args;
  if (call.has_kwargs) {
    // Keyword arguments aren't matched to parameters here, and exec() also
    // takes `closure`, which isn't a namespace. Two or more arguments after the
    // source include globals or locals, so if none of them can be None, a
    // namespace that isn't None is passed.
    return args.size() < 3 ||
        std::any_of(args.begin() + 1, args.end(), couldBeNone);
  }
  auto maybeNone = [&](std::size_t i) {
    return i >= args.size() || couldBeNone(args[i]);
  };
  return maybeNone(kGlobalsArg) && maybeNone(kLocalsArg);
}

// Whether `func` is a frame-reading builtin that `call` would make read the
// frame's locals.
bool readsFrame(Register* func, const CallArgs& call) {
  const FrameReadingBuiltin* builtin = frameReadingBuiltin(func);
  return builtin != nullptr && call.args.size() >= builtin->min_args &&
      mayReadFrameLocals(call);
}

bool matchVectorCall(const VectorCall& call) {
  return readsFrame(call.func(), callArgs(call, 1, call.flags()));
}

bool matchCallMethod(const CallMethod& call) {
  // Operands are [callable, self_or_null, args...] on 3.14+, and
  // [method_or_null, callable_or_self, args...] before. Only rewrite plain
  // calls, not method calls.
  constexpr bool kCallableFirst = PY_VERSION_HEX >= 0x030E0000;
  Register* null_operand = call.getOperand(kCallableFirst ? 1 : 0);
  return null_operand->type() <= TNullptr &&
      readsFrame(
             call.getOperand(kCallableFirst ? 0 : 1),
             callArgs(call, 2, call.flags()));
}

// Whether `instr` is a call to a frame-reading builtin in a shape that
// rewriteCall() can handle.
bool matchRewriteableCall(const Instr& instr) {
  if (instr.isVectorCall()) {
    return matchVectorCall(instr.as<VectorCall>());
  }
  if (instr.isCallMethod()) {
    return matchCallMethod(instr.as<CallMethod>());
  }
  // CallEx passes an unknown number of arguments; leave it to the check
  // below, which rejects it.
  return false;
}

// Whether `type` can be passed as a MaterializeFrameLocals operand, boxing
// primitives. Mirrors what the PrimitiveBox lowering supports: exact bools box
// with PrimitiveBoxBool and single-family numerics box with PrimitiveBox.
// Nullable primitives aren't subtypes of these, and can't be boxed (a null
// would box to int 0).
bool isBoxable(Type type) {
  return type <= TOptObject || type <= TCBool || type <= TCDouble ||
      type <= TCUnsigned || type <= TCSigned;
}

Register* boxOperand(
    Function& func,
    Instr& before,
    const FrameState& frame_state,
    Register* reg) {
  if (reg->type() <= TOptObject) {
    return reg;
  }
  Register* dst = func.env.allocateRegister();
  Instr* box = reg->type() <= TCBool
      ? static_cast<Instr*>(PrimitiveBoxBool::create(dst, reg))
      : static_cast<Instr*>(
            PrimitiveBox::create(dst, reg, reg->type(), frame_state));
  dst->setType(outputType(*box));
  box->copyBytecodeOffset(before);
  box->insertBefore(before);
  return dst;
}

Register* loadNullOperand(Function& func, Instr& before) {
  Register* dst = func.env.allocateRegister();
  Instr* load = LoadConst::create(dst, TNullptr);
  dst->setType(outputType(*load));
  load->copyBytecodeOffset(before);
  load->insertBefore(before);
  return dst;
}

int firstFreeIndex(BorrowedRef<PyCodeObject> code) {
#if PY_VERSION_HEX >= 0x030D0000
  return PyUnstable_Code_GetFirstFree(code);
#else
  return PyCode_GetFirstFree(code);
#endif
}

// The frame's locals and cells, which need to be materialized for the frame's
// namespace to be read. Free variables already live in the frame. Returns
// nullopt if any of them can't be passed to MaterializeFrameLocals.
std::optional<std::span<Register* const>> localsToMaterialize(
    const FrameState& frame_state) {
  if (frame_state.code == nullptr) {
    return std::nullopt;
  }
  int free_offset = firstFreeIndex(frame_state.code);
  if (free_offset < 0 ||
      static_cast<std::size_t>(free_offset) > frame_state.localsplus.size()) {
    return std::nullopt;
  }
  std::span<Register* const> locals{
      frame_state.localsplus.data(), static_cast<std::size_t>(free_offset)};
  for (Register* reg : locals) {
    if (reg != nullptr && !isBoxable(reg->type())) {
      return std::nullopt;
    }
  }
  return locals;
}

// Surround a call to a frame-reading builtin with a MaterializeFrameLocals and
// a ClearFrameLocals, so the call sees the frame's current locals. Returns
// false without modifying anything when the frame can't be materialized, in
// which case the caller falls back to rejecting the call.
bool rewriteCall(Function& func, Instr& call) {
  FrameState* frame_state = call.asDeoptBase()->frameState();
  if (frame_state == nullptr) {
    return false;
  }
  auto locals = localsToMaterialize(*frame_state);
  if (!locals.has_value()) {
    return false;
  }

  std::vector<Register*> operands;
  operands.reserve(locals->size());
  for (Register* reg : *locals) {
    operands.push_back(
        reg != nullptr ? boxOperand(func, call, *frame_state, reg)
                       : loadNullOperand(func, call));
  }
  auto* materialize = MaterializeFrameLocals::create(operands.size(), operands);
  materialize->copyBytecodeOffset(call);
  materialize->insertBefore(call);
  auto* clear = ClearFrameLocals::create(operands.size());
  clear->copyBytecodeOffset(call);
  clear->insertAfter(call);
  return true;
}

void checkCall(const Function& func, Register* callable, const CallArgs& call) {
  const FrameReadingBuiltin* builtin = frameReadingBuiltin(callable);
  if (builtin == nullptr || !mayReadFrameLocals(call)) {
    return;
  }
  JIT_THROW(
      "Cannot compile {} to HIR because it calls '{}' without a non-None "
      "globals or locals",
      func.fullname,
      builtin->name);
}

void checkCallMethod(const Function& func, const CallMethod& call) {
  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
    // Operands are [callable, self_or_null, args...]. Self is passed as the
    // first argument unless it's null, so check both possibilities.
    Register* self = call.getOperand(1);
    if (self->type().couldBe(TNullptr)) {
      checkCall(func, call.getOperand(0), callArgs(call, 2, call.flags()));
    }
    if (!(self->type() <= TNullptr)) {
      checkCall(func, call.getOperand(0), callArgs(call, 1, call.flags()));
    }
  } else {
    // Operands are [method_or_null, callable_or_self, args...].  When the
    // first operand is the callable, the second is passed as self.
    checkCall(func, call.getOperand(0), callArgs(call, 1, call.flags()));
    checkCall(func, call.getOperand(1), callArgs(call, 2, call.flags()));
  }
}

void checkInstr(const Function& func, const Instr& instr) {
  if (instr.isVectorCall()) {
    auto& call = static_cast<const VectorCall&>(instr);
    checkCall(func, call.func(), callArgs(call, 1, call.flags()));
  } else if (instr.isCallMethod()) {
    checkCallMethod(func, static_cast<const CallMethod&>(instr));
  } else if (instr.isCallEx()) {
    // The arguments aren't known statically, so assume the worst.
    checkCall(func, static_cast<const CallEx&>(instr).func(), CallArgs{});
  }
}

} // namespace

bool CheckBannedCalls::run(Function& func) {
  bool changed = false;
  for (auto& block : func.cfg.blocks) {
    for (auto it = block.begin(); it != block.end();) {
      Instr& instr = *it;
      ++it;
      if (matchRewriteableCall(instr) && rewriteCall(func, instr)) {
        changed = true;
        continue;
      }
      checkInstr(func, instr);
    }
  }
  return changed;
}

} // namespace cinderx::jit::hir
