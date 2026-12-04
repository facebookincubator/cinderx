// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/parser.h"

#include "cinderx/Common/log.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/StaticPython/classloader.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinderx::jit::hir {

static auto nameToType() {
  std::unordered_map<std::string_view, Type> map{
#define TY(name, ...) {#name, T##name},
      HIR_TYPES(TY)
#undef TY
  };
  return map;
}

#define NEW_INSTR(type, ...)              \
  auto instr = type::create(__VA_ARGS__); \
  instruction = instr;

void HIRParser::expect(std::string_view expected) {
  std::string_view actual = getNextToken();
  if (expected != actual) {
    JIT_LOG("Expected \"{}\", but got \"{}\"", expected, actual);
    std::abort();
  }
}

Register* HIRParser::allocateRegister(std::string_view name) {
  JIT_CHECK(
      name[0] == 'v', "invalid register name (must be v[0-9]+): {}", name);
  const std::string_view reg_name = name.substr(0, name.find(':'));
  auto opt_id = parseNumber<int>(reg_name.substr(1));
  JIT_CHECK(
      opt_id.has_value(), "Cannot parse register '{}' into an integer", name);
  auto id = *opt_id;

  auto reg = env_->getRegister(id);
  if (reg == nullptr) {
    reg = env_->addRegister(std::make_unique<Register>(id));
  }

  max_reg_id_ = std::max(max_reg_id_, id);
  return reg;
}

template <typename T>
Type HIRParser::parseNumberLiteral(
    std::string_view str,
    PyObject* (*parse)(T)) {
  JIT_CHECK(
      Py_IsInitialized(),
      "Python runtime must be initialized for the HIR parser to parse "
      "PyObject*s (can't parse '{}')",
      str);

  JIT_CHECK(
      env_ != nullptr,
      "HIR Environment must be initialized for the HIR parser to allocate "
      "PyObject*s (can't parse '{}')",
      str);

  auto value = parseNumber<T>(str);
  if (!value.has_value()) {
    return TBottom;
  }

  auto result = Ref<>::steal(parse(*value));
  return Type::fromObject(env_->addReference(std::move(result)));
}

Type HIRParser::parseType(std::string_view str) {
  static auto const name_types = nameToType();

  std::string_view spec_string;
  auto open_bracket = str.find('[');
  if (open_bracket != std::string::npos) {
    auto close_bracket = str.find(']');
    auto spec_len = close_bracket - (open_bracket + 1);
    if (close_bracket == std::string::npos || spec_len < 1) {
      return TBottom;
    }
    spec_string = str.substr(open_bracket + 1, spec_len);
    str = str.substr(0, open_bracket);
  }

  auto it = name_types.find(str);
  if (it == name_types.end()) {
    return TBottom;
  }

  Type base = it->second;
  if (spec_string.empty()) {
    return base;
  }

  if (base <= TCBool) {
    if (spec_string == "true") {
      return Type::fromCBool(true);
    }
    if (spec_string == "false") {
      return Type::fromCBool(false);
    }
    return TBottom;
  }

  if (base <= TBool) {
    if (spec_string == "True") {
      return Type::fromObject(Py_True);
    }
    if (spec_string == "False") {
      return Type::fromObject(Py_False);
    }
    return TBottom;
  }

  if (base <= TLong) {
    return parseNumberLiteral<Py_ssize_t>(spec_string, PyLong_FromSsize_t);
  }

  if (base <= TFloat) {
    return parseNumberLiteral<double>(spec_string, PyFloat_FromDouble);
  }

  std::optional<intptr_t> spec_value;
  if (base <= TCInt8 || base <= TCInt16 || base <= TCInt32 || base <= TCInt64) {
    spec_value = parseNumber<intptr_t>(spec_string);
  } else if (
      base <= TCUInt8 || base <= TCUInt16 || base <= TCUInt32 ||
      base <= TCUInt64) {
    spec_value = parseNumber<intptr_t>(spec_string);
  } else {
    return TBottom;
  }

  if (!spec_value.has_value()) {
    return TBottom;
  }
  return Type{
      base.bits_, Type::kLifetimeBottom, Type::SpecKind::kSpecInt, *spec_value};
}

Register* HIRParser::parseRegister() {
  std::string_view name = getNextToken();
  return allocateRegister(name);
}

HIRParser::ListOrTuple HIRParser::parseListOrTuple() {
  std::string_view kind = getNextToken();
  if (kind == "list") {
    return ListOrTuple::List;
  }
  if (kind == "tuple") {
    return ListOrTuple::Tuple;
  }
  JIT_ABORT("Invalid kind {}, expected list or tuple", kind);
}

Instr*
HIRParser::parseInstr(std::string_view opcode, Register* dst, int bb_index) {
  auto result = opcodeFromName(opcode);
  JIT_CHECK(result != std::nullopt, "Unknown opcode: {}", opcode);

  Instr* instruction = nullptr;
  switch (result.value()) {
    case Opcode::kBranch: {
      NEW_INSTR(Branch, nullptr);
      expect("<");
      branches_.emplace(instr, getNextInteger());
      expect(">");
      break;
    }
    case Opcode::kVectorCall: {
      expect("<");
      int num_args = getNextInteger();
      auto flags = CallFlags::None;
      while (peekNextToken() != ">") {
        expect(",");
        std::string_view tok = getNextToken();
        if (tok == "kwnames") {
          flags |= CallFlags::KwArgs;
        } else if (tok == "static") {
          flags |= CallFlags::Static;
        } else if (tok == "noinline") {
          flags |= CallFlags::NoInline;
        } else {
          JIT_ABORT("Unexpected VectorCall immediate '{}'", tok);
        }
      }
      expect(">");
      auto func = parseRegister();
      std::vector<Register*> args(num_args);
      std::generate(
          args.begin(),
          args.end(),
          std::bind(std::mem_fn(&HIRParser::parseRegister), this));

      instruction = newInstr<VectorCall>(num_args + 1, dst, flags);
      instruction->setOperand(0, func);
      for (int i = 0; i < num_args; i++) {
        instruction->setOperand(i + 1, args[i]);
      }
      break;
    }
    case Opcode::kFormatValue: {
      expect("<");
      auto tok = getNextToken();
      auto conversion = [&] {
        if (tok == "None") {
          return FVC_NONE;
        } else if (tok == "Str") {
          return FVC_STR;
        } else if (tok == "Repr") {
          return FVC_REPR;
        } else if (tok == "ASCII") {
          return FVC_ASCII;
        }
        JIT_ABORT("Bad FormatValue conversion type: {}", tok);
      }();
      expect(">");
      Register* fmt_spec = parseRegister();
      Register* val = parseRegister();
      instruction = newInstr<FormatValue>(dst, fmt_spec, val, conversion);
      break;
    }
    case Opcode::kFormatWithSpec: {
      Register* val = parseRegister();
      Register* fmt_spec = parseRegister();
      instruction = newInstr<FormatWithSpec>(dst, val, fmt_spec);
      break;
    }
    case Opcode::kMaterializeFrameLocals: {
      expect("<");
      auto num_locals = static_cast<std::size_t>(getNextInteger());
      expect(">");
      std::vector<Register*> locals(num_locals);
      std::generate(
          locals.begin(),
          locals.end(),
          std::bind(std::mem_fn(&HIRParser::parseRegister), this));
      instruction = MaterializeFrameLocals::create(locals.size(), locals);
      break;
    }
    case Opcode::kClearFrameLocals: {
      expect("<");
      auto num_locals = static_cast<std::size_t>(getNextInteger());
      expect(">");
      instruction = ClearFrameLocals::create(num_locals);
      break;
    }
    case Opcode::kCallEx: {
      auto flags = CallFlags::None;
      if (peekNextToken() == "<") {
        expect("<");
        while (peekNextToken() != ">") {
          auto tok = getNextToken();
          if (tok == "kwargs") {
            flags |= CallFlags::KwArgs;
          }
          if (peekNextToken() == ",") {
            expect(",");
          }
        }
        expect(">");
      }
      Register* func = parseRegister();
      Register* pargs = parseRegister();
      Register* kwargs = parseRegister();
      instruction = newInstr<CallEx>(dst, func, pargs, kwargs, flags);
      break;
    }
    case Opcode::kImportFrom: {
      expect("<");
      int name_idx = getNextInteger();
      expect(">");
      Register* module = parseRegister();
      instruction = newInstr<ImportFrom>(dst, module, name_idx);
      break;
    }
    case Opcode::kImportName: {
      expect("<");
      int name_idx = getNextInteger();
      expect(">");
      Register* fromlist = parseRegister();
      Register* level = parseRegister();
      instruction = newInstr<ImportName>(dst, name_idx, fromlist, level);
      break;
    }
    case Opcode::kEagerImportName: {
      expect("<");
      int name_idx = getNextInteger();
      expect(">");
      Register* fromlist = parseRegister();
      Register* level = parseRegister();
      instruction = newInstr<EagerImportName>(dst, name_idx, fromlist, level);
      break;
    }
    case Opcode::kMakeList: {
      expect("<");
      int nvalues = getNextInteger();
      expect(">");
      instruction = newInstr<MakeList>(dst, static_cast<size_t>(nvalues));
      break;
    }
    case Opcode::kMakeTuple: {
      expect("<");
      int nvalues = getNextInteger();
      expect(">");
      instruction = newInstr<MakeTuple>(dst, static_cast<size_t>(nvalues));
      break;
    }
    case Opcode::kInitListElements:
    case Opcode::kInitTupleElements: {
      expect("<");
      int nvalues = getNextInteger();
      expect(">");
      int total = nvalues + 1;
      std::vector<Register*> args(total);
      std::generate(
          args.begin(),
          args.end(),
          std::bind(std::mem_fn(&HIRParser::parseRegister), this));
      if (*result == Opcode::kInitListElements) {
        instruction = InitListElements::create(total);
      } else {
        instruction = InitTupleElements::create(total);
      }
      for (int i = 0; i < total; i++) {
        instruction->setOperand(i, args[i]);
      }
      break;
    }
    case Opcode::kMakeSet: {
      NEW_INSTR(MakeSet, dst);
      break;
    }
    case Opcode::kSetSetItem: {
      auto receiver = parseRegister();
      auto item = parseRegister();
      NEW_INSTR(SetSetItem, dst, receiver, item);
      break;
    }
    case Opcode::kSetUpdate: {
      auto receiver = parseRegister();
      auto item = parseRegister();
      NEW_INSTR(SetUpdate, dst, receiver, item);
      break;
    }
    case Opcode::kLoadArg: {
      expect("<");
      int idx = getNextNameIdx();
      Type ty = TObject;
      if (peekNextToken() == ",") {
        expect(",");
        ty = parseType(getNextToken());
      }
      expect(">");
      NEW_INSTR(LoadArg, dst, idx, ty);
      break;
    }
    case Opcode::kLoadMethod: {
      expect("<");
      int idx = getNextNameIdx();
      expect(">");
      auto receiver = parseRegister();
      instruction = newInstr<LoadMethod>(dst, receiver, idx);
      break;
    }
    case Opcode::kLoadTupleItem: {
      expect("<");
      int idx = getNextNameIdx();
      expect(">");
      auto receiver = parseRegister();
      NEW_INSTR(LoadTupleItem, dst, receiver, idx);
      break;
    }
    case Opcode::kCallMethod: {
      expect("<");
      int num_args = getNextInteger();
      auto flags = CallFlags::None;
      expect(">");
      std::vector<Register*> args(num_args);
      std::generate(
          args.begin(),
          args.end(),
          std::bind(std::mem_fn(&HIRParser::parseRegister), this));
      instruction = newInstr<CallMethod>(args.size(), dst, flags);
      for (std::size_t i = 0; i < args.size(); i++) {
        instruction->setOperand(i, args[i]);
      }
      break;
    }
    case Opcode::kCondBranch: {
      expect("<");
      auto true_bb = getNextInteger();
      expect(",");
      auto false_bb = getNextInteger();
      expect(">");
      auto var = parseRegister();
      NEW_INSTR(CondBranch, var, nullptr, nullptr);
      cond_branches_.emplace(
          std::piecewise_construct,
          std::forward_as_tuple(instr),
          std::forward_as_tuple(true_bb, false_bb));
      break;
    }
    case Opcode::kCondBranchCheckType: {
      expect("<");
      auto true_bb = getNextInteger();
      expect(",");
      auto false_bb = getNextInteger();
      expect(",");
      Type ty = parseType(getNextToken());
      expect(">");
      auto var = parseRegister();
      NEW_INSTR(CondBranchCheckType, var, ty, nullptr, nullptr);
      cond_branches_.emplace(
          std::piecewise_construct,
          std::forward_as_tuple(instr),
          std::forward_as_tuple(true_bb, false_bb));
      break;
    }
    case Opcode::kDecref: {
      auto var = parseRegister();
      NEW_INSTR(Decref, var);
      break;
    }
    case Opcode::kXDecref: {
      auto var = parseRegister();
      NEW_INSTR(XDecref, var);
      break;
    }
    case Opcode::kIncref: {
      auto var = parseRegister();
      NEW_INSTR(Incref, var);
      break;
    }
    case Opcode::kLoadAttr: {
      expect("<");
      // Index is informational only; the annotated unicode name is
      // authoritative.
      getNextInteger();
      expect(";");
      BorrowedRef<> parsed_name = getNextUnicode();
      BorrowedRef<PyUnicodeObject> name{
          reinterpret_cast<PyUnicodeObject*>(parsed_name.get())};
      bool has_default = false;
      if (peekNextToken() == ",") {
        expect(",");
        expect("default");
        has_default = true;
      }
      expect(">");
      auto receiver = parseRegister();
      if (has_default) {
        auto default_value = parseRegister();
        instruction = newInstr<LoadAttr>(2, dst, receiver, default_value, name);
      } else {
        instruction = newInstr<LoadAttr>(1, dst, receiver, name);
      }
      break;
    }
    case Opcode::kLoadConst: {
      expect("<");
      Type ty = parseType(getNextToken());
      expect(">");
      NEW_INSTR(LoadConst, dst, ty);
      break;
    }
    case Opcode::kLoadGlobal: {
      expect("<");
      int name_idx = getNextNameIdx();
      expect(">");
      instruction = newInstr<LoadGlobal>(dst, name_idx);
      break;
    }
    case Opcode::kLoadGlobalCached: {
      expect("<");
      int name_idx = getNextNameIdx();
      expect(">");
      instruction = LoadGlobalCached::create(
          dst,
          /*code=*/nullptr,
          /*builtins=*/nullptr,
          /*globals=*/nullptr,
          name_idx,
          nullptr);
      break;
    }
    case Opcode::kStoreAttr: {
      expect("<");
      int idx = getNextNameIdx();
      expect(">");
      auto receiver = parseRegister();
      auto value = parseRegister();
      instruction = newInstr<StoreAttr>(receiver, value, idx);
      break;
    }
    case Opcode::kGetLength: {
      auto container = parseRegister();
      NEW_INSTR(GetLength, dst, container, FrameState{});
      break;
    }
    case Opcode::kDeleteSubscr: {
      auto container = parseRegister();
      auto sub = parseRegister();
      newInstr<DeleteSubscr>(container, sub);
      break;
    }
    case Opcode::kDeleteGlobal: {
      auto globals = parseRegister();
      auto name = parseRegister();
      newInstr<DeleteGlobal>(globals, name);
      break;
    }
    case Opcode::kDictSubscr: {
      auto dict = parseRegister();
      auto key = parseRegister();
      NEW_INSTR(DictSubscr, dst, dict, key, FrameState{});
      break;
    }
    case Opcode::kLoadMappingArg: {
      auto mapping = parseRegister();
      auto name = parseRegister();
      auto default_value = parseRegister();
      NEW_INSTR(
          LoadMappingArg, dst, mapping, name, default_value, FrameState{});
      break;
    }
    case Opcode::kListSubscr: {
      auto list = parseRegister();
      auto idx = parseRegister();
      NEW_INSTR(ListSubscr, dst, list, idx, FrameState{});
      break;
    }
    case Opcode::kStoreSubscr: {
      auto receiver = parseRegister();
      auto index = parseRegister();
      auto value = parseRegister();
      NEW_INSTR(StoreSubscr, receiver, index, value, FrameState{});
      break;
    }
    case Opcode::kAssign: {
      auto src = parseRegister();
      NEW_INSTR(Assign, dst, src);
      break;
    }
    case Opcode::kTagIfDeferred: {
      auto src = parseRegister();
      NEW_INSTR(TagIfDeferred, dst, src);
      break;
    }
    case Opcode::kBinaryOp: {
      expect("<");
      BinaryOpKind op = ParseBinaryOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      instruction = newInstr<BinaryOp>(dst, op, left, right);
      break;
    }
    case Opcode::kLongBinaryOp: {
      expect("<");
      BinaryOpKind op = ParseBinaryOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      instruction = newInstr<LongBinaryOp>(dst, op, left, right);
      break;
    }
    case Opcode::kIntBinaryOp: {
      expect("<");
      BinaryOpKind op = ParseBinaryOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(IntBinaryOp, dst, op, left, right);
      break;
    }
    case Opcode::kFloatBinaryOp: {
      expect("<");
      BinaryOpKind op = ParseBinaryOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      instruction = newInstr<FloatBinaryOp>(dst, op, left, right);
      break;
    }
    case Opcode::kDoubleBinaryOp: {
      expect("<");
      BinaryOpKind op = ParseBinaryOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(DoubleBinaryOp, dst, op, left, right);
      break;
    }
    case Opcode::kCompare: {
      expect("<");
      CompareOp op = ParseCompareOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      instruction = newInstr<Compare>(dst, op, left, right);
      break;
    }
    case Opcode::kLongCompare: {
      expect("<");
      CompareOp op = ParseCompareOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(LongCompare, dst, op, left, right);
      break;
    }
    case Opcode::kUnicodeCompare: {
      expect("<");
      CompareOp op = ParseCompareOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(UnicodeCompare, dst, op, left, right);
      break;
    }
    case Opcode::kUnicodeConcat: {
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(UnicodeConcat, dst, left, right, FrameState{});
      break;
    }
    case Opcode::kUnicodeEqual: {
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(UnicodeEqual, dst, left, right);
      break;
    }
    case Opcode::kUnicodeRepeat: {
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(UnicodeRepeat, dst, left, right, FrameState{});
      break;
    }
    case Opcode::kUnicodeSubscr: {
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(UnicodeSubscr, dst, left, right, FrameState{});
      break;
    }
    case Opcode::kPrimitiveConvert: {
      expect("<");
      Type type = parseType(getNextToken());
      expect(">");
      auto src = parseRegister();
      NEW_INSTR(PrimitiveConvert, dst, src, type);
      break;
    }
    case Opcode::kPrimitiveCompare: {
      expect("<");
      PrimitiveCompareOp op = ParsePrimitiveCompareOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      NEW_INSTR(PrimitiveCompare, dst, op, left, right);
      break;
    }
    case Opcode::kPrimitiveUnaryOp: {
      expect("<");
      PrimitiveUnaryOpKind op = ParsePrimitiveUnaryOpName(getNextToken());
      expect(">");
      auto operand = parseRegister();
      NEW_INSTR(PrimitiveUnaryOp, dst, op, operand);
      break;
    }
    case Opcode::kPrimitiveUnbox: {
      expect("<");
      Type type = parseType(getNextToken());
      expect(">");
      auto operand = parseRegister();
      NEW_INSTR(PrimitiveUnbox, dst, operand, type);
      break;
    }
    case Opcode::kPrimitiveBoxBool: {
      auto operand = parseRegister();
      NEW_INSTR(PrimitiveBoxBool, dst, operand);
      break;
    }
    case Opcode::kUnaryNot: {
      auto operand = parseRegister();
      NEW_INSTR(UnaryNot, dst, operand);
      break;
    }
    case Opcode::kPrimitiveBox: {
      expect("<");
      Type type = parseType(getNextToken());
      expect(">");
      auto operand = parseRegister();
      instruction = newInstr<PrimitiveBox>(dst, operand, type);
      break;
    }
    case Opcode::kInPlaceOp: {
      expect("<");
      InPlaceOpKind op = ParseInPlaceOpName(getNextToken());
      expect(">");
      auto left = parseRegister();
      auto right = parseRegister();
      instruction = newInstr<InPlaceOp>(dst, op, left, right);
      break;
    }
    case Opcode::kUnaryOp: {
      expect("<");
      UnaryOpKind op = ParseUnaryOpName(getNextToken());
      expect(">");
      auto operand = parseRegister();
      instruction = newInstr<UnaryOp>(dst, op, operand);
      break;
    }
    case Opcode::kRaiseAwaitableError: {
      expect("<");
      std::string_view error = getNextToken();
      bool is_aenter = error == "__aenter__";
      JIT_CHECK(
          is_aenter || error == "__aexit__",
          "Bad error string for RaiseAwaitableError: {}",
          error);
      expect(">");
      auto type_reg = parseRegister();
      NEW_INSTR(RaiseAwaitableError, type_reg, is_aenter, FrameState{});
      break;
    }
    case Opcode::kReturn: {
      Type type = TObject;
      if (peekNextToken() == "<") {
        getNextToken();
        type = parseType(getNextToken());
        expect(">");
      }
      auto var = parseRegister();
      NEW_INSTR(Return, var, type);
      break;
    }
    case Opcode::kYieldValue: {
      Register* value = parseRegister();
      instruction = newInstr<YieldValue>(dst, value);
      break;
    }
    case Opcode::kInitialYield: {
      instruction = newInstr<InitialYield>(dst);
      break;
    }
    case Opcode::kGetIter: {
      auto iterable = parseRegister();
      instruction = newInstr<GetIter>(dst, iterable);
      break;
    }
    case Opcode::kLoadTypeAttrCacheEntryType: {
      expect("<");
      int cache_id = getNextInteger();
      expect(">");
      NEW_INSTR(LoadTypeAttrCacheEntryType, dst, cache_id);
      break;
    }
    case Opcode::kLoadTypeAttrCacheEntryValue: {
      expect("<");
      int cache_id = getNextInteger();
      expect(">");
      NEW_INSTR(LoadTypeAttrCacheEntryValue, dst, cache_id);
      break;
    }
    case Opcode::kFillTypeAttrCache: {
      expect("<");
      int cache_id = getNextInteger();
      expect(",");
      // not needed to recreate the instruction
      getNextInteger();
      expect(";");
      BorrowedRef<> parsed_name = getNextUnicode();
      BorrowedRef<PyUnicodeObject> name{
          reinterpret_cast<PyUnicodeObject*>(parsed_name.get())};
      expect(">");
      auto receiver = parseRegister();
      instruction = newInstr<FillTypeAttrCache>(dst, receiver, name, cache_id);
      break;
    }
    case Opcode::kLoadArrayItem: {
      auto ob_item = parseRegister();
      auto idx = parseRegister();
      auto array_unused = parseRegister();
      NEW_INSTR(LoadArrayItem, dst, ob_item, idx, array_unused, 0, TObject);
      break;
    }
    case Opcode::kPhi: {
      expect("<");
      PhiInfo info{dst};
      while (true) {
        info.inputs.emplace_back(PhiInput{getNextInteger(), nullptr});
        if (peekNextToken() == ">") {
          getNextToken();
          break;
        }
        expect(",");
      }
      for (auto& input : info.inputs) {
        input.value = parseRegister();
      }
      std::sort(
          info.inputs.begin(),
          info.inputs.end(),
          [](const PhiInput& a, const PhiInput& b) { return a.bb < b.bb; });
      phis_[bb_index].emplace_back(std::move(info));
      break;
    }
    case Opcode::kGuard: {
      auto operand = parseRegister();
      instruction = newInstr<Guard>(operand);
      break;
    }
    case Opcode::kGuardType: {
      expect("<");
      Type ty = parseType(getNextToken());
      expect(">");
      auto operand = parseRegister();
      instruction = newInstr<GuardType>(dst, ty, operand);
      break;
    }
    case Opcode::kGuardIs: {
      expect("<");
      // Since we print raw pointer values for GuardIs, we should parse values
      // as pointers as well. However, since pointers to memory aren't stable,
      // we cannot currently turn them into meaningful values, and since we
      // can't execute parsed HIR code yet, we only support Py_None as the
      // target object for now.
      expect("Py_None");
      expect(">");
      auto operand = parseRegister();
      NEW_INSTR(GuardIs, dst, Py_None, operand);
      break;
    }
    case Opcode::kIsCompactLong: {
      auto src = parseRegister();
      NEW_INSTR(IsCompactLong, dst, src);
      break;
    }
    case Opcode::kIsTruthy: {
      auto src = parseRegister();
      instruction = newInstr<IsTruthy>(dst, src);
      break;
    }
    case Opcode::kToBool: {
      auto src = parseRegister();
      instruction = newInstr<ToBool>(dst, src);
      break;
    }
    case Opcode::kUseObj: {
      auto reg = parseRegister();
      NEW_INSTR(UseObj, reg);
      break;
    }
    case Opcode::kUseType: {
      expect("<");
      Type ty = parseType(getNextToken());
      expect(">");
      auto operand = parseRegister();
      NEW_INSTR(UseType, operand, ty);
      break;
    }
    case Opcode::kHintType: {
      ProfiledTypes types;
      expect("<");
      int num_args = getNextInteger();
      expect(",");
      while (true) {
        std::vector<Type> single_profile;
        expect("<");
        while (true) {
          Type ty = parseType(getNextToken());
          single_profile.emplace_back(ty);
          if (peekNextToken() == ">") {
            getNextToken();
            break;
          }
          expect(",");
        }
        types.emplace_back(single_profile);
        if (peekNextToken() == ">") {
          getNextToken();
          break;
        }
        expect(",");
      }
      std::vector<Register*> args(num_args);
      std::generate(
          args.begin(),
          args.end(),
          std::bind(std::mem_fn(&HIRParser::parseRegister), this));
      NEW_INSTR(HintType, num_args, types, args);
      break;
    }
    case Opcode::kRefineType: {
      expect("<");
      Type ty = parseType(getNextToken());
      expect(">");
      auto operand = parseRegister();
      NEW_INSTR(RefineType, dst, ty, operand);
      break;
    }
    case Opcode::kCheckExc: {
      auto operand = parseRegister();
      instruction = newInstr<CheckExc>(dst, operand);
      break;
    }
    case Opcode::kCheckVar: {
      expect("<");
      BorrowedRef<> name = getNextUnicode();
      expect(">");
      auto operand = parseRegister();
      instruction = newInstr<CheckVar>(dst, operand, name);
      break;
    }
    case Opcode::kCheckSequenceBounds: {
      auto sequence = parseRegister();
      auto idx = parseRegister();
      NEW_INSTR(CheckSequenceBounds, dst, sequence, idx);
      break;
    }
    case Opcode::kSnapshot: {
      auto snapshot = Snapshot::create();
      if (peekNextToken() == "{") {
        snapshot->setFrameState(parseFrameState());
      }
      instruction = snapshot;
      break;
    }
    case Opcode::kDeopt: {
      instruction = newInstr<Deopt>();
      break;
    }
    case Opcode::kUnreachable: {
      instruction = Unreachable::create();
      break;
    }
    case Opcode::kMakeDict: {
      expect("<");
      auto capacity = getNextInteger();
      expect(">");
      instruction = newInstr<MakeDict>(dst, capacity);
      break;
    }
    case Opcode::kInvokeStaticFunction: {
      expect("<");
      auto name = getNextToken();
      auto mod_name =
          Ref<>::steal(PyUnicode_FromStringAndSize(name.data(), name.size()));
      JIT_CHECK(mod_name != nullptr, "failed to allocate mod name");
      auto dot = Ref<>::steal(PyUnicode_FromString("."));
      JIT_CHECK(dot != nullptr, "failed to allocate mod name");

      auto names = Ref<PyListObject>::steal(PyUnicode_Split(mod_name, dot, -1));
      JIT_CHECK(names != nullptr, "unknown func");

      auto container_descr =
          Ref<PyTupleObject>::steal(PyTuple_New(Py_SIZE(names.get()) - 1));
      JIT_CHECK(container_descr != nullptr, "failed to allocate container");
      for (Py_ssize_t i = 0; i < Py_SIZE(names.get()) - 1; i++) {
        PyObject* comp = PyList_GET_ITEM(names.get(), i);
        PyTuple_SET_ITEM(container_descr.get(), i, comp);
        Py_INCREF(comp);
      }

      auto type_descr = Ref<>::steal(PyTuple_New(2));
      JIT_CHECK(type_descr != nullptr, "failed to allocate type_descr");

      PyTuple_SET_ITEM(type_descr.get(), 0, container_descr.getObj());
      Py_INCREF(container_descr.get());
      PyObject* func_name = PyList_GET_ITEM(names, Py_SIZE(names.get()) - 1);
      PyTuple_SET_ITEM(type_descr.get(), 1, func_name);
      Py_INCREF(func_name);

      PyObject* container = nullptr;
      auto func = Ref<PyFunctionObject>::steal(
          _PyClassLoader_ResolveFunction(type_descr, &container));
      JIT_CHECK(func != nullptr, "unknown func");
      Py_XDECREF(container);

      expect(",");
      auto argcount = getNextInteger();
      expect(",");
      Type ty = parseType(getNextToken());
      expect(">");

      instruction = newInstr<InvokeStaticFunction>(argcount, dst, func, ty);
      break;
    }
    case Opcode::kLoadCurrentFunc: {
      NEW_INSTR(LoadCurrentFunc, dst);
      break;
    }
    case Opcode::kMaterializeRef: {
      auto operand = parseRegister();
      NEW_INSTR(MaterializeRef, dst, operand);
      break;
    }
    case Opcode::kLoadFrame: {
      instruction = LoadFrame::create();
      break;
    }
    case Opcode::kEndGeneratorFrame: {
      instruction = EndGeneratorFrame::create();
      break;
    }
    case Opcode::kLoadEvalBreaker: {
      NEW_INSTR(LoadEvalBreaker, dst);
      break;
    }
    case Opcode::kAtQuiescentState: {
      instruction = AtQuiescentState::create();
      break;
    }
    case Opcode::kLoadRecompileCounterAddr: {
      instruction = LoadRecompileCounterAddr::create(dst);
      break;
    }
    case Opcode::kRunPeriodicTasks: {
      instruction = newInstr<RunPeriodicTasks>(dst);
      break;
    }
    case Opcode::kListAppend: {
      auto list = parseRegister();
      auto value = parseRegister();
      NEW_INSTR(ListAppend, dst, list, value);
      break;
    }
    // The following are HIR opcodes the parser does not yet support. Please
    // implement support for new opcodes rather than adding more entries here.
    case Opcode::kBatchDecref:
    case Opcode::kBeginInlinedFunction:
    case Opcode::kBitCast:
    case Opcode::kBuildInterpolation:
    case Opcode::kBuildSlice:
    case Opcode::kBuildString:
    case Opcode::kBuildTemplate:
    case Opcode::kCallCFunc:
    case Opcode::kCallIntrinsic:
    case Opcode::kCallInd:
    case Opcode::kCallStatic:
    case Opcode::kCallStaticRetVoid:
    case Opcode::kCast:
    case Opcode::kCheckErrOccurred:
    case Opcode::kCheckNeg:
    case Opcode::kCheckFreevar:
    case Opcode::kCheckField:
    case Opcode::kCIntToCBool:
    case Opcode::kCompareBool:
    case Opcode::kCopyDictWithoutKeys:
    case Opcode::kCondBranchIterNotDone:
    case Opcode::kConvertValue:
    case Opcode::kDeleteAttr:
    case Opcode::kDeoptPatchpoint:
    case Opcode::kDictMerge:
    case Opcode::kDictUpdate:
    case Opcode::kEndInlinedFunction:
    case Opcode::kFillTypeMethodCache:
    case Opcode::kGetAIter:
    case Opcode::kGetANext:
    case Opcode::kGetTuple:
    case Opcode::kInitFrameCellVars:
    case Opcode::kIndexUnbox:
    case Opcode::kInvokeIterNext:
    case Opcode::kIsInstance:
    case Opcode::kIsNegativeAndErrOccurred:
    case Opcode::kListExtend:
    case Opcode::kLoadFieldAddress:
    case Opcode::kLoadAttrSpecial:
    case Opcode::kLoadAttrSuper:
    case Opcode::kLoadCellItem:
    case Opcode::kLoadField:
    case Opcode::kLoadFunctionIndirect:
    case Opcode::kLoadModuleAttrCached:
    case Opcode::kLoadModuleMethodCached:
    case Opcode::kLoadMethodSuper:
    case Opcode::kLoadSpecial:
    case Opcode::kLoadSplitDictItem:
    case Opcode::kLoadTypeMethodCacheEntryType:
    case Opcode::kLoadTypeMethodCacheEntryValue:
    case Opcode::kLoadVarObjectSize:
    case Opcode::kMakeCheckedDict:
    case Opcode::kMakeCheckedList:
    case Opcode::kMakeCell:
    case Opcode::kMakeFunction:
    case Opcode::kMakeTupleFromList:
    case Opcode::kMatchClass:
    case Opcode::kMatchKeys:
    case Opcode::kMergeSetUnpack:
    case Opcode::kRaise:
    case Opcode::kRaiseUnhandled:
    case Opcode::kRaiseStatic:
    case Opcode::kProfileUseTypes:
    case Opcode::kSend:
    case Opcode::kSetCellItem:
    case Opcode::kSetCurrentAwaiter:
    case Opcode::kSetDictItem:
    case Opcode::kSetFunctionAttr:
    case Opcode::kStealCellItem:
    case Opcode::kSwapCellItem:
    case Opcode::kStoreArrayItem:
    case Opcode::kStoreField:
    case Opcode::kTpAlloc:
    case Opcode::kUnpackExToTuple:
    case Opcode::kReserveStack:
    case Opcode::kUnpackSequence:
    case Opcode::kUpdatePrevInstr:
    case Opcode::kXIncref: {
      JIT_ABORT("Unsupported opcode: {}", opcode);
    }
  }

  return instruction;
}

std::vector<Register*> HIRParser::parseRegisterVector() {
  expect("<");
  int num_items = getNextInteger();
  expect(">");
  std::vector<Register*> registers;
  for (int i = 0; i < num_items; i++) {
    auto name = getNextToken();
    if (name == "<null>") {
      registers.emplace_back(nullptr);
    } else {
      registers.emplace_back(allocateRegister(name));
    }
  }
  return registers;
}

std::vector<RegState> HIRParser::parseRegStates() {
  expect("<");
  int num_vals = getNextInteger();
  expect(">");
  std::vector<RegState> reg_states;
  for (int i = 0; i < num_vals; i++) {
    auto rs = getNextRegState();
    reg_states.emplace_back(rs);
  }
  return reg_states;
}

FrameState HIRParser::parseFrameState() {
  FrameState fs;
  expect("{");
  auto token = getNextToken();
  while (token != "}") {
    if (token == "CurInstrOffset") {
      fs.cur_instr_offs = BCOffset{getNextInteger()};
    } else if (token == "Locals") {
      fs.localsplus = parseRegisterVector();
      fs.nlocals = fs.localsplus.size();
    } else if (token == "Cells") {
      for (auto reg : parseRegisterVector()) {
        fs.localsplus.push_back(reg);
      }
    } else if (token == "Stack") {
      for (Register* r : parseRegisterVector()) {
        fs.stack.push(r);
      }
    } else if (token == "BlockStack") {
      expect("{");
      while (peekNextToken() != "}") {
        ExecutionBlock block;
        expect("Opcode");
        block.opcode = getNextInteger();
        expect("HandlerOff");
        block.handler_off = BCOffset{getNextInteger()};
        expect("StackLevel");
        block.stack_level = getNextInteger();
        fs.block_stack.push(block);
      }
      expect("}");
    } else {
      JIT_ABORT("Unexpected token in FrameState: {}", token);
    }
    token = getNextToken();
  }
  return fs;
}

BasicBlock* HIRParser::parseBasicBlock(CFG& cfg) {
  if (peekNextToken() != "bb") {
    return nullptr;
  }

  expect("bb");
  int id = getNextInteger();
  auto bb = cfg.allocateBlock();
  bb->id = id;

  if (peekNextToken() == "(") {
    // Skip over optional "(preds 1, 2, 3)".
    while (getNextToken() != ")") {
    }
  }
  expect("{");

  while (peekNextToken() != "}") {
    // Outputs are a comma-separated list of registers followed by "=".
    std::vector<Register*> outputs;
    if (peekNextToken(1) == "=" || peekNextToken(1) == ",") {
      outputs.push_back(parseRegister());
      while (peekNextToken() == ",") {
        expect(",");
        outputs.push_back(parseRegister());
      }
      expect("=");
    }
    Register* dst = outputs.empty() ? nullptr : outputs[0];
    std::string_view token = getNextToken();
    auto* instr = parseInstr(token, dst, id);
    if (outputs.size() > 1) {
      JIT_CHECK(
          instr != nullptr, "Cannot parse multiple outputs for {}", token);
      for (std::size_t i = 1; i < outputs.size(); i++) {
        instr->setOutput(i, outputs[i]);
      }
    }
    if (instr != nullptr) {
      bb->append(instr);
    }
  }
  expect("}");

  index_to_bb_.emplace(id, bb);
  return bb;
}

static bool is_whitespace(char c) {
  return c == ' ' || c == '\t' || c == '\n';
}

static bool is_single_char_token(char c) {
  return c == '=' || c == '<' || c == '>' || c == ',' || c == '{' || c == '}' ||
      c == '(' || c == ')' || c == ';';
}

std::unique_ptr<Function> HIRParser::parseHIR(const char* hir) {
  tokens_.clear();
  phis_.clear();
  branches_.clear();
  cond_branches_.clear();
  index_to_bb_.clear();

  const char* p = hir;
  while (true) {
    while (is_whitespace(*p)) {
      p++;
    }

    if (*p == '\0') {
      break;
    }

    if (*p == '"') {
      std::string token;
      for (p++; *p != '"'; p++) {
        JIT_CHECK(*p != '\0', "End of input during string literal");
        if (*p != '\\') {
          token += *p;
          continue;
        }
        p++;
        switch (*p) {
          case 'n':
            token += '\n';
            break;
          case '"':
          case '\\':
            token += *p;
            break;
          default:
            JIT_ABORT("Bad escape sequence \\{}", *p);
        }
      }
      p++;
      tokens_.emplace_back(std::move(token));
    }

    if (is_single_char_token(*p)) {
      tokens_.emplace_back(p, 1);
      p++;
      continue;
    }

    auto q = p;
    while (!is_whitespace(*q) && !is_single_char_token(*q) && *q != '\0') {
      q++;
    }

    tokens_.emplace_back(p, q - p);
    p = q;
  }

  token_iter_ = tokens_.begin();

  expect("fun");

  auto hir_func = std::make_unique<Function>();
  env_ = &hir_func->env;
  hir_func->fullname = getNextToken();

  expect("{");

  while (auto bb = parseBasicBlock(hir_func->cfg)) {
    if (hir_func->cfg.entry_block == nullptr) {
      hir_func->cfg.entry_block = bb;
    }
  }

  realizePhis();

  for (auto& it : branches_) {
    it.first->setTarget(index_to_bb_[it.second]);
  }

  for (auto& it : cond_branches_) {
    it.first->setTrueBb(index_to_bb_[it.second.first]);
    it.first->setFalseBb(index_to_bb_[it.second.second]);
  }

  expect("}");

  hir_func->env.setNextRegisterId(max_reg_id_ + 1);
  return hir_func;
}

void HIRParser::realizePhis() {
  for (auto& pair : phis_) {
    auto block = index_to_bb_[pair.first];
    auto& front = block->front();

    for (auto& phi : pair.second) {
      std::vector<std::tuple<BasicBlock*, Register*>> inputs;
      inputs.reserve(phi.inputs.size());
      for (auto& info : phi.inputs) {
        inputs.emplace_back(index_to_bb_[info.bb], info.value);
      }
      (Phi::create(phi.dst, inputs))->insertBefore(front);
    }
  }
}

// Parse an integer, followed by an optional ; and string name (which are
// ignored).
int HIRParser::getNextNameIdx() {
  auto idx = getNextInteger();
  if (peekNextToken() == ";") {
    // Ignore ; and name.
    getNextToken();
    getNextToken();
  }
  return idx;
}

BorrowedRef<> HIRParser::getNextUnicode() {
  std::string_view str = getNextToken();
  auto raw_obj = PyUnicode_FromStringAndSize(str.data(), str.size());
  JIT_CHECK(raw_obj != nullptr, "Failed to create string {}", str);
  PyUnicode_InternInPlace(&raw_obj);
  auto obj = Ref<>::steal(raw_obj);
  JIT_CHECK(obj != nullptr, "Failed to intern string {}", str);
  return env_->addReference(std::move(obj));
}

RegState HIRParser::getNextRegState() {
  auto token = getNextToken();
  auto end = token.find(':');
  JIT_CHECK(end != std::string::npos, "Invalid reg state: {}", token);
  RegState rs;
  rs.reg = allocateRegister(token.substr(end + 1));
  switch (token[0]) {
    case 'b':
      rs.ref_kind = RefKind::kBorrowed;
      break;
    case 'o':
      rs.ref_kind = RefKind::kOwned;
      break;
    case 'u':
      rs.ref_kind = RefKind::kUncounted;
      break;
    default:
      JIT_ABORT("Unknown ref kind: {}", token[0]);
  }

  return rs;
}

} // namespace cinderx::jit::hir
