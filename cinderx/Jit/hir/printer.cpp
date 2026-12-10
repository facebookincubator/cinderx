// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/printer.h"

#include "cinderx/Common/util.h"
#include "cinderx/Jit/symbolizer.h"

#if PY_VERSION_HEX >= 0x030E0000
extern "C" {
#include "pycore_ceval.h"
#include "pycore_intrinsics.h"
}
#endif

#include <fmt/format.h>
#include <fmt/ostream.h>

#include <algorithm>
#include <ostream>
#include <sstream>
#include <string_view>
#include <vector>

namespace cinderx::jit::hir {

namespace {

const char* fvc_to_string(int conversion) {
  static const char* kFvcStrings[] = {
      "None", // FVC_NONE (0)
      "Str", // FVC_STR (1)
      "Repr", // FVC_REPR (2)
      "ASCII" // FVC_ASCII (3)
  };

  if (conversion >= 0 && conversion < 4) {
    return kFvcStrings[conversion];
  }
  return "Unknown";
}

const char* attrKindName(AttributeMutator::Kind kind) {
  switch (kind) {
#define KIND_NAME(name, store_ok)    \
  case AttributeMutator::Kind::name: \
    return #name;
    CINDERX_FOREACH_ATTR_KIND(KIND_NAME)
#undef KIND_NAME
    default:
      return "unknown";
  }
}
} // namespace

void HIRPrinter::indent() {
  indent_level_ += 1;
}

std::ostream& HIRPrinter::indented(std::ostream& os) {
  os << line_prefix_;
  for (int i = 0; i < indent_level_; i++) {
    os << "  ";
  }
  return os;
}

void HIRPrinter::dedent() {
  indent_level_ -= 1;
}

void HIRPrinter::print(std::ostream& os, const Function& func) {
  func_ = &func;
  SCOPE_EXIT(func_ = nullptr);

  fmt::print(
      os,
      "fun {} {{\n",
      func.fullname.empty() ? "<unknown>" : func.fullname.c_str());
  indent();
  print(os, func.cfg);
  dedent();
  os << "}\n";
}

void HIRPrinter::print(std::ostream& os, const CFG& cfg) {
  auto start = cfg.entry_block;
  std::vector<BasicBlock*> blocks = cfg.getRPOTraversal(start);
  auto last_block = blocks.back();
  for (auto block : blocks) {
    print(os, *block);
    if (block != last_block) {
      os << '\n';
    }
  }
}

void HIRPrinter::print(std::ostream& os, const BasicBlock& block) {
  indented(os);
  fmt::print(os, "bb {}", block.id);
  auto& in_edges = block.inEdges();
  if (!in_edges.empty()) {
    std::vector<const Edge*> edges(in_edges.begin(), in_edges.end());
    std::sort(edges.begin(), edges.end(), [](auto& e1, auto& e2) {
      return e1->from()->id < e2->from()->id;
    });
    os << " (preds ";
    auto sep = "";
    for (auto edge : edges) {
      fmt::print(os, "{}{}", sep, edge->from()->id);
      sep = ", ";
    }
    os << ")";
  }
  os << " {\n";
  indent();
  for (auto& instr : block) {
    print(os, instr);
    os << '\n';
  }
  dedent();
  indented(os) << "}\n";
}

static void print_reg_states(
    std::ostream& os,
    const std::vector<RegState>& reg_states) {
  auto rss = reg_states;
  std::sort(rss.begin(), rss.end(), [](RegState& a, RegState& b) {
    return a.reg->id() < b.reg->id();
  });
  os << fmt::format("<{}>", rss.size());
  if (!rss.empty()) {
    os << " ";
  }
  auto sep = "";
  for (auto& reg_state : rss) {
    const char* prefix = "?";
    switch (reg_state.value_kind) {
      case ValueKind::kSigned: {
        prefix = "s";
        break;
      }
      case ValueKind::kUnsigned: {
        prefix = "uns";
        break;
      }
      case ValueKind::kBool: {
        prefix = "bool";
        break;
      }
      case ValueKind::kDouble:
        prefix = "double";
        break;
      case ValueKind::kObject: {
        switch (reg_state.ref_kind) {
          case RefKind::kUncounted: {
            prefix = "unc";
            break;
          }
          case RefKind::kBorrowed: {
            prefix = "b";
            break;
          }
          case RefKind::kOwned: {
            prefix = "o";
            break;
          }
        }
        break;
      }
    }
    os << fmt::format("{}{}:{}", sep, prefix, *reg_state.reg);
    sep = " ";
  }
}

static const int kMaxASCII = 127;

static std::string escape_unicode(const char* data, Py_ssize_t size) {
  std::string ret = "\"";
  for (Py_ssize_t i = 0; i < size; ++i) {
    char c = data[i];
    switch (c) {
      case '"':
      case '\\':
        ret += '\\';
        ret += c;
        break;
      case '\n':
        ret += "\\n";
        break;
      default:
        if (static_cast<unsigned char>(c) > kMaxASCII) {
          ret += '\\';
          ret += std::to_string(static_cast<unsigned char>(c));
        } else {
          ret += c;
        }
        break;
    }
  }
  ret += '"';
  return ret;
}

static std::string escape_unicode(PyObject* str) {
  Py_ssize_t size;
  const char* data = PyUnicode_AsUTF8AndSize(str, &size);
  if (data == nullptr) {
    PyErr_Clear();
    return "";
  }
  return escape_unicode(data, size);
}

static std::string format_name_impl(Py_ssize_t idx, PyObject* names) {
  return fmt::format(
      "{}; {}", idx, escape_unicode(PyTuple_GET_ITEM(names, idx)));
}

static std::string
format_name(const Function* func, const Instr& instr, int idx) {
  auto code = func != nullptr ? func->codeFor(instr) : nullptr;
  if (idx < 0 || code == nullptr) {
    return fmt::format("{}", idx);
  }

  return format_name_impl(idx, code->co_names);
}

static Py_ssize_t find_direct_name_idx(
    const Function* func,
    const Instr& instr,
    BorrowedRef<PyUnicodeObject> name) {
  auto code = func != nullptr ? func->codeFor(instr) : nullptr;
  if (code != nullptr) {
    for (Py_ssize_t idx = 0; idx < PyTuple_GET_SIZE(code->co_names); ++idx) {
      if (PyTuple_GET_ITEM(code->co_names, idx) ==
          reinterpret_cast<PyObject*>(name.get())) {
        return idx;
      }
    }
  }
  return -1;
}

static std::string format_direct_name(
    const Function* func,
    const Instr& instr,
    BorrowedRef<PyUnicodeObject> name) {
  Py_ssize_t idx = find_direct_name_idx(func, instr, name);
  if (idx >= 0) {
    return format_name_impl(idx, func->codeFor(instr)->co_names);
  }
  return fmt::format("-1; {}", escape_unicode(name));
}

static std::string format_load_super(
    const Function* func,
    const LoadSuperBase& load) {
  auto code = func != nullptr ? func->codeFor(load) : nullptr;
  if (code == nullptr) {
    return fmt::format("{} {}", load.nameIdx(), load.noArgsInSuperCall());
  }
  return fmt::format(
      "{}, {}",
      format_name_impl(load.nameIdx(), code->co_names),
      load.noArgsInSuperCall());
}

static std::string
format_varname(const Function* func, const Instr& instr, int idx) {
  auto code = func != nullptr ? func->codeFor(instr) : nullptr;
  if (idx < 0 || code == nullptr) {
    return fmt::format("{}", idx);
  }

  auto names = Ref<>::steal(getVarnameTuple(code, &idx));
  return format_name_impl(idx, names);
}

static std::string format_immediates(
    const Function* func,
    const Instr& instr,
    bool symbolize_funcs,
    PointerFormat pointers) {
  switch (instr.opcode()) {
    case Opcode::kAssign:
    case Opcode::kBatchDecref:
    case Opcode::kBitCast:
    case Opcode::kBuildString:
    case Opcode::kBuildTemplate:
    case Opcode::kCheckErrOccurred:
    case Opcode::kCheckExc:
    case Opcode::kCheckNeg:
    case Opcode::kCheckSequenceBounds:
    case Opcode::kCIntToCBool:
    case Opcode::kCopyDictWithoutKeys:
    case Opcode::kDecref:
    case Opcode::kDeleteSubscr:
    case Opcode::kDeleteGlobal:
    case Opcode::kDeopt:
    case Opcode::kDictMerge:
    case Opcode::kDictSubscr:
    case Opcode::kLoadMappingArg:
    case Opcode::kDictUpdate:
    case Opcode::kEndGeneratorFrame:
    case Opcode::kEndInlinedFunction:
    case Opcode::kFormatWithSpec:
    case Opcode::kGetAIter:
    case Opcode::kGetANext:
    case Opcode::kGetIter:
    case Opcode::kGetLength:
    case Opcode::kGetTuple:
    case Opcode::kGuard:
    case Opcode::kIncref:
    case Opcode::kInitialYield:
    case Opcode::kInvokeIterNext:
    case Opcode::kIsCompactLong:
    case Opcode::kIsInstance:
    case Opcode::kIsNegativeAndErrOccurred:
    case Opcode::kIsTruthy:
    case Opcode::kListAppend:
    case Opcode::kListExtend:
    case Opcode::kListSubscr:
    case Opcode::kLoadCellItem:
    case Opcode::kLoadCurrentFunc:
    case Opcode::kLoadFrame:
    case Opcode::kLoadRecompileCounterAddr:
    case Opcode::kLoadEvalBreaker:
    case Opcode::kMaterializeRef:
    case Opcode::kAtQuiescentState:
    case Opcode::kLoadFieldAddress:
    case Opcode::kLoadVarObjectSize:
    case Opcode::kMakeCell:
    case Opcode::kMakeFunction:
    case Opcode::kMakeSet:
    case Opcode::kMakeTupleFromList:
    case Opcode::kMatchClass:
    case Opcode::kMatchKeys:
    case Opcode::kMergeSetUnpack:
    case Opcode::kPrimitiveBoxBool:
    case Opcode::kUnaryNot:
    case Opcode::kRaise:
    case Opcode::kRaiseUnhandled:
    case Opcode::kRunPeriodicTasks:
    case Opcode::kSend:
    case Opcode::kSetCurrentAwaiter:
    case Opcode::kSetCellItem:
    case Opcode::kSetDictItem:
    case Opcode::kSetSetItem:
    case Opcode::kSetUpdate:
    case Opcode::kSnapshot:
    case Opcode::kTagIfDeferred:
    case Opcode::kStealCellItem:
    case Opcode::kSwapCellItem:
    case Opcode::kStoreArrayItem:
    case Opcode::kStoreSubscr:
    case Opcode::kXDecref:
    case Opcode::kXIncref:
    case Opcode::kToBool:
    case Opcode::kUnicodeConcat:
    case Opcode::kUnicodeEqual:
    case Opcode::kUnicodeRepeat:
    case Opcode::kUnicodeSubscr:
    case Opcode::kUnreachable:
    case Opcode::kUseObj:
    case Opcode::kYieldValue: {
      return "";
    }
    case Opcode::kBeginInlinedFunction: {
      const auto& begin = static_cast<const BeginInlinedFunction&>(instr);
      if (begin.lazyFrames()) {
        return fmt::format("{}, lazy", begin.fullname());
      }
      return begin.fullname();
    }
    case Opcode::kLoadArrayItem: {
      const auto& load = static_cast<const LoadArrayItem&>(instr);
      std::string result;
      if (load.offset() != 0) {
        result = fmt::format("Offset[{}]", load.offset());
      }
      if (!load.borrowed()) {
        if (!result.empty()) {
          result += ", ";
        }
        result += "owned";
      }
      return result;
    }
    case Opcode::kLoadSplitDictItem: {
      const auto& load = static_cast<const LoadSplitDictItem&>(instr);
      return fmt::format("{}", load.itemIdx());
    }
    case Opcode::kReturn: {
      const auto& ret = static_cast<const Return&>(instr);
      return ret.type() != TObject ? ret.type().toString(pointers) : "";
    }
    case Opcode::kCallEx: {
      const auto& call = static_cast<const CallEx&>(instr);
      return fmt::format(
          "{}", (call.flags() & CallFlags::KwArgs) ? ", kwargs" : "");
    }
    case Opcode::kCallInd: {
      const auto& call = static_cast<const CallInd&>(instr);
      return fmt::format("{}", call.name());
    }
    case Opcode::kBinaryOp: {
      const auto& bin_op = static_cast<const BinaryOp&>(instr);
      return std::string{GetBinaryOpName(bin_op.op())};
    }
    case Opcode::kUnaryOp: {
      const auto& unary_op = static_cast<const UnaryOp&>(instr);
      return std::string{GetUnaryOpName(unary_op.op())};
    }
    case Opcode::kBranch: {
      const auto& branch = static_cast<const Branch&>(instr);
      return fmt::format("{}", branch.target()->id);
    }
    case Opcode::kVectorCall: {
      const auto& call = static_cast<const VectorCall&>(instr);
      return fmt::format(
          "{}{}{}{}",
          call.numArgs(),
          (call.flags() & CallFlags::KwArgs) ? ", kwnames" : "",
          (call.flags() & CallFlags::Static) ? ", static" : "",
          (call.flags() & CallFlags::NoInline) ? ", noinline" : "");
    }
    case Opcode::kCallCFunc: {
      const auto& call = static_cast<const CallCFunc&>(instr);
      return std::string{call.funcName()};
    }
    case Opcode::kCallIntrinsic: {
      const auto& call = static_cast<const CallIntrinsic&>(instr);
#if PY_VERSION_HEX >= 0x030E0000
      switch (call.numOperands()) {
        case 1:
          return _PyIntrinsics_UnaryFunctions[call.index()].name;
        case 2:
          return _PyIntrinsics_BinaryFunctions[call.index()].name;
        default:
          JIT_ABORT("Invalid number of intrinsic args: {}", call.numOperands());
      }
#else
      return fmt::format("{}", call.index());
#endif
    }
    case Opcode::kCallMethod: {
      const auto& call = static_cast<const CallMethod&>(instr);
      return fmt::format("{}", call.numOperands());
    }
    case Opcode::kClearFrameLocals: {
      const auto& clear = static_cast<const ClearFrameLocals&>(instr);
      return fmt::format("{}", clear.numLocals());
    }
    case Opcode::kMaterializeFrameLocals:
      return fmt::format("{}", instr.numOperands());
    case Opcode::kCallStatic: {
      const auto& call = static_cast<const CallStatic&>(instr);
      if (!call.name().empty() && symbolize_funcs) {
        return fmt::format(
            "{}@{}, {}",
            call.name(),
            getPrintablePointer(call.addr(), pointers),
            call.numOperands());
      }
      return fmt::format(
          "{}, {}",
          getPrintablePointer(call.addr(), pointers),
          call.numOperands());
    }
    case Opcode::kCallStaticRetVoid: {
      const auto& call = static_cast<const CallStaticRetVoid&>(instr);
      if (!call.name().empty()) {
        return fmt::format(
            "{}@{}, {}",
            call.name(),
            getPrintablePointer(call.addr(), pointers),
            call.numOperands());
      }
      return fmt::format(
          "{}, {}",
          getPrintablePointer(call.addr(), pointers),
          call.numOperands());
    }
    case Opcode::kInvokeStaticFunction: {
      const auto& call = static_cast<const InvokeStaticFunction&>(instr);
      return fmt::format(
          "{}.{}, {}, {}",
          PyUnicode_AsUTF8(call.func()->func_module),
          PyUnicode_AsUTF8(call.func()->func_qualname),
          call.numOperands(),
          call.retType().toString(pointers));
    }
    case Opcode::kInitFrameCellVars: {
      const auto& init = static_cast<const InitFrameCellVars&>(instr);
      return fmt::format("{}", init.numCellVars());
    }
    case Opcode::kLoadField: {
      const auto& lf = static_cast<const LoadField&>(instr);
      std::size_t offset = lf.offset();
#ifdef Py_TRACE_REFS
      // Keep these stable from the offset of ob_refcnt, in trace refs
      // we have 2 extra next/prev pointers linking all objects together
      offset -= (sizeof(PyObject*) * 2);
#endif

      return fmt::format(
          "{}@{}, {}, {}",
          lf.name(),
          offset,
          lf.type().toString(pointers),
          lf.borrowed() ? "borrowed" : "owned");
    }
    case Opcode::kLoadInd: {
      const auto& load = static_cast<const LoadInd&>(instr);
      return fmt::format("{}, {}", load.addr(), load.type().toString(pointers));
    }
    case Opcode::kStoreField: {
      const auto& sf = static_cast<const StoreField&>(instr);
      return fmt::format("{}@{}", sf.name(), sf.offset());
    }
    case Opcode::kCast: {
      const auto& cast = static_cast<const Cast&>(instr);
      std::string result = cast.pytype()->tp_name;
      if (cast.exact()) {
        result = fmt::format("Exact[{}]", result);
      }
      if (cast.optional()) {
        result = fmt::format("Optional[{}]", result);
      }
      return result;
    }
    case Opcode::kTpAlloc: {
      const auto& tp_alloc = static_cast<const TpAlloc&>(instr);
      return fmt::format("{}", tp_alloc.pytype()->tp_name);
    }
    case Opcode::kCompare: {
      const auto& cmp = static_cast<const Compare&>(instr);
      return std::string{GetCompareOpName(cmp.op())};
    }
    case Opcode::kLongCompare: {
      const auto& cmp = static_cast<const LongCompare&>(instr);
      return std::string{GetCompareOpName(cmp.op())};
    }
    case Opcode::kUnicodeCompare: {
      const auto& cmp = static_cast<const UnicodeCompare&>(instr);
      return std::string{GetCompareOpName(cmp.op())};
    }
    case Opcode::kLongBinaryOp: {
      const auto& bin = static_cast<const LongBinaryOp&>(instr);
      return std::string{GetBinaryOpName(bin.op())};
    }
    case Opcode::kFloatBinaryOp: {
      const auto& bin = static_cast<const FloatBinaryOp&>(instr);
      return std::string{GetBinaryOpName(bin.op())};
    }
    case Opcode::kCompareBool: {
      const auto& cmp = static_cast<const Compare&>(instr);
      return std::string{GetCompareOpName(cmp.op())};
    }
    case Opcode::kPrimitiveConvert: {
      const auto& conv = static_cast<const PrimitiveConvert&>(instr);
      return conv.type().toString(pointers);
    }
    case Opcode::kPrimitiveUnaryOp: {
      const auto& unary = static_cast<const PrimitiveUnaryOp&>(instr);
      return std::string{GetPrimitiveUnaryOpName(unary.op())};
    }
    case Opcode::kCondBranch:
    case Opcode::kCondBranchIterNotDone:
    case Opcode::kCondBranchCheckType: {
      const auto& cond = static_cast<const CondBranchBase&>(instr);
      auto targets =
          fmt::format("{}, {}", cond.true_bb()->id, cond.false_bb()->id);
      if (cond.isCondBranchCheckType()) {
        Type type = static_cast<const CondBranchCheckType&>(cond).type();
        return fmt::format("{}, {}", targets, type.toString(pointers));
      }
      return targets;
    }
    case Opcode::kDoubleBinaryOp: {
      const auto& bin_op = static_cast<const DoubleBinaryOp&>(instr);
      return std::string{GetBinaryOpName(bin_op.op())};
    }
    case Opcode::kLoadArg: {
      const auto& load = static_cast<const LoadArg&>(instr);
      auto varname = format_varname(func, load, load.argIdx());
      if (load.type() == TObject) {
        return varname;
      }
      return fmt::format("{}, {}", varname, load.type().toString(pointers));
    }
    case Opcode::kLoadAttrSpecial: {
      const auto& load = static_cast<const LoadAttrSpecial&>(instr);
      return fmt::format("\"{}\"", repr(load.id()));
    }
    case Opcode::kLoadMethod:
    case Opcode::kLoadModuleMethodCached: {
      const auto& load = static_cast<const LoadMethodBase&>(instr);
      return format_name(func, load, load.nameIdx());
    }
    case Opcode::kLoadMethodSuper: {
      return format_load_super(func, static_cast<const LoadSuperBase&>(instr));
    }
    case Opcode::kLoadAttrSuper: {
      return format_load_super(func, static_cast<const LoadSuperBase&>(instr));
    }
    case Opcode::kLoadConst: {
      const auto& load = static_cast<const LoadConst&>(instr);
      return fmt::format("{}", load.type().toString(pointers));
    }
    case Opcode::kLoadFunctionIndirect: {
      const auto& load = static_cast<const LoadFunctionIndirect&>(instr);
      PyObject* py_func = *load.funcptr();
      const char* name;
      if (PyFunction_Check(py_func)) {
        name = PyUnicode_AsUTF8(((PyFunctionObject*)py_func)->func_name);
      } else {
        name = Py_TYPE(py_func)->tp_name;
      }
      return fmt::format("{}", name);
    }
    case Opcode::kIntBinaryOp: {
      const auto& bin_op = static_cast<const IntBinaryOp&>(instr);
      return std::string{GetBinaryOpName(bin_op.op())};
    }
    case Opcode::kPrimitiveCompare: {
      const auto& cmp = static_cast<const PrimitiveCompare&>(instr);
      return std::string{GetPrimitiveCompareOpName(cmp.op())};
    }
    case Opcode::kPrimitiveBox: {
      const auto& box = static_cast<const PrimitiveBox&>(instr);
      return fmt::format("{}", box.type().toString(pointers));
    }
    case Opcode::kPrimitiveUnbox: {
      const auto& unbox = static_cast<const PrimitiveUnbox&>(instr);
      return fmt::format("{}", unbox.type().toString(pointers));
    }
    case Opcode::kIndexUnbox: {
      const auto& unbox = static_cast<const IndexUnbox&>(instr);
      return fmt::format(
          "{}", reinterpret_cast<PyTypeObject*>(unbox.exception())->tp_name);
    }
    case Opcode::kLoadGlobalCached: {
      const auto& load = static_cast<const LoadGlobalCached&>(instr);
      return format_name(func, load, load.nameIdx());
    }
    case Opcode::kLoadGlobal: {
      const auto& load = static_cast<const LoadGlobal&>(instr);
      return format_name(func, load, load.nameIdx());
    }
    case Opcode::kInitListElements: {
      const auto& init = static_cast<const InitListElements&>(instr);
      return fmt::format("{}", init.nvalues());
    }
    case Opcode::kInitTupleElements: {
      const auto& init = static_cast<const InitTupleElements&>(instr);
      return fmt::format("{}", init.nvalues());
    }
    case Opcode::kMakeList: {
      const auto& make = static_cast<const MakeList&>(instr);
      return fmt::format("{}", make.nvalues());
    }
    case Opcode::kMakeTuple: {
      const auto& make = static_cast<const MakeTuple&>(instr);
      return fmt::format("{}", make.nvalues());
    }
    case Opcode::kLoadTupleItem: {
      const auto& loaditem = static_cast<const LoadTupleItem&>(instr);
      return fmt::format("{}", loaditem.idx());
    }
    case Opcode::kMakeCheckedDict: {
      const auto& makedict = static_cast<const MakeCheckedDict&>(instr);
      return fmt::format(
          "{} {}", makedict.type().toString(pointers), makedict.getCapacity());
    }
    case Opcode::kMakeCheckedList: {
      const auto& makelist = static_cast<const MakeCheckedList&>(instr);
      return fmt::format(
          "{} {}", makelist.type().toString(pointers), makelist.nvalues());
    }
    case Opcode::kMakeDict: {
      const auto& makedict = static_cast<const MakeDict&>(instr);
      return fmt::format("{}", makedict.getCapacity());
    }
    case Opcode::kPhi: {
      const auto& phi = static_cast<const Phi&>(instr);
      std::stringstream ss;
      bool first = true;
      for (auto& bb : phi.basicBlocks()) {
        if (first) {
          first = false;
        } else {
          ss << ", ";
        }
        ss << bb->id;
      }

      return ss.str();
    }
    case Opcode::kLoadAttr: {
      const auto& load = static_cast<const LoadAttr&>(instr);
      std::string name = format_direct_name(func, load, load.name());
      return load.hasDefault() ? fmt::format("{}, default", name) : name;
    }
    case Opcode::kLoadModuleAttrCached: {
      const auto& load = static_cast<const LoadModuleAttrCached&>(instr);
      return format_direct_name(func, load, load.name());
    }
    case Opcode::kDeleteAttr:
    case Opcode::kStoreAttr: {
      const auto& named = static_cast<const DeoptBaseWithNameIdx&>(instr);
      return format_name(func, named, named.nameIdx());
    }
    case Opcode::kInPlaceOp: {
      const auto& inplace_op = static_cast<const InPlaceOp&>(instr);
      return std::string{GetInPlaceOpName(inplace_op.op())};
    }
    case Opcode::kBuildSlice: {
      const auto& build_slice = static_cast<const BuildSlice&>(instr);
      return fmt::format("{}", build_slice.numOperands());
    }
    case Opcode::kLoadTypeAttrCacheEntryType: {
      const auto& i = static_cast<const LoadTypeAttrCacheEntryType&>(instr);
      return fmt::format("{}", i.cacheId());
    }
    case Opcode::kLoadTypeAttrCacheEntryValue: {
      const auto& i = static_cast<const LoadTypeAttrCacheEntryValue&>(instr);
      return fmt::format("{}", i.cacheId());
    }
    case Opcode::kFillTypeAttrCache: {
      const auto& ftac = static_cast<const FillTypeAttrCache&>(instr);
      return fmt::format(
          "{}, {}",
          ftac.cacheId(),
          format_direct_name(func, ftac, ftac.name()));
    }
    case Opcode::kLoadTypeMethodCacheEntryValue: {
      const auto& i = static_cast<const LoadTypeMethodCacheEntryValue&>(instr);
      return fmt::format("{}", i.cacheId());
    }
    case Opcode::kLoadTypeMethodCacheEntryType: {
      const auto& i = static_cast<const LoadTypeMethodCacheEntryType&>(instr);
      return fmt::format("{}", i.cacheId());
    }
    case Opcode::kFillTypeMethodCache: {
      const auto& ftmc = static_cast<const FillTypeMethodCache&>(instr);
      return fmt::format("{}, {}", ftmc.cacheId(), ftmc.nameIdx());
    }
    case Opcode::kSetFunctionAttr: {
      const auto& set_fn_attr = static_cast<const SetFunctionAttr&>(instr);
      return fmt::format("{}", functionFieldName(set_fn_attr.field()));
    }
    case Opcode::kCheckField:
    case Opcode::kCheckFreevar:
    case Opcode::kCheckVar: {
      const auto& check = static_cast<const CheckBaseWithName&>(instr);
      return escape_unicode(check.name());
    }
    case Opcode::kGuardIs: {
      const auto& gs = static_cast<const GuardIs&>(instr);
      return fmt::format("{}", getPrintablePointer(gs.target(), pointers));
    }
    case Opcode::kGuardType: {
      const auto& gs = static_cast<const GuardType&>(instr);
      return fmt::format("{}", gs.target().toString(pointers));
    }
    case Opcode::kHintType: {
      std::ostringstream os;
      auto profile_sep = "";
      const auto& hint = static_cast<const HintType&>(instr);
      os << fmt::format("{}, ", hint.numOperands());
      for (auto types_seen : hint.seenTypes()) {
        os << fmt::format("{}<", profile_sep);
        auto type_sep = "";
        for (auto type : types_seen) {
          os << fmt::format("{}{}", type_sep, type.toString(pointers));
          type_sep = ", ";
        }
        os << ">";
        profile_sep = ", ";
      }
      return os.str();
    }
    case Opcode::kProfileUseTypes: {
      const auto& use = static_cast<const ProfileUseTypes&>(instr);
      std::ostringstream os;
      os << "offset<";
      os << fmt::format("{}", use.location().bytecode_offset.asIndex());
      os << ">, ";
      const ProfileEntry& payload = use.entry();
      if (const auto* binop = std::get_if<BinaryOpProfile>(&payload)) {
        os << fmt::format(
            "binary<{}, {}>",
            binop->left_type.toString(pointers),
            binop->right_type.toString(pointers));
      } else if (const auto* compare = std::get_if<CompareProfile>(&payload)) {
        os << fmt::format(
            "compare<{}, {}>",
            compare->left_type.toString(pointers),
            compare->right_type.toString(pointers));
      } else if (
          const auto* load_attr = std::get_if<LoadAttrProfile>(&payload)) {
        os << "loadattr<";
        if (load_attr->polymorphic) {
          os << "polymorphic";
        } else {
          os
              << (load_attr->receiver_type != nullptr
                      ? load_attr->receiver_type->tp_name
                      : "null");
          if (load_attr->kind.has_value()) {
            os << fmt::format(", {}", attrKindName(*load_attr->kind));
          }
        }
        os << ">";

      } else {
        const auto& store_attr = std::get<StoreAttrProfile>(payload);
        os << "storeattr<";
        if (store_attr.polymorphic) {
          os << "polymorphic";
        } else {
          os
              << (store_attr.receiver_type != nullptr
                      ? store_attr.receiver_type->tp_name
                      : "null");
          if (store_attr.kind.has_value()) {
            os << fmt::format(", {}", attrKindName(*store_attr.kind));
          }
        }
        os << ">";
      }
      return os.str();
    }
    case Opcode::kUseType: {
      const auto& gs = static_cast<const UseType&>(instr);
      return fmt::format("{}", gs.type().toString(pointers));
    }
    case Opcode::kRaiseAwaitableError: {
      const auto& ra = static_cast<const RaiseAwaitableError&>(instr);
      return ra.isAEnter() ? "__aenter__" : "__aexit__";
    }
    case Opcode::kRaiseStatic: {
      const auto& pyerr = static_cast<const RaiseStatic&>(instr);
      std::ostringstream os;
      print_reg_states(os, pyerr.liveRegs());
      return fmt::format(
          "{}, \"{}\", <{}>",
          PyExceptionClass_Name(pyerr.excType()),
          pyerr.fmt(),
          os.str());
    }
    case Opcode::kImportFrom: {
      const auto& import_from = static_cast<const ImportFrom&>(instr);
      return format_name(func, import_from, import_from.nameIdx());
    }
    case Opcode::kImportName: {
      const auto& import_name = static_cast<const ImportName&>(instr);
      return format_name(func, import_name, import_name.nameIdx());
    }
    case Opcode::kEagerImportName: {
      const auto& eager_import_name =
          static_cast<const EagerImportName&>(instr);
      return format_name(func, eager_import_name, eager_import_name.nameIdx());
    }
    case Opcode::kRefineType: {
      const auto& rt = static_cast<const RefineType&>(instr);
      return rt.type().toString(pointers);
    }
    case Opcode::kFormatValue: {
      int conversion = static_cast<const FormatValue&>(instr).conversion();
      return fvc_to_string(conversion);
    }
    case Opcode::kUnpackExToTuple: {
      const auto& i = static_cast<const UnpackExToTuple&>(instr);
      return fmt::format("{}, {}", i.before(), i.after());
    }
    case Opcode::kReserveStack: {
      const auto& i = static_cast<const ReserveStack&>(instr);
      return fmt::format("{}", i.numWords());
    }
    case Opcode::kUnpackSequence: {
      const auto& i = static_cast<const UnpackSequence&>(instr);
      return fmt::format("{}", i.count());
    }
    case Opcode::kDeoptPatchpoint: {
      const auto& dp = static_cast<const DeoptPatchpoint&>(instr);
      auto patcher = dp.patcher();
      if (patcher->isLinked()) {
        return fmt::format(
            "{} -> {}",
            getPrintablePointer(patcher->patchpoint(), pointers),
            getPrintablePointer(patcher->jumpTarget(), pointers));
      }
      return fmt::format(
          "Patcher {}", getPrintablePointer(dp.patcher(), pointers));
    }
    case Opcode::kUpdatePrevInstr: {
      const auto& upi = static_cast<const UpdatePrevInstr&>(instr);
      return fmt::format(
          "idx:{} line_no:{}: {}",
          upi.bytecodeOffset().asIndex(),
          upi.lineNo(),
          upi.parent() != nullptr ? "has parent" : "no parent");
    }
    case Opcode::kBuildInterpolation: {
      const auto& bi = static_cast<const BuildInterpolation&>(instr);
      return fvc_to_string(bi.conversion());
    }
    case Opcode::kLoadSpecial: {
#if PY_VERSION_HEX >= 0x030E0000
      const auto& ls = static_cast<const LoadSpecial&>(instr);
      switch (ls.specialIdx()) {
        case SPECIAL___ENTER__:
          return "__enter__";
        case SPECIAL___EXIT__:
          return "__exit__";
        case SPECIAL___AENTER__:
          return "__aenter__";
        case SPECIAL___AEXIT__:
          return "__aexit__";
        default:
          JIT_ABORT("Unknown special index: {}", ls.specialIdx());
      }
#else
      JIT_ABORT("LoadSpecial not supported before 3.14");
#endif
    }
    case Opcode::kConvertValue: {
      const auto& cv = static_cast<const ConvertValue&>(instr);
      return fvc_to_string(cv.converterIdx());
    }
  }
  JIT_ABORT("Invalid opcode {}", static_cast<int>(instr.opcode()));
}

void HIRPrinter::print(std::ostream& os, const Instr& instr) {
  indented(os);
  if (instr.numOutputs() > 0) {
    std::string_view sep;
    for (Register* dst : instr.outputs()) {
      os << sep << *dst;
      if (dst->type() != TTop) {
        os << ":" << dst->type().toString(pointers_);
      }
      sep = ", ";
    }
    os << " = ";
  }
  os << instr.opname();

  auto immed = format_immediates(func_, instr, symbolize_, pointers_);
  if (!immed.empty()) {
    os << "<" << immed << ">";
  }
  for (size_t i = 0, n = instr.numOperands(); i < n; ++i) {
    auto op = instr.getOperand(i);
    if (op != nullptr) {
      os << " " << *op;
    } else {
      os << " nullptr";
    }
  }

  if (instr.isSnapshot() && !full_snapshots_) {
    return;
  }
  auto fs = get_frame_state(instr);
  auto db = instr.asDeoptBase();
  if (db != nullptr) {
    os << " {\n";
    indent();
    // Opcode kinds render as the instruction's opcode, which is already
    // printed; only print descriptions that setDescr() overrode.
    if (db->descr() != DeoptDescr::kNone && !deoptDescrIsOpcode(db->descr())) {
      indented(os) << fmt::format("Descr '{}'\n", db->descrString());
    }
    if (Register* guilty_reg = db->guiltyReg()) {
      indented(os) << fmt::format("GuiltyReg {}\n", *guilty_reg);
    }
    if (db->liveRegs().size() > 0) {
      indented(os) << "LiveValues";
      print_reg_states(os, db->liveRegs());
      os << '\n';
    }
    if (fs != nullptr) {
      indented(os) << "FrameState {\n";
      indent();
      print(os, *fs);
      dedent();
      indented(os) << "}\n";
    }
    dedent();
    indented(os) << "}";
  } else if (fs != nullptr) {
    os << " {\n";
    indent();
    print(os, *fs);
    dedent();
    indented(os) << "}";
  }
}

void HIRPrinter::print(std::ostream& os, const FrameState& state) {
  indented(os) << "CurInstrOffset " << state.cur_instr_offs << '\n';

  auto nlocals = state.nlocals;
  if (nlocals > 0) {
    indented(os) << "Locals<" << nlocals << ">";
    for (int i = 0; i < nlocals; ++i) {
      auto reg = state.localsplus[i];
      if (reg == nullptr) {
        os << " <null>";
      } else {
        os << " " << *reg;
      }
    }
    os << '\n';
  }

  auto nlocalsplus = state.localsplus.size();
  auto ncells = nlocalsplus - state.nlocals;
  if (ncells > 0) {
    indented(os) << "Cells<" << ncells << ">";
    for (int i = nlocals; i < nlocalsplus; ++i) {
      auto reg = state.localsplus[i];
      if (reg == nullptr) {
        os << " <null>";
      } else {
        os << " " << *reg;
      }
    }
    os << '\n';
  }

  auto opstack_size = state.stack.size();
  if (opstack_size > 0) {
    indented(os) << "Stack<" << opstack_size << ">";
    for (std::size_t i = 0; i < opstack_size; i++) {
      os << " " << *state.stack.at(i);
    }
    os << '\n';
  }

  auto& bs = state.block_stack;
  if (!bs.isEmpty()) {
    indented(os) << "BlockStack {\n";
    indent();
    for (const auto& entry : bs) {
      indented(os) << fmt::format(
          "Opcode {} HandlerOff {} StackLevel {}\n",
          entry.opcode,
          entry.handler_off,
          entry.stack_level);
    }
    dedent();
    indented(os) << "}" << '\n';
  }
}

HIRPrinter& HIRPrinter::setPointerFormat(PointerFormat pointers) {
  pointers_ = pointers;
  return *this;
}

HIRPrinter& HIRPrinter::setFullSnapshots(bool full) {
  full_snapshots_ = full;
  return *this;
}

HIRPrinter& HIRPrinter::setLinePrefix(std::string_view prefix) {
  line_prefix_ = std::string{prefix};
  return *this;
}

std::ostream& operator<<(std::ostream& os, const Function& func) {
  HIRPrinter{}.print(os, func);
  return os;
}

std::ostream& operator<<(std::ostream& os, const CFG& cfg) {
  HIRPrinter{}.print(os, cfg);
  return os;
}

std::ostream& operator<<(std::ostream& os, const BasicBlock& block) {
  HIRPrinter{}.print(os, block);
  return os;
}

std::ostream& operator<<(std::ostream& os, const Instr& instr) {
  HIRPrinter{}.print(os, instr);
  return os;
}

std::ostream& operator<<(std::ostream& os, const FrameState& state) {
  HIRPrinter{}.print(os, state);
  return os;
}

} // namespace cinderx::jit::hir
