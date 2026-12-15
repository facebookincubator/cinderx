// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/jit_rt.h"

#include "internal/pycore_call.h"
#include "internal/pycore_ceval.h"
#include "internal/pycore_interp.h"
#include "internal/pycore_object.h"
#include "internal/pycore_pyerrors.h"
#include "internal/pycore_pystate.h"

#include "cinderx/Common/dict.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Common/string.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/interpreter.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/generators_rt.h"
#include "cinderx/Jit/lir/interpframe.h"
#include "cinderx/Jit/threaded_compile.h"
// NOLINTNEXTLINE(facebook-unused-include-check)
#include "cinderx/Immortalize/immortalize.h"
#include "cinderx/StaticPython/checked_dict.h"
#include "cinderx/StaticPython/classloader.h"
#include "cinderx/UpstreamBorrow/borrowed.h"

#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_stackref.h"
#include "internal/pycore_unicodeobject.h"
#endif

#if PY_VERSION_HEX >= 0x030F0000
#include "internal/pycore_import.h" // _PyImport_LoadLazyImportTstate
#include "internal/pycore_lazyimportobject.h" // PyLazyImport_CheckExact
#endif

#include "internal/pycore_typeobject.h"

#ifdef Py_GIL_DISABLED
#include "internal/pycore_gc.h"
#include "internal/pycore_qsbr.h"
#endif

#include <bit>
#include <cmath>
#include <iterator>
#include <span>
#include <type_traits>
#include <vector>

using namespace cinderx;
using namespace cinderx::jit;

namespace cinderx::jit::codegen {

// Defined in Jit/codegen/gen_asm.cpp.  Windows x64 only ABI bridge for the
// struct-returning reentry helpers (see invokeStaticReentry below).
void* getStaticReentryTrampoline(bool fp);

} // namespace cinderx::jit::codegen

namespace cinderx::jit {

PyObject* JitFunc_FixAnnotateQualname(PyObject* func) {
#if PY_VERSION_HEX >= 0x030E0000
  auto func_obj = reinterpret_cast<PyFunctionObject*>(func);
  PyObject* annotate = func_obj->func_annotate;
  if (annotate != nullptr && PyFunction_Check(annotate)) {
    PyObject* qualname =
        PyUnicode_FromFormat("%U.__annotate__", func_obj->func_qualname);
    if (qualname == nullptr) {
      return nullptr;
    }
    // Like the interpreter's SET_FUNCTION_ATTRIBUTE, and unlike
    // func_set_qualname(), this takes no critical section: both functions
    // were just created by MAKE_FUNCTION and have not been shared with other
    // threads yet.
    Py_SETREF(
        reinterpret_cast<PyFunctionObject*>(annotate)->func_qualname, qualname);
  }
#endif
  Py_RETURN_NONE;
}

} // namespace cinderx::jit

namespace cinderx::jit::rt {

static int bindKeywords(
    PyObject** args,
    PyObject* kwnames,
    std::span<PyObject*>& arg_space,
    Py_ssize_t argcount,
    PyCodeObject* co,
    BorrowedRef<PyObject> kwdict) {
  PyObject* const* names = &PyTuple_GET_ITEM(co->co_localsplusnames, 0);
  const Py_ssize_t first = co->co_posonlyargcount;
  const auto end = static_cast<Py_ssize_t>(arg_space.size());
  // Keyword arguments usually come in parameter order, so start looking for
  // each one right after the previous match.
  Py_ssize_t start = first;

  // Handle keyword arguments passed as two strided arrays
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(kwnames); i++) {
    PyObject* keyword = PyTuple_GET_ITEM(kwnames, i);
    PyObject* value = args[argcount + i];
    Py_ssize_t j;

    if (keyword == nullptr || !PyUnicode_Check(keyword)) {
      return 0;
    }

    // Speed hack: do raw pointer compares. As names are
    //    normally interned this should almost always hit.
    for (j = start; j < end; j++) {
      if (names[j] == keyword) {
        goto kw_found;
      }
    }
    for (j = first; j < start; j++) {
      if (names[j] == keyword) {
        goto kw_found;
      }
    }

    // Slow fallback, just in case
    for (j = first; j < end; j++) {
      int cmp = PyObject_RichCompareBool(keyword, names[j], Py_EQ);
      if (cmp > 0) {
        goto kw_found;
      } else if (cmp < 0) {
        return 0;
      }
    }

    if (kwdict == nullptr || PyDict_SetItem(kwdict, keyword, value) == -1) {
      return 0;
    }
    continue;

  kw_found:
    if (arg_space[j] != nullptr) {
      return 0;
    }
    arg_space[j] = value;
    start = j + 1 < end ? j + 1 : first;
  }
  return 1;
}

static int bindDefaults(
    Py_ssize_t argcount,
    std::span<PyObject*>& arg_space,
    PyCodeObject* co,
    PyFunctionObject* func,
    Ref<>& defaults_ref) {
  // Add missing positional arguments (copy default values from defs)
  if (argcount < co->co_argcount) {
    PyObject* defaults = func->func_defaults;
    Py_ssize_t defcount = defaults == nullptr ? 0 : PyTuple_GET_SIZE(defaults);
    Py_ssize_t first_default_arg = co->co_argcount - defcount;

    // Any unset slot before the defaults region means we are missing
    // a required positional argument.
    for (Py_ssize_t i = argcount; i < first_default_arg; i++) {
      if (arg_space[i] == nullptr) {
        return 0;
      }
    }

    if (defaults != nullptr) {
      defaults_ref = Ref<>::create(defaults);
      PyObject* const* defs = &((PyTupleObject*)defaults)->ob_item[0];
      // Only slots in the defaults-covered tail can still need filling.
      Py_ssize_t arg_index = std::max(argcount, first_default_arg);
      for (; arg_index < co->co_argcount; arg_index++) {
        if (arg_space[arg_index] == nullptr) {
          Py_ssize_t def_index = arg_index - first_default_arg;
          arg_space[arg_index] = defs[def_index];
        }
      }
    }
  }
  return 1;
}

// This is mostly taken from ceval.c _PyEval_EvalCodeWithName
// We use the same logic to turn **args, nargsf, and kwnames into
// **args / nargsf.
// One significant difference is we don't incref the args in the new array.
// The caller owns what was passed, and keeps the out-parameters alive for the
// call: they own everything else bound, including the defaults, which the
// callee can replace or mutate while it is still using them.  `kwdefaults` has
// one slot per keyword-only parameter and receives a new reference to each
// keyword-only default bound.
static int bindKeywordArgs(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames,
    std::span<PyObject*>& arg_space,
    Ref<PyObject>& kwdict,
    Ref<PyObject>& varargs,
    Ref<>& defaults,
    std::span<PyObject*> kwdefaults) {
  PyCodeObject* co = (PyCodeObject*)func->func_code;
  Py_ssize_t argcount = PyVectorcall_NARGS(nargsf);

  for (int i = 0; i < arg_space.size(); i++) {
    JIT_DCHECK(arg_space[i] == nullptr, "should be initialized");
  }

  // Copy all positional arguments into local variables
  Py_ssize_t n = std::min<Py_ssize_t>(argcount, co->co_argcount);
  for (Py_ssize_t j = 0; j < n; j++) {
    arg_space[j] = args[j];
  }

  // Create a dictionary for keyword parameters (**kwags)
  if (co->co_flags & CO_VARKEYWORDS) {
    kwdict = Ref<>::steal(PyDict_New());
    if (kwdict == nullptr) {
      return 0;
    }
    arg_space[arg_space.size() - 1] = kwdict;
  }

  // Pack other positional arguments into the *args argument
  if (co->co_flags & CO_VARARGS) {
    varargs = Ref<>::steal(Cix_PyTuple_FromArray(args + n, argcount - n));
    if (varargs == nullptr) {
      return 0;
    }

    Py_ssize_t i = arg_space.size() - 1;
    if (co->co_flags & CO_VARKEYWORDS) {
      i--;
    }
    arg_space[i] = varargs;
  }

  // Handle keyword arguments passed as two strided arrays
  if (kwnames != nullptr &&
      !bindKeywords(args, kwnames, arg_space, argcount, co, kwdict)) {
    return 0;
  }

  // Check the number of positional arguments
  if ((argcount > co->co_argcount) && !(co->co_flags & CO_VARARGS)) {
    return 0;
  }

  // Add missing positional arguments (copy default values from defs)
  if (!bindDefaults(argcount, arg_space, co, func, defaults)) {
    return 0;
  }

  // Add missing keyword arguments (copy default values from kwdefs)
  if (co->co_kwonlyargcount > 0) {
    Py_ssize_t missing = 0;
    PyObject* kwdefs = func->func_kwdefaults;
    for (Py_ssize_t i = co->co_argcount;
         i < co->co_argcount + co->co_kwonlyargcount;
         i++) {
      PyObject* name;
      if (arg_space[i] != nullptr) {
        continue;
      }
      name = getVarname(co, i);
      if (kwdefs != nullptr) {
        Ref<> def = getDictRef(kwdefs, name);
        if (def != nullptr) {
          arg_space[i] = def;
          kwdefaults[i - co->co_argcount] = def.release();
          continue;
        } else if (_PyErr_Occurred(_PyThreadState_GET())) {
          return 0;
        }
      }
      missing++;
    }
    if (missing) {
      return 0;
    }
  }

  return 1;
}

static int bindKeywordArgsSimple(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames,
    std::span<PyObject*>& arg_space,
    Ref<>& defaults) {
  PyCodeObject* co = (PyCodeObject*)func->func_code;
  Py_ssize_t argcount = PyVectorcall_NARGS(nargsf);
  if (argcount > co->co_argcount) {
    return 0;
  }

  // Copy all positional arguments into local variables
  Py_ssize_t n = std::min<Py_ssize_t>(argcount, co->co_argcount);

  for (Py_ssize_t j = 0; j < n; j++) {
    arg_space[j] = args[j];
  }

  for (int i = n; i < arg_space.size(); i++) {
    arg_space[i] = nullptr;
  }

  // Check the number of positional arguments
  return bindKeywords(args, kwnames, arg_space, argcount, co, nullptr) &&
      bindDefaults(argcount, arg_space, co, func, defaults);
}

PyObject* tupleFromArray(PyObject* const* args, Py_ssize_t nargs) {
  return Cix_PyTuple_FromArray(args, nargs);
}

void untrackTupleOfNonGCItems(PyObject* tuple) {
  JIT_DCHECK(PyTuple_CheckExact(tuple), "Expected an exact tuple");
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); i++) {
    if (PyType_IS_GC(Py_TYPE(PyTuple_GET_ITEM(tuple, i)))) {
      return;
    }
  }
  PyObject_GC_UnTrack(tuple);
}

PyObject* callWithVarargsAndKeywords(
    PyMethodDef* def,
    PyObject* self,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames) {
  auto positional = Ref<>::steal(tupleFromArray(args, nargs));
  if (positional == nullptr) {
    return nullptr;
  }
  Ref<> kwargs;
  Py_ssize_t nkwargs = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
  if (nkwargs > 0) {
    kwargs = Ref<>::steal(PyDict_New());
    if (kwargs == nullptr) {
      return nullptr;
    }
    for (Py_ssize_t i = 0; i < nkwargs; i++) {
      if (PyDict_SetItem(
              kwargs, PyTuple_GET_ITEM(kwnames, i), args[nargs + i]) < 0) {
        return nullptr;
      }
    }
  }
  auto* meth = reinterpret_cast<PyCFunctionWithKeywords*>(&def->ml_meth);
  return (*meth)(self, positional, kwargs);
}

namespace {

// Zeroed space for an argument array, on the stack unless it is large.
class ArgSpace {
 public:
  explicit ArgSpace(Py_ssize_t size) {
    if (size > std::ssize(stack_)) {
      heap_ = std::make_unique<PyObject*[]>(size);
    }
  }

  PyObject** get() {
    return heap_ != nullptr ? heap_.get() : stack_;
  }

 private:
  PyObject* stack_[16]{};
  std::unique_ptr<PyObject*[]> heap_;
};

} // namespace

// This uses bindKeywordArgs() to get the newly bound keyword arguments.  We
// then turn around and dispatch to the JITed function with the newly packed
// args.  Rather than copying over all of the error reporting we instead just
// dispatch to the normal _PyFunction_Vectorcall if anything goes wrong which is
// indicated by bindKeywordArgs() returning 0.  An exception raised while
// binding (e.g. by a keyword's __eq__) is returned instead.
PyObject* callWithKeywordArgs(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames) {
  PyCodeObject* co = (PyCodeObject*)func->func_code;
  const Py_ssize_t total_args = totalCodeArgs(co);
  // The tail holds the keyword-only defaults bound for the call.
  ArgSpace arg_space(total_args + co->co_kwonlyargcount);
  Ref<PyObject> kwdict, varargs, defaults;
  std::span<PyObject*> kwdefaults(
      arg_space.get() + total_args, co->co_kwonlyargcount);
  SCOPE_EXIT({
    for (PyObject* def : kwdefaults) {
      Py_XDECREF(def);
    }
  });

  std::span<PyObject*> arguments(arg_space.get(), total_args);
  if (bindKeywordArgs(
          func,
          args,
          nargsf,
          kwnames,
          arguments,
          kwdict,
          varargs,
          defaults,
          kwdefaults)) {
    size_t new_nargsf = total_args;
    return JITRT_GET_REENTRY(func->vectorcall)(
        (PyObject*)func, arg_space.get(), new_nargsf, nullptr);
  }
  if (PyErr_Occurred()) {
    return nullptr;
  }
  return Ci_PyFunction_Vectorcall((PyObject*)func, args, nargsf, kwnames);
}

// This uses bindKeywordArgs() to get the newly bound keyword arguments.  We
// then turn around and dispatch to the JITed function with the newly packed
// args.  Rather than copying over all of the error reporting we instead just
// dispatch to the normal _PyFunction_Vectorcall if anything goes wrong which is
// indicated by bindKeywordArgs() returning 0.  An exception raised while
// binding (e.g. by a keyword's __eq__) is returned instead.
PyObject* callWithKeywordArgsSimple(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames) {
  PyCodeObject* co = (PyCodeObject*)func->func_code;
  JIT_DCHECK(
      !(co->co_flags & (CO_VARARGS | CO_VARKEYWORDS)),
      "callWithKeywordArgsSimple doesn't support varargs");
  JIT_DCHECK(
      !co->co_kwonlyargcount,
      "callWithKeywordArgsSimple doesn't support kw only args");
  const Py_ssize_t total_args = co->co_argcount;

  // This is a relatively hot-path so we want to stack-allocate these.
  auto arg_space = (PyObject**)alloca(total_args * sizeof(PyObject*));

  std::span<PyObject*> arguments(arg_space, total_args);
  Ref<> defaults;
  if (bindKeywordArgsSimple(func, args, nargsf, kwnames, arguments, defaults)) {
    size_t new_nargsf = total_args;
    return JITRT_GET_REENTRY(func->vectorcall)(
        (PyObject*)func, arg_space, new_nargsf, nullptr);
  }
  if (PyErr_Occurred()) {
    return nullptr;
  }
  return Ci_PyFunction_Vectorcall((PyObject*)func, args, nargsf, kwnames);
}

using staticvectorcallfunc = StaticCallReturn (*)(
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames);

using staticvectorcallfuncfp = StaticCallFPReturn (*)(
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames);

// Dispatch to a JITed function's reentry point for a function that returns the
// 16-byte StaticCallReturn / StaticCallFPReturn struct.
//
// The reentry point uses the JIT-internal convention: plain vectorcall args
// (callable, args, nargsf, kwnames in the first four arg registers) and two
// return values in RAX:RDX (or XMM0:XMM1).  On most ABIs a 16-byte struct is
// also returned in those register pairs, so we can call the reentry directly.
//
// On the Microsoft x64 ABI, however, a struct larger than 8 bytes is returned
// via a hidden sret pointer passed in the first argument register, which shifts
// every real argument by one register.  Calling the reentry directly there
// makes it read the callable as its args array (crashing in the callee).  Route
// through an asmjit trampoline that restores the plain vectorcall ABI and
// copies the result back into the sret buffer.
template <typename TRetType, typename TVectorcall>
static inline TRetType invokeStaticReentry(
    PyFunctionObject* func,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  void* reentry = reinterpret_cast<void*>(JITRT_GET_REENTRY(func->vectorcall));
  if constexpr (kOS == OS::kWindows && kBuildArch == Arch::kX86_64) {
    constexpr bool kFp = std::is_same_v<TRetType, StaticCallFPReturn>;
    using Trampoline = TRetType (*)(
        void* reentry,
        PyObject* callable,
        PyObject* const* args,
        size_t nargsf,
        PyObject* kwnames);
    return reinterpret_cast<Trampoline>(codegen::getStaticReentryTrampoline(
        kFp))(reentry, (PyObject*)func, args, nargsf, kwnames);
  } else {
    return reinterpret_cast<TVectorcall>(reentry)(
        (PyObject*)func, args, nargsf, kwnames);
  }
}

// Maximum number of arguments (actual + defaulted) materialized on the stack
// when filling in defaults for a call.  Functions with more parameters than
// this fall back to a heap allocation, which is rare.
constexpr int kMaxStackDefaultedArgs = 24;

PyObject* callThroughFrameEvaluator(
    PyObject* func,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  auto interp_vectorcall =
      getInterpretedVectorcall(reinterpret_cast<PyFunctionObject*>(func));
  return interp_vectorcall(func, args, nargsf, kwnames);
}

StaticCallFPReturn callWithIncorrectArgcountFPReturn(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf) {
  PyObject* defaults = func->func_defaults;
  if (defaults == nullptr) {
    // Function has no defaults; there's nothing we can do.
    auto interpVectorcall = getInterpretedVectorcall(func);
    interpVectorcall((PyObject*)func, args, nargsf, nullptr);
    return {0.0, 0.0};
  }
  Py_ssize_t defcount = PyTuple_GET_SIZE(defaults);
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  BorrowedRef<PyCodeObject> co{func->func_code};
  const Py_ssize_t argcount = totalCodeArgs(co);
  Py_ssize_t defaulted_args = argcount - nargs;

  if (nargs + defcount < argcount || nargs > argcount) {
    // Not enough args with defaults, or too many args without defaults.
    auto interpVectorcall = getInterpretedVectorcall(func);
    interpVectorcall((PyObject*)func, args, nargsf, nullptr);
    return {0.0, 0.0};
  }

  // Almost all functions have a small number of parameters; use a stack buffer
  // to avoid a heap allocation on every defaulted call, falling back to the
  // heap only for the rare function with a very large parameter list.
  PyObject* stack_space[kMaxStackDefaultedArgs];
  std::unique_ptr<PyObject*[]> heap_space;
  PyObject** arg_space = stack_space;
  if (argcount > kMaxStackDefaultedArgs) {
    heap_space = std::make_unique<PyObject*[]>(argcount);
    arg_space = heap_space.get();
  }

  Py_ssize_t i;
  for (i = 0; i < nargs; i++) {
    arg_space[i] = *args++;
  }

  // The callee can replace its defaults while it runs, so keep the ones it
  // was given alive.
  auto defaults_ref = Ref<>::create(defaults);
  PyObject** def_items =
      &((PyTupleObject*)defaults)->ob_item[defcount - defaulted_args];
  for (; i < argcount; i++) {
    arg_space[i] = *def_items++;
  }

  size_t new_nargsf = argcount;

  return invokeStaticReentry<StaticCallFPReturn, staticvectorcallfuncfp>(
      func,
      arg_space,
      new_nargsf,
      // We lie to C++ here, and smuggle in the number of defaulted args filled
      // in.
      (PyObject*)defaulted_args);
}

StaticCallReturn callWithIncorrectArgcount(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf) {
  PyObject* defaults = func->func_defaults;
  if (defaults == nullptr) {
    // Function has no defaults; there's nothing we can do.
    // Fallback to the default _PyFunction_Vectorcall implementation
    // to produce an appropriate exception.
    auto interpVectorcall = getInterpretedVectorcall(func);
    return {interpVectorcall((PyObject*)func, args, nargsf, nullptr), nullptr};
  }
  Py_ssize_t defcount = PyTuple_GET_SIZE(defaults);
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  BorrowedRef<PyCodeObject> co{func->func_code};
  const Py_ssize_t argcount = totalCodeArgs(co);

  Py_ssize_t defaulted_args = argcount - nargs;

  if (nargs + defcount < argcount || nargs > argcount) {
    // Not enough args with defaults, or too many args without defaults.
    auto interpVectorcall = getInterpretedVectorcall(func);
    return {interpVectorcall((PyObject*)func, args, nargsf, nullptr), nullptr};
  }

  // Almost all functions have a small number of parameters; use a stack buffer
  // to avoid a heap allocation on every defaulted call, falling back to the
  // heap only for the rare function with a very large parameter list.
  PyObject* stack_space[kMaxStackDefaultedArgs];
  std::unique_ptr<PyObject*[]> heap_space;
  PyObject** arg_space = stack_space;
  if (argcount > kMaxStackDefaultedArgs) {
    heap_space = std::make_unique<PyObject*[]>(argcount);
    arg_space = heap_space.get();
  }

  Py_ssize_t i;
  for (i = 0; i < nargs; i++) {
    arg_space[i] = *args++;
  }

  // The callee can replace its defaults while it runs, so keep the ones it
  // was given alive.
  auto defaults_ref = Ref<>::create(defaults);
  PyObject** def_items =
      &((PyTupleObject*)defaults)->ob_item[defcount - defaulted_args];
  for (; i < argcount; i++) {
    arg_space[i] = *def_items++;
  }

  size_t new_nargsf = argcount;

  return invokeStaticReentry<StaticCallReturn, staticvectorcallfunc>(
      func,
      arg_space,
      new_nargsf,
      // We lie to C++ here, and smuggle in the number of defaulted args filled
      // in.
      (PyObject*)defaulted_args);
}

bool packStaticArgs(
    PyObject** args,
    _PyTypedArgsInfo* arg_info,
    void** arg_space,
    Py_ssize_t nargs) {
  Py_ssize_t arg_index = 0;

  for (Py_ssize_t i = 0; i < nargs; i++) {
    if (arg_index < Py_SIZE(arg_info) &&
        arg_info->tai_args[arg_index].tai_argnum == i) {
      _PyTypedArgInfo* cur_arg = &arg_info->tai_args[arg_index];
      PyObject* arg = args[i];
      if (cur_arg->tai_primitive_type == -1) {
        if (!_PyObject_TypeCheckOptional(
                arg,
                cur_arg->tai_type,
                cur_arg->tai_optional,
                cur_arg->tai_exact)) {
          return true;
        }
        arg_space[i] = arg;
      } else if (cur_arg->tai_primitive_type == TYPED_BOOL) {
        if (Py_TYPE(arg) != &PyBool_Type) {
          return true;
        }
        arg_space[i] = (void*)(arg == Py_True);
      } else if (cur_arg->tai_primitive_type == TYPED_DOUBLE) {
        if (!PyFloat_Check(arg)) {
          return true;
        }
        arg_space[i] = std::bit_cast<void*>(PyFloat_AsDouble(arg));
      } else if (cur_arg->tai_primitive_type <= TYPED_INT64) {
        // Primitive arg check
        if (!PyLong_Check(arg) ||
            !_PyClassLoader_OverflowCheck(
                arg, cur_arg->tai_primitive_type, (size_t*)&arg_space[i])) {
          return true;
        }
      } else {
        JIT_ABORT("Unsupported primitive type {}", cur_arg->tai_primitive_type);
      }
      arg_index++;
      continue;
    }
    arg_space[i] = args[i];
  }
  return false;
}

template <typename TRetType, typename TVectorcall>
TRetType callStaticallyWithPrimitiveSignatureWorker(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    _PyTypedArgsInfo* arg_info) {
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  auto arg_space = std::make_unique<void*[]>(nargs);
  if (packStaticArgs(args, arg_info, arg_space.get(), nargs)) {
    goto fail;
  }

  return invokeStaticReentry<TRetType, TVectorcall>(
      func, (PyObject**)arg_space.get(), nargsf, nullptr);

fail:
  auto interpVectorcall = getInterpretedVectorcall(func);
  PyObject* res = interpVectorcall((PyObject*)func, args, nargsf, nullptr);
  JIT_DCHECK(res == nullptr, "should alway be reporting an error");
  return TRetType();
}

static inline Py_ssize_t vectorcall_flags(size_t n) {
  return n & PY_VECTORCALL_ARGUMENTS_OFFSET;
}

// This can either be a static method returning a primitive or a Python object,
// so we use StaticCallReturn.  If it's returning a primitive we'll return
// rdx from the function, or return nullptr for rdx when we dispatch to
// _PyFunction_Vectorcall for error generation.  If it returns a Python object
// we'll return an additional garbage rdx from our caller, but our caller won't
// care about it either.
template <typename TRetType, typename TVectorcall>
TRetType callStaticallyWithPrimitiveSignatureTemplate(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames,
    _PyTypedArgsInfo* arg_info) {
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  PyCodeObject* co = (PyCodeObject*)func->func_code;

  if ((kwnames || nargs != co->co_argcount || co->co_kwonlyargcount > 0 ||
       co->co_flags & (CO_VARARGS | CO_VARKEYWORDS))) {
    // we need to fixup kwnames, defaults, etc...
    const Py_ssize_t total_args = totalCodeArgs(co);
    // The tail holds the keyword-only defaults bound for the call.
    ArgSpace arg_space(total_args + co->co_kwonlyargcount);
    Ref<PyObject> kwdict, varargs, defaults;
    std::span<PyObject*> kwdefaults(
        arg_space.get() + total_args, co->co_kwonlyargcount);
    SCOPE_EXIT({
      for (PyObject* def : kwdefaults) {
        Py_XDECREF(def);
      }
    });

    std::span<PyObject*> arguments(arg_space.get(), total_args);
    if (bindKeywordArgs(
            func,
            args,
            nargsf,
            kwnames,
            arguments,
            kwdict,
            varargs,
            defaults,
            kwdefaults)) {
      return callStaticallyWithPrimitiveSignatureWorker<TRetType, TVectorcall>(
          func,
          arg_space.get(),
          total_args | vectorcall_flags(nargsf),
          arg_info);
    }
    if (!PyErr_Occurred()) {
      auto interpVectorcall = getInterpretedVectorcall(func);
      PyObject* res = interpVectorcall((PyObject*)func, args, nargsf, kwnames);
      JIT_DCHECK(res == nullptr, "should always be reporting an error");
    }
    return TRetType();
  }

  return callStaticallyWithPrimitiveSignatureWorker<TRetType, TVectorcall>(
      func, args, nargsf, arg_info);
}

StaticCallReturn callStaticallyWithPrimitiveSignature(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames,
    _PyTypedArgsInfo* arg_info) {
  return callStaticallyWithPrimitiveSignatureTemplate<
      StaticCallReturn,
      staticvectorcallfunc>(func, args, nargsf, kwnames, arg_info);
}

StaticCallFPReturn callStaticallyWithPrimitiveSignatureFP(
    PyFunctionObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* kwnames,
    _PyTypedArgsInfo* arg_info) {
  return callStaticallyWithPrimitiveSignatureTemplate<
      StaticCallFPReturn,
      staticvectorcallfuncfp>(func, args, nargsf, kwnames, arg_info);
}

StaticCallFPReturn reportStaticArgTypecheckErrorsWithDoubleReturn(
    PyObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* /* kwnames */) {
  PyObject* res = reportStaticArgTypecheckErrors(func, args, nargsf, nullptr);
  JIT_CHECK(res == nullptr, "should always return an error");
  return {0, 0};
}

StaticCallReturn reportStaticArgTypecheckErrorsWithPrimitiveReturn(
    PyObject* func,
    PyObject** args,
    size_t nargsf,
    PyObject* /* kwnames */) {
  PyObject* res = reportStaticArgTypecheckErrors(func, args, nargsf, nullptr);
  JIT_CHECK(res == nullptr, "should always return an error");
  return {nullptr, nullptr};
}

PyObject* reportStaticArgTypecheckErrors(
    PyObject* func_obj,
    PyObject** args,
    size_t nargsf,
    PyObject* /* kwnames */) {
  BorrowedRef<PyFunctionObject> func{func_obj};
  BorrowedRef<PyCodeObject> code{func->func_code};
  auto interpVectorcall = getInterpretedVectorcall(func);
  int nkwonly = code->co_kwonlyargcount;
  if (code == nullptr || nkwonly == 0) {
    // We explicitly pass in nullptr for kwnames as the default arg count can
    // be smuggled in to this function in place of kwnames.
    return interpVectorcall(func, args, nargsf, nullptr);
  }
  // This function is called after we've successfully bound all
  // arguments. However, we want to use the interpreter to construct the
  // typecheck error. If the function takes any keyword-only arguments we must
  // reconstruct kwnames so the the interpreted "prologue" in
  // _PyEval_EvalCodeWithName can validate that the keyword-only arguments were
  // passed as keywords.
  Ref<> new_kwnames = Ref<>::steal(PyTuple_New(nkwonly));
  if (new_kwnames == nullptr) {
    return nullptr;
  }
  for (Py_ssize_t i = code->co_argcount; i < code->co_argcount + nkwonly; i++) {
    auto name = Ref<>::create(getVarname(code, i));
    PyTuple_SetItem(new_kwnames, i - code->co_argcount, std::move(name));
  }
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf) - nkwonly;
  if (code->co_flags & CO_VARKEYWORDS) {
    nargs -= 1;
  }
  Py_ssize_t flags = vectorcall_flags(nargsf);
  return interpVectorcall(func, args, nargs | flags, new_kwnames);
}

static void init_generator_interpreter_frame(
    PyFunctionObject* func,
    PyCodeObject* co,
    [[maybe_unused]] PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    [[maybe_unused]] CodeRuntime* code_rt,
    GenDataFooter* footer) {
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  frame->owner = FRAME_OWNED_BY_GENERATOR;
  frame->f_locals = nullptr;
  frame->frame_obj = nullptr;
#if PY_VERSION_HEX >= 0x030E0000
  frame->stackpointer = frame->localsplus;
  setFrameInstruction(frame, _PyCode_CODE(co));
#ifdef Py_GIL_DISABLED
  frame->tlbc_index = 0;
#endif
  setFrameCode(frame, code_rt->reifier());
  setFrameFunction(frame, reinterpret_cast<PyObject*>(Py_NewRef(func)));
  footer->frame_header.frame_status = 0;
#else
  frame->stacktop = 0;
  setFrameInstruction(frame, _PyCode_CODE(co) - 1);
  frame->prev_instr = _PyCode_CODE(co) - 1;
  setFrameCode(frame, reinterpret_cast<PyObject*>(co));
  JIT_DCHECK(
      _Py_IsImmortal(cinderx::getModuleState()->frame_reifier),
      "frame helper must be immortal");
  setFrameFunction(frame, cinderx::getModuleState()->frame_reifier);
  footer->frame_header.frame_status =
      reinterpret_cast<uintptr_t>(Py_NewRef(func));
#endif
#if defined(CINDER_AARCH64)
  footer->frame_header.tstate = tstate;
#endif
#if defined(Py_GIL_DISABLED)
  footer->frame_header.deopt_idx = 0;
#endif
  frame->previous = nullptr;
#else
  jitFrameInit(
      tstate,
      frame,
      func,
      co,
      // Zero all of localsplus. This allows _PyFrame_ClearExceptCode to
      // safely clear the locals.
      0,
      FRAME_OWNED_BY_GENERATOR,
      nullptr);
#endif
#if CINDER_FRAME_HAS_JIT_MARKER
#ifndef ENABLE_LIGHTWEIGHT_FRAMES
  footer->frame_header.frame_status = 0;
#if defined(CINDER_AARCH64)
  footer->frame_header.tstate = tstate;
#endif
#if defined(Py_GIL_DISABLED)
  footer->frame_header.deopt_idx = 0;
#endif
#endif
  reinterpret_cast<uint8_t*>(frame)[lir::kFrameFlagsOffset] =
      lir::kInitialFrameFlags;
#endif
#if CINDER_CAN_IDENTIFY_JIT_FRAMES
  footer->frame_header.code_runtime = code_rt;
#endif
}

void initFrameCellVars(
    PyFunctionObject* func,
    int nvars,
    _PyInterpreterFrame* frame) {
  PyObject* closure = func->func_closure;
  PyCodeObject* co = (PyCodeObject*)func->func_code;
  int offset = co->co_nlocalsplus - nvars;
  for (int i = 0; i < offset; i++) {
    frame->localsplus[i] = Ci_STACK_NULL;
  }
  for (int i = 0; i < nvars; i++) {
    frame->localsplus[offset + i] =
        Ci_STACK_NEWREF(PyTuple_GET_ITEM(closure, i));
  }
#if PY_VERSION_HEX < 0x030E0000
  frame->stacktop = nvars + offset;
#else
  frame->stackpointer = &frame->localsplus[nvars + offset];
#endif
}

namespace {

size_t computeGeneratorSlots(
    BorrowedRef<PyCodeObject> code,
    uint64_t jit_data_size) {
  // A "slot" is the size of PyObject* and we assume this just means 64 bits
  // for purposes of sizing allocation to cover JIT data.
  static_assert(sizeof(uint64_t) == sizeof(PyObject*));
  // +1 for the pointer to JIT data (GenDataFooter*)
  return _PyFrame_NumSlotsForCodeObject(code) + 1 + ceilDiv(jit_data_size, 8);
}

} // namespace

std::pair<_PyInterpreterFrame*, GenDataFooter*> allocateGenAndInterpreterFrame(
    PyThreadState* tstate,
    PyFunctionObject* func,
    CodeRuntime* code_rt,
    uint64_t original_frame_pointer) {
  JIT_DCHECK(
      PyCode_Check(func->func_code),
      "Non-code object for JIT function: {}",
      repr(reinterpret_cast<PyObject*>(func)));
  BorrowedRef<PyCodeObject> co{func->func_code};
  JIT_DCHECK(co == code_rt->code(), "Code object mismatch");

  auto spill_size = code_rt->spillSize();
  JIT_DCHECK(tstate != nullptr, "thread state cannot be null");
  ModuleState* state = cinderx::getModuleState();
  const bool is_coro = !!(co->co_flags & CO_COROUTINE);
  BorrowedRef<PyTypeObject> gen_tp{
      is_coro ? state->coro_type.get() : state->gen_type.get()};
  const size_t slots =
      computeGeneratorSlots(co, spill_size + sizeof(GenDataFooter));
  auto [gen_obj, gen_size] = state->jit_gen_allocator->allocateVar(
      gen_tp, static_cast<Py_ssize_t>(slots));
  auto* gen = reinterpret_cast<JitGenObject*>(gen_obj);

  gen->gi_frame_state = FRAME_CREATED;
  gen->gi_weakreflist = nullptr;
  gen->gi_exc_state.exc_value = nullptr;
  gen->gi_exc_state.previous_item = nullptr;
  BorrowedRef<> name{ftAtomicLoadPtrAcquire(func->func_name)};
  JIT_DCHECK(name != nullptr, "func_name is null");
  gen->gi_name = Py_NewRef(name);
  BorrowedRef<> qualname{ftAtomicLoadPtrAcquire(func->func_qualname)};
  JIT_DCHECK(qualname != nullptr, "func_qualname is null");
  gen->gi_qualname = Py_NewRef(qualname);

#ifdef ENABLE_GENERATOR_AWAITER
  gen->gi_ci_awaiter = nullptr;
#endif

  gen->gi_hooks_inited = 0;
  gen->gi_closed = 0;
  gen->gi_running_async = 0;
  if (co->co_flags & CO_COROUTINE) {
    int origin_depth = tstate->coroutine_origin_tracking_depth;
    if (origin_depth == 0) {
      gen->gi_origin_or_finalizer = nullptr;
    } else {
      _PyInterpreterFrame* current_frame = currentFrame(tstate);
      PyObject* cr_origin = Cix_compute_cr_origin(origin_depth, current_frame);
      gen->gi_origin_or_finalizer = cr_origin;
      if (!cr_origin) {
        JIT_LOG("Failed to compute cr_origin for {}", repr(gen->gi_qualname));
        PyErr_Clear();
      }
    }
  } else {
    gen->gi_origin_or_finalizer = nullptr;
  }

  _PyInterpreterFrame* frame = generatorFrame(gen);
  auto footer =
      reinterpret_cast<GenDataFooter*>( // NOLINT performance-no-int-to-ptr
          reinterpret_cast<uintptr_t>(gen) + gen_size -
          sizeof(GenDataFooter));
  *jitGenDataFooterPtr(gen, co) = footer;
  init_generator_interpreter_frame(func, co, tstate, frame, code_rt, footer);

  GenResumeFunc resume_func = code_rt->genResumeEntry();
  JIT_DCHECK(
      resume_func != nullptr,
      "CodeRuntime has no resume entry: {}",
      PyUnicode_AsUTF8(co->co_qualname));
  footer->resumeEntry = resume_func;
  footer->yieldPoint = nullptr;
  footer->gen = static_cast<PyGenObject*>(gen);
  BorrowedRef<CompiledFunctionData> compiled_data = code_rt->compilationData();
  JIT_DCHECK(
      compiled_data != nullptr,
      "CodeRuntime has no associated compiled data: {}",
      PyUnicode_AsUTF8(co->co_qualname));
  Py_INCREF(compiled_data.get());
  footer->code_runtime = code_rt;
  footer->originalFramePointer = original_frame_pointer;
  footer->linkAddress =
      *reinterpret_cast<uint64_t*>( // NOLINT performance-no-int-to-ptr
          original_frame_pointer);
  footer->returnAddress =
      *(reinterpret_cast<uint64_t*>( // NOLINT performance-no-int-to-ptr
            original_frame_pointer) +
        1);

  // Copy any data the register allocator may have spilled to the stack frame
  // into the generator's data area. After the caller points the selected frame
  // base at the footer, spill slot reloads will read from the generator's
  // memory instead of the stack. This copy ensures those reloads find the
  // correct values.
  if (spill_size > 0) {
    auto* src = reinterpret_cast<char*>(original_frame_pointer) - spill_size;
    auto* dst = reinterpret_cast<char*>(footer) - spill_size;
    memcpy(dst, src, spill_size);
  }

  PyObject_GC_Track(gen);

  return {frame, footer};
}

void decrefFrame(PyFrameObject* frame) {
  if (Py_REFCNT(frame) > 1) {
    // If the frame escaped it needs to be tracked
    Py_DECREF(frame);
    if (!_PyObject_GC_IS_TRACKED(frame)) {
      PyObject_GC_Track(frame);
    }
  } else {
    Py_DECREF(frame);
  }
}

static void cleanupFrameExecutable(_PyInterpreterFrame* frame) {
#if PY_VERSION_HEX >= 0x030E0000
  PyStackRef_CLOSE(frame->f_executable);
#else
  Py_DECREF(frameExecutable(frame));
#endif
}

// Non-generator frames don't incref f_funcobj during setup — the caller
// keeps the function alive. Incref now to balance the decref that
// jitFrameClearExceptCode will perform.
static void increfFuncObjForNonGenerator(_PyInterpreterFrame* frame) {
  if (frameCode(frame)->co_flags & kCoFlagsAnyGenerator) {
    return;
  }
#if PY_VERSION_HEX >= 0x030E0000
  Py_INCREF(PyStackRef_AsPyObjectBorrow(frame->f_funcobj));
#elif defined(ENABLE_LIGHTWEIGHT_FRAMES)
  // On 3.12+LW, f_funcobj holds the reifier, not the function. The
  // function lives in FrameHeader.func. For inlined frames,
  // jitFrameRemoveReifier already handles the incref via Py_NewRef,
  // so only incref for non-inlined (top-level) frames here.
  if (!isInlinedFrame(frame)) {
    Py_XINCREF(jitFrameGetFunction(frame));
  }
#else
  Py_INCREF(frame->f_funcobj);
#endif
}

void unlinkFrame(PyThreadState* tstate) {
  /*
   * The reference for this is _PyEvalFrameClearAndPop in ceval.c.
   */

  _PyInterpreterFrame* frame = currentFrame(tstate);
  setCurrentFrame(tstate, frame->previous);

  increfFuncObjForNonGenerator(frame);

  // This is needed particularly because it handles the work of copying
  // data to a PyFrameObject if one has escaped the function.
  jitFrameClearExceptCode(frame);
  cleanupFrameExecutable(frame);
}

int runPeriodicTasksWithRootFrame(
    [[maybe_unused]] PyThreadState* tstate,
    [[maybe_unused]] _PyInterpreterFrame* frame,
    [[maybe_unused]] PyFunctionObject* func,
    [[maybe_unused]] CodeRuntime* code_rt,
    [[maybe_unused]] _Py_CODEUNIT* instr_ptr) {
#if PY_VERSION_HEX >= 0x030E0000 && PY_VERSION_HEX < 0x030F0000 && \
    !defined(Py_GIL_DISABLED) && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  using lir::DataType;
  using lir::FrameFieldKind;

  BorrowedRef<> reifier = code_rt->reifier();
  auto* base = reinterpret_cast<uint8_t*>(frame);
  for (size_t i = 0; i < lir::kFrameInitTable.num_fields; i++) {
    const lir::FrameFieldInit& field = lir::kFrameInitTable.fields[i];
    uint64_t value = 0;
    switch (field.kind) {
      case FrameFieldKind::kExecutable:
        value = reinterpret_cast<uint64_t>(func->func_code);
        break;
      case FrameFieldKind::kPrevFrame:
        value = reinterpret_cast<uint64_t>(currentFrame(tstate));
        break;
      case FrameFieldKind::kFuncObj:
        value = reinterpret_cast<uint64_t>(func);
        break;
      case FrameFieldKind::kFrameReifier:
        value = reinterpret_cast<uint64_t>(reifier.get());
        break;
      case FrameFieldKind::kInstrPtr:
        value = reinterpret_cast<uint64_t>(instr_ptr);
        break;
      case FrameFieldKind::kStackPointer:
        value = reinterpret_cast<uint64_t>(frame->localsplus);
        break;
      case FrameFieldKind::kBuiltins:
        value = reinterpret_cast<uint64_t>(func->func_builtins);
        break;
      case FrameFieldKind::kGlobals:
        value = reinterpret_cast<uint64_t>(func->func_globals);
        break;
      case FrameFieldKind::kCodeRuntime:
        value = reinterpret_cast<uint64_t>(code_rt);
        break;
      case FrameFieldKind::kThreadState:
        value = reinterpret_cast<uint64_t>(tstate);
        break;
      case FrameFieldKind::kFrameFlagsByte:
#if CINDER_FRAME_HAS_JIT_MARKER
        value = lir::kInitialFrameFlags;
#else
        JIT_ABORT("kFrameFlagsByte is unsupported on this build");
#endif
        break;
      case FrameFieldKind::kZero:
      case FrameFieldKind::kOwnerThread:
      case FrameFieldKind::kFrameHeaderFunc:
        static_assert(FRAME_OWNED_BY_THREAD == 0);
        break;
    }
    uint8_t* dst = base + field.offset;
    switch (lir::bitSize(field.data_type)) {
      case 8:
        *dst = static_cast<uint8_t>(value);
        break;
      case 16:
        *reinterpret_cast<uint16_t*>(dst) = static_cast<uint16_t>(value);
        break;
      case 32:
        *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(value);
        break;
      case 64:
        *reinterpret_cast<uint64_t*>(dst) = value;
        break;
      default:
        JIT_ABORT("Unexpected frame field width");
    }
  }
  Py_INCREF(reifier);
  setCurrentFrame(tstate, frame);

  int result = _Py_HandlePending(tstate);

  FrameHeader* header = jitFrameGetHeader(frame);
  if (result != 0 || (header->frame_status & JIT_FRAME_DEOPT_PATCHED)) {
    // The exception or deopt path takes over the linked frame.
    return result;
  }
  JIT_DCHECK(
      currentFrame(tstate) == frame, "Pending work changed the current frame");
  if (header->frame_status & JIT_FRAME_INITIALIZED) {
    unlinkFrame(tstate);
    // Clearing the initialized frame released f_funcobj; a later deopt still
    // reads the function from the slot.
    setFrameFunction(frame, reinterpret_cast<PyObject*>(func));
  } else {
    setCurrentFrame(tstate, frame->previous);
    Py_DECREF(reifier);
  }
  return result;
#else
  JIT_ABORT("Lazy root frames are not supported on this build");
#endif
}

PyObject* loadGlobal(PyObject* globals, PyObject* builtins, PyObject* name) {
// _PyDict_LoadGlobal was removed in 3.15.0rc3.
#if PY_VERSION_HEX >= 0x030F00C3
  // Same path as LOAD_GLOBAL: raises NameError, and a lazy import is resolved
  // and replaced in the namespace that held it.
  _PyStackRef ref = PyStackRef_NULL;
  _PyEval_LoadGlobalStackRef(globals, builtins, name, &ref);
  return PyStackRef_IsNull(ref) ? nullptr : PyStackRef_AsPyObjectSteal(ref);
#else
  PyObject* result =
      _PyDict_LoadGlobal((PyDictObject*)globals, (PyDictObject*)builtins, name);
  if ((result == nullptr) && !PyErr_Occurred()) {
    // name is converted to a `char*` by format_exc_check_arg
    _PyEval_FormatExcCheckArg(
        _PyThreadState_GET(),
        PyExc_NameError,
        "name '%.200s' is not defined",
        name);
  }
  // PyDict_LoadGlobal returns a new reference on 3.14+
  if constexpr (PY_VERSION_HEX < 0x030E0000) {
    Py_XINCREF(result);
  }
#if PY_VERSION_HEX >= 0x030F0000
  // Resolve lazy imports.
  if (result != nullptr && PyLazyImport_CheckExact(result)) {
    Py_SETREF(
        result, _PyImport_LoadLazyImportTstate(_PyThreadState_GET(), result));
  }
#endif
  return result;
#endif
}

int deleteGlobal(PyObject* globals, PyObject* name) {
  int result = PyDict_DelItem(globals, name);
  if (result == 0 || !PyErr_ExceptionMatches(PyExc_KeyError)) {
    return result;
  }
  PyErr_Clear();
  _PyEval_FormatExcCheckArg(
      _PyThreadState_GET(),
      PyExc_NameError,
      "name '%.200s' is not defined",
      name);
  return -1;
}

PyObject* loadFunctionIndirect(PyObject** func, PyObject* descr) {
  PyObject* res = *func;
  if (!res) {
    res = _PyClassLoader_ResolveFunction(descr, nullptr);
    Py_XDECREF(res);
  }

  return res;
}

static bool is_eval_breaker_set(PyThreadState* tstate) {
  auto value =
#if PY_VERSION_HEX >= 0x030D0000
      reinterpret_cast<std::atomic_int64_t*>(&tstate->eval_breaker)
#else
      reinterpret_cast<std::atomic_int32_t*>(
          &tstate->interp->ceval.eval_breaker)
#endif
      ;
  return value->load(std::memory_order_relaxed);
}

static bool handle_periodic_activities_on_call(
    PyThreadState* tstate,
    PyObject* res,
    PyObject* callable) {
  atQuiescentState(tstate);
  return res != nullptr && !PyFunction_Check(callable) &&
      is_eval_breaker_set(tstate) && _Py_HandlePending(tstate) != 0;
}

PyObject* callFunctionEx(PyObject* func, PyObject* pargs, PyObject* kwargs) {
  // Normalize p + kw args to tuple and dict types exactly.
  Ref<> new_pargs;
  // Logically, I don't think this incref of kwargs is needed but not having it
  // breaks the C-version of functools.partial. The problem is a ref-count of 1
  // on "kw" going into partial_new() triggers an optimization where the kwargs
  // are not copied. This fails test_functoools.TestPartial*.test_kwargs_copy
  // which asserts it's not possible to alter the kwargs after the call. A
  // tempting alternative to this explicit ref management is to set-up
  // the memory effects of CallEx to steal the kwargs input. Unfortunately this
  // breaks test_contextlib.ContextManagerTestCase.test_nokeepref by keeping
  // kwargs and their contents alive for longer than expected.
  auto new_kwargs = Ref<>::create(kwargs);
  if (kwargs) {
    if (!PyDict_CheckExact(kwargs)) {
      PyObject* d = PyDict_New();
      if (d == nullptr) {
        return nullptr;
      }
      if (PyDict_Update(d, kwargs) != 0) {
        Py_DECREF(d);
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
          PyErr_Format(
              PyExc_TypeError,
              "%.200s%.200s argument after ** "
              "must be a mapping, not %.200s",
              PyEval_GetFuncName(func),
              PyEval_GetFuncDesc(func),
              kwargs->ob_type->tp_name);
        }
        return nullptr;
      }
      kwargs = d;
      new_kwargs = Ref<>::steal(kwargs);
    }
    JIT_DCHECK(PyDict_CheckExact(kwargs), "Expect kwargs to be a dict");
  }
  if (!PyTuple_CheckExact(pargs)) {
    if (pargs->ob_type->tp_iter == nullptr && !PySequence_Check(pargs)) {
      PyErr_Format(
          PyExc_TypeError,
          "%.200s%.200s argument after * "
          "must be an iterable, not %.200s",
          PyEval_GetFuncName(func),
          PyEval_GetFuncDesc(func),
          pargs->ob_type->tp_name);
      return nullptr;
    }
    pargs = PySequence_Tuple(pargs);
    if (pargs == nullptr) {
      return nullptr;
    }
    new_pargs = Ref<>::steal(pargs);
  }
  JIT_DCHECK(PyTuple_CheckExact(pargs), "Expected pargs to be a tuple");

  PyThreadState* tstate = _PyThreadState_GET();
  PyObject* res = _PyObject_Call(tstate, func, pargs, kwargs);
  // In 3.12 calls to non-Python functions will check for the eval breaker
  // We handle that here rather than bloat every function call w/ an extra
  // check.
  if (handle_periodic_activities_on_call(tstate, res, func)) {
    Py_DECREF(res);
    return nullptr;
  }
  return res;
}

namespace {

// Turn the arguments of a function or method call into a plain vectorcall.
void normalizeCallArgs(
    PyObject*& callable,
    PyObject* const*& args,
    size_t& nargsf) {
  JIT_DCHECK(
      (nargsf & PY_VECTORCALL_ARGUMENTS_OFFSET),
      "call() must always be called as a vectorcall");

  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
    // Calling a bound method leaves us with an unused first arg.
    if (args[0] == nullptr) {
      args += 1;
      nargsf -= 1;
    }
  } else {
    // Trying to call a function rather than a method on an object.  Shift the
    // arguments over by one.
    //
    // In theory this is supposed to expect nullptr on the stack, but our HIR
    // implementation of LOAD_ATTR/LOAD_METHOD uses Py_None.  Check for nullptr
    // just in case.
    if (callable == nullptr || Py_IsNone(callable)) {
      callable = args[0];
      args += 1;
      nargsf -= 1;
    }
  }
}

} // namespace

PyObject* call(
    PyThreadState* tstate,
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  normalizeCallArgs(callable, args, nargsf);
  return vectorcallTstate(tstate, callable, args, nargsf, kwnames);
}

PyObject* callSkipPeriodicCheck(
    PyThreadState* tstate,
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  normalizeCallArgs(callable, args, nargsf);
  return _PyObject_VectorcallTstate(tstate, callable, args, nargsf, kwnames);
}

PyObject* vectorcallTstate(
    PyThreadState* tstate,
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  PyObject* res =
      _PyObject_VectorcallTstate(tstate, callable, args, nargsf, kwnames);
  // In 3.12 calls to non-Python functions will check for the eval breaker
  // We handle that here rather than bloat every function call w/ an extra
  // check.
  if (handle_periodic_activities_on_call(tstate, res, callable)) {
    Py_DECREF(res);
    return nullptr;
  }
  return res;
}

void materializeFrameLocals(
    _PyInterpreterFrame* frame,
    PyObject* const* locals,
    std::size_t nlocals) {
  // Populate frame metadata first: on first call this clears the locals, so
  // it must run before the values below are copied in.
  jitFramePopulateFrame(frame);

  // Release anything left by an earlier materialization whose ClearFrameLocals
  // didn't run, so every slot is known NULL from here on.
  for (std::size_t i = 0; i < nlocals; i++) {
    Ci_STACK_CLEAR(frame->localsplus[i]);
  }
  for (std::size_t i = 0; i < nlocals; i++) {
    PyObject* value = locals[i];
    if (value != nullptr) {
      frame->localsplus[i] = Ci_STACK_NEWREF(value);
    }
  }
}

void clearFrameLocals(_PyInterpreterFrame* frame, std::size_t nlocals) {
  for (std::size_t i = 0; i < nlocals; i++) {
    Ci_STACK_CLEAR(frame->localsplus[i]);
  }
  // Drop the locals dict the call may have created so later reads don't
  // observe stale values.
  Py_CLEAR(frame->f_locals);
}

PyObject* unaryNot(PyObject* value) {
  int res = PyObject_IsTrue(value);
  if (res == 0) {
    return Py_True;
  } else if (res > 0) {
    return Py_False;
  }
  return nullptr;
}

LoadMethodResult getMethod(PyObject* obj, PyObject* name) {
  PyObject* method = nullptr;
  int found = _PyObject_GetMethod(obj, name, &method);
  if (method == nullptr) {
    return {nullptr, nullptr};
  }
  if (!found) {
    return {Py_None, method};
  }
  Py_INCREF(obj);
  return {method, obj};
}

static inline PyObject* super_lookup_method_or_attr(
    PyObject* global_super,
    PyTypeObject* type,
    PyObject* self,
    PyObject* name,
    int call_no_args,
    int* meth_found) {
  if (global_super != (PyObject*)&PySuper_Type) {
    Ref<> super_instance;
    if (call_no_args) {
      super_instance = Ref<>::steal(PyObject_CallNoArgs(global_super));
    } else {
      super_instance = Ref<>::steal(
          PyObject_CallFunctionObjArgs(global_super, type, self, NULL));
    }
    if (super_instance == nullptr) {
      return nullptr;
    }
    BorrowedRef<> result = PyObject_GetAttr(super_instance, name);
    if (meth_found) {
      *meth_found = 0;
    }
    return result;
  }
  // Check Py_TYPE(self) because in a class method super call
  // self can be a type. https://github.com/python/cpython/pull/106977
  if (Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr) {
    meth_found = nullptr;
  }
  return _PySuper_Lookup(type, self, name, meth_found);
}

LoadMethodResult getMethodFromSuper(
    PyObject* global_super,
    PyTypeObject* type,
    PyObject* self,
    PyObject* name,
    bool no_args_in_super_call) {
  int meth_found = 0;
  PyObject* result = super_lookup_method_or_attr(
      global_super, type, self, name, no_args_in_super_call, &meth_found);
  if (result == nullptr) {
    return {nullptr, nullptr};
  }
  if (meth_found) {
    if (!(PyFunction_Check(result) || Py_TYPE(result) == &PyMethodDescr_Type ||
          Py_TYPE(result) == &PyWrapperDescr_Type ||
          PyType_HasFeature(Py_TYPE(result), Py_TPFLAGS_METHOD_DESCRIPTOR))) {
      meth_found = 0;
    }
  } else {
    meth_found = 0;
  }
  if (meth_found) {
    Py_INCREF(self);
    return {result, self};
  }
  return {Py_None, result};
}

PyObject* getAttrFromSuper(
    PyObject* global_super,
    PyTypeObject* type,
    PyObject* self,
    PyObject* name,
    bool no_args_in_super_call) {
  return super_lookup_method_or_attr(
      global_super, type, self, name, no_args_in_super_call, nullptr);
}

PyObject*
invokeMethod(Py_ssize_t slot, PyObject** args, Py_ssize_t nargs, PyObject*) {
  PyTypeObject* self_type = Py_TYPE(args[0]);
  _PyType_VTable* vtable = (_PyType_VTable*)self_type->tp_cache;

  return _PyClassLoader_InvokeMethod(vtable, slot, args, nargs);
}

PyObject* invokeClassMethod(
    Py_ssize_t slot,
    PyObject** args,
    Py_ssize_t nargs,
    PyObject*) {
  PyTypeObject* self_type = (PyTypeObject*)args[0];
  _PyType_VTable* vtable = (_PyType_VTable*)self_type->tp_cache;

  return _PyClassLoader_InvokeMethod(vtable, slot, args, nargs);
}

PyObject* cast(PyObject* obj, PyTypeObject* type) {
  if (PyObject_TypeCheck(obj, type)) {
    return obj;
  }

  PyErr_Format(
      CiExc_StaticTypeError,
      "expected '%s', got '%s'",
      type->tp_name,
      Py_TYPE(obj)->tp_name);

  return nullptr;
}

PyObject* castOptional(PyObject* obj, PyTypeObject* type) {
  if (_PyObject_TypeCheckOptional(obj, type, /* opt */ 1, /* exact */ 0)) {
    return obj;
  }

  PyErr_Format(
      CiExc_StaticTypeError,
      "expected '%s', got '%s'",
      type->tp_name,
      Py_TYPE(obj)->tp_name);

  return nullptr;
}

PyObject* castExact(PyObject* obj, PyTypeObject* type) {
  if (_PyObject_TypeCheckOptional(obj, type, /* opt */ 0, /* exact */ 1)) {
    return obj;
  }

  PyErr_Format(
      CiExc_StaticTypeError,
      "expected exactly '%s', got '%s'",
      type->tp_name,
      Py_TYPE(obj)->tp_name);

  return nullptr;
}

PyObject* castOptionalExact(PyObject* obj, PyTypeObject* type) {
  if (_PyObject_TypeCheckOptional(obj, type, /* opt */ 1, /* exact */ 1)) {
    return obj;
  }

  PyErr_Format(
      CiExc_StaticTypeError,
      "expected exactly '%s', got '%s'",
      type->tp_name,
      Py_TYPE(obj)->tp_name);

  return nullptr;
}

namespace {

PyObject* longToFloat(PyObject* obj) {
  double value = PyLong_AsDouble(obj);
  if (value == -1.0 && PyErr_Occurred()) {
    return nullptr;
  }
  return PyFloat_FromDouble(value);
}

} // namespace

/* Needed because cast to float does extra work that would be a pain to add to
 * the manual inlined LIR for cast(). */
PyObject* castToFloat(PyObject* obj) {
  if (PyObject_TypeCheck(obj, &PyFloat_Type)) {
    // cast to float is not considered pass-through by refcount insertion (since
    // it may produce a new reference), so even if in fact it is pass-through
    // (because we got a float), we need to return a new reference.
    Py_INCREF(obj);
    return obj;
  } else if (PyObject_TypeCheck(obj, &PyLong_Type)) {
    // special case because Python typing pretends int subtypes float
    return longToFloat(obj);
  }

  PyErr_Format(
      CiExc_StaticTypeError,
      "expected 'float', got '%s'",
      Py_TYPE(obj)->tp_name);

  return nullptr;
}

PyObject* castToFloatOptional(PyObject* obj) {
  if (_PyObject_TypeCheckOptional(
          obj, &PyFloat_Type, /* opt */ 1, /* exact */ 0)) {
    // cast to float is not considered pass-through by refcount insertion (since
    // it may produce a new reference), so even if in fact it is pass-through
    // (because we got a float), we need to return a new reference.
    Py_INCREF(obj);
    return obj;
  } else if (PyObject_TypeCheck(obj, &PyLong_Type)) {
    // special case because Python typing pretends int subtypes float
    return longToFloat(obj);
  }

  PyErr_Format(
      CiExc_StaticTypeError,
      "expected 'float', got '%s'",
      Py_TYPE(obj)->tp_name);

  return nullptr;
}

int64_t shiftLeft64(int64_t x, int64_t y) {
  return x << y;
}
int32_t shiftLeft32(int32_t x, int32_t y) {
  return x << y;
}

int64_t shiftRight64(int64_t x, int64_t y) {
  return x >> y;
}
int32_t shiftRight32(int32_t x, int32_t y) {
  return x >> y;
}

uint64_t shiftRightUnsigned64(uint64_t x, uint64_t y) {
  return x >> y;
}
uint32_t shiftRightUnsigned32(uint32_t x, uint32_t y) {
  return x >> y;
}

int64_t mod64(int64_t x, int64_t y) {
  return x % y;
}
int32_t mod32(int32_t x, int32_t y) {
  return x % y;
}

uint64_t modUnsigned64(uint64_t x, uint64_t y) {
  return x % y;
}
uint32_t modUnsigned32(uint32_t x, uint32_t y) {
  return x % y;
}

double powerDouble(double x, double y) {
  return pow(x, y);
}

double sqrtDouble(double x) {
  return sqrt(x);
}

double power32(int32_t x, int32_t y) {
  return pow(x, y);
}

double powerUnsigned32(uint32_t x, uint32_t y) {
  return pow(x, y);
}

double power64(int64_t x, int64_t y) {
  return pow(x, y);
}

double powerUnsigned64(uint64_t x, uint64_t y) {
  return pow(x, y);
}

template <typename T>
static T checkedUnboxImpl(PyObject* obj) {
  constexpr bool is_signed = std::is_signed_v<T>;
  std::conditional_t<is_signed, int64_t, uint64_t> res;
  if constexpr (is_signed) {
    res = PyLong_AsSsize_t(obj);
  } else {
    res = PyLong_AsSize_t(obj);
  }
  if (T(res) == res || (!is_signed && res == T(-1) && PyErr_Occurred())) {
    return res;
  }
  PyErr_SetString(PyExc_OverflowError, "int overflow");
  return -1;
}

uint32_t unboxU32(PyObject* obj) {
  return checkedUnboxImpl<uint32_t>(obj);
}

uint16_t unboxU16(PyObject* obj) {
  return checkedUnboxImpl<uint16_t>(obj);
}

uint8_t unboxU8(PyObject* obj) {
  return checkedUnboxImpl<uint8_t>(obj);
}

int32_t unboxI32(PyObject* obj) {
  return checkedUnboxImpl<int32_t>(obj);
}

int16_t unboxI16(PyObject* obj) {
  return checkedUnboxImpl<int16_t>(obj);
}

int8_t unboxI8(PyObject* obj) {
  return checkedUnboxImpl<int8_t>(obj);
}

PyObject* importName(
    PyThreadState* tstate,
    PyObject* name,
    PyObject* fromlist,
    PyObject* level) {
  DEFINE_STATIC_STRING(__import__);
  PyObject* globals = PyEval_GetGlobals();
  PyObject* builtins = CiInterpPre(tstate->interp)->builtins;

  auto import_func =
      Ref<>::create(PyDict_GetItemWithError(builtins, s___import__));

  JIT_DCHECK(
      import_func || !PyErr_Occurred(),
      "_PyDict_GetItemIdWithError should only fail with invalid identifiers");
  if (import_func == nullptr) {
    PyErr_SetString(PyExc_ImportError, "__import__ not found");
    return nullptr;
  }

  /* Fast path for not overloaded __import__. */
  if (import_func == CI_INTERP_IMPORT_FIELD(tstate->interp, import_func)) {
    int ilevel = PyLong_AsInt(level);
    if (ilevel == -1 && _PyErr_Occurred(tstate)) {
      return nullptr;
    }
    return PyImport_ImportModuleLevelObject(
        name,
        globals,
        // Locals are not actually used by the builtin import.
        // This is documented behavior as of Python 3.7.
        Py_None,
        fromlist,
        ilevel);
  }

  // In this implementation we always pass None for locals as it's easier than
  // fully materializing them now. The CPython interpreter has strange (probably
  // broken) behavior - it will only pass a dictionary of locals to
  // __builtins__.__import__() if the locals have been materialized already, for
  // example by a call to locals(). Reliance on this behavior is unlikely.
  PyObject* locals = Py_None;

  return PyObject_CallFunctionObjArgs(
      import_func, name, globals, locals, fromlist, level, nullptr);
}

#if PY_VERSION_HEX >= 0x030F0000
PyObject* importFrom(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    PyObject* from,
    PyObject* name) {
  if (PyLazyImport_CheckExact(from)) {
    return _PyEval_LazyImportFrom(tstate, frame, from, name);
  }
  return _PyEval_ImportFrom(tstate, from, name);
}
#endif

void setCurrentAwaiter(
    [[maybe_unused]] PyObject* awaitable,
    [[maybe_unused]] PyThreadState* ts) {
#ifdef ENABLE_GENERATOR_AWAITER

  _PyInterpreterFrame* frame = currentFrame(ts);
  // Matches SEND/SEND_GEN's check in bytecodes.c
  if (frame->owner != FRAME_OWNED_BY_GENERATOR ||
      (!(frame->f_code->co_flags & (CO_COROUTINE | CO_ASYNC_GENERATOR)))) {
    return;
  }
  auto awaiter =
      reinterpret_cast<PyObject*>(_PyGen_GetGeneratorFromFrame(frame));

  Ci_PyAwaitable_SetAwaiter(awaitable, awaiter);
#endif // ENABLE_GENERATOR_AWAITER
}

GenSendRes genSend(
    PyObject* gen,
    PyObject* v,
    uint64_t finish_yield_from,
    [[maybe_unused]] _PyInterpreterFrame* frame) {
  if (v == nullptr) {
    return {nullptr, 1};
  }
  if (finish_yield_from) {
    Py_INCREF(v);
    return {v, 1};
  }
  PyObject* retval;

#ifdef ENABLE_GENERATOR_AWAITER
  if (_PyFrame_GetCode(frame)->co_flags & (CO_COROUTINE | CO_ASYNC_GENERATOR)) {
    BorrowedRef<PyGenObject> base_gen = _PyGen_GetGeneratorFromFrame(frame);
    Ci_PyAwaitable_SetAwaiter(gen, base_gen);
  }
#endif

  auto gen_status = PyIter_Send(gen, v, &retval);

  if (gen_status == PYGEN_RETURN) {
    return {retval, 1};
  }
  if (gen_status == PYGEN_ERROR) {
    return {nullptr, 1};
  }
  JIT_DCHECK(
      gen_status == PYGEN_NEXT,
      "Unexpected gen_status: {}",
      fmt::underlying(gen_status));
  return {retval, 0};
}

GenSendRes genSendHandleStopAsyncIteration(
    PyObject* gen,
    PyObject* v,
    uint64_t finish_yield_from,
    _PyInterpreterFrame* frame) {
  GenSendRes res = genSend(gen, v, finish_yield_from, frame);
  if ((res.retval == nullptr) && (res.done == 1) &&
      PyErr_ExceptionMatches(PyExc_StopAsyncIteration)) {
    PyErr_Clear();
    res.retval = &iterDoneSentinel;
  }
  return res;
}

PyObject* formatValue(
    PyThreadState* tstate,
    PyObject* fmt_spec,
    PyObject* value,
    int conversion) {
  PyObject* (*conv_fn)(PyObject*);

  /* See if any conversion is specified. */
  switch (conversion) {
    case FVC_NONE:
      conv_fn = nullptr;
      break;
    case FVC_STR:
      conv_fn = PyObject_Str;
      break;
    case FVC_REPR:
      conv_fn = PyObject_Repr;
      break;
    case FVC_ASCII:
      conv_fn = PyObject_ASCII;
      break;
    default:
      _PyErr_Format(
          tstate,
          PyExc_SystemError,
          "unexpected conversion flag %d",
          conversion);
      return nullptr;
  }

  /* If there's a conversion function, call it and replace
     value with that result. Otherwise, just use value,
     without conversion. */
  Ref<> converted;
  if (conv_fn != nullptr) {
    converted = Ref<>::steal(conv_fn(value));
    if (converted == nullptr) {
      return nullptr;
    }
    value = converted.get();
  }

  /* If value is a unicode object, and there's no fmt_spec,
     then we know the result of format(value) is value
     itself. In that case, skip calling format(). I plan to
     move this optimization in to PyObject_Format()
     itself. */
  if (PyUnicode_CheckExact(value) && fmt_spec == nullptr) {
    /* Do nothing, just return. */
    Py_INCREF(value);
    return value;
  }

  /* Actually call format(). */
  return PyObject_Format(value, fmt_spec);
}

PyObject* buildString(
    PyThreadState* /*tstate*/,
    void* /*unused*/,
    PyObject** args,
    size_t nargsf,
    void* /*unused*/) {
  size_t nargs = PyVectorcall_NARGS(nargsf);

  Ref<> empty = Ref<>::steal(PyUnicode_New(0, 0));
  if (empty == nullptr) {
    return nullptr;
  }

  return _PyUnicode_JoinArray(empty, args, nargs);
}

StaticCallReturn failedDeferredCompileShim(PyObject** args) {
  void* no_error = reinterpret_cast<void*>(1);

  // The function object is always the first argument in the static calling
  // convention.
  PyFunctionObject* func = reinterpret_cast<PyFunctionObject*>(args[0]);
  PyCodeObject* code = (PyCodeObject*)func->func_code;
  int total_args = code->co_argcount;
  if (code->co_flags & CO_VARARGS) {
    total_args++;
  }
  if (code->co_flags & CO_VARKEYWORDS) {
    total_args++;
  }

  // PyObject** args is:
  // arg0 - function object
  // arg1 - first real argument
  // argx - remaining register arguments
  // ...
  // previous frame pointer
  // return address to JITed code
  // shadow space (Windows only, 4 slots)
  // memory argument 0 - first stack argument
  // memory argument 1
  // ...

  // Slots between the end of the register block and the first stack argument.
  // Mirrors NATIVE_STACK_ARG_OFFSET in StaticPython/vtable_defs.c.
#ifdef _WIN32
  constexpr int kStackArgSkip = 6;
#else
  constexpr int kStackArgSkip = 2;
#endif

  PyObject** dest_args;
  std::vector<PyObject*> final_args;
  int cc_reg_args = codegen::ARGUMENT_REGS.size();

  if (total_args < cc_reg_args) {
    // no gap in args to worry about
    dest_args = args + 1;
  } else {
    final_args.resize(total_args);
    for (int i = 0; i < cc_reg_args - 1; i++) {
      final_args[i] = args[i + 1];
    }
    for (int i = cc_reg_args - 1; i < total_args; i++) {
      final_args[i] = args[i + 1 + kStackArgSkip];
    }
    dest_args = final_args.data();
  }

  _PyTypedArgsInfo* arg_info =
      getContext()->findFunctionPrimitiveArgInfo(func->func_code);
  auto allocated_args = std::make_unique<PyObject*[]>(
      arg_info == nullptr ? 0 : Py_SIZE(arg_info));
  int allocated_count = 0;

  if (arg_info != nullptr) {
    // We have primitive values that need to be converted into boxed values
    // to run the interpreter loop.
    for (Py_ssize_t i = 0; i < Py_SIZE(arg_info); i++) {
      if (arg_info->tai_args[i].tai_primitive_type != -1) {
        // primitive type, box...
        int argnum = arg_info->tai_args[i].tai_argnum;
        // Same slot the compaction loop above reads for this argument: one
        // past the function object, and for a stack argument the skip past
        // the saved frame pointer, the return address and, on Windows, the
        // shadow space.
        int slot = argnum + 1;
        if (slot >= cc_reg_args) {
          slot += kStackArgSkip;
        }
        uint64_t arg_val = (uint64_t)args[slot];

        PyObject* new_val = _PyClassLoader_Box(
            arg_val, arg_info->tai_args[i].tai_primitive_type);

        if (new_val == nullptr) {
          for (int j = 0; j < allocated_count; j++) {
            Py_DECREF(allocated_args[j]);
          }
          return StaticCallReturn{nullptr, nullptr};
        }

        // we can update the incoming arg array, either it's
        // the pushed values on the stack by the trampoline, or
        // it's final_args we allocated above.  Either way it is already
        // compacted, so it is indexed by argument number rather than by slot.
        dest_args[argnum] = new_val;
        allocated_args[allocated_count++] = new_val;
      }
    }
  }

  PyObject* res =
      _PyObject_Vectorcall((PyObject*)func, dest_args, total_args, nullptr);

  for (int j = 0; j < allocated_count; j++) {
    Py_DECREF(allocated_args[j]);
  }

  // If there was an error, don't try to unbox null
  if (res == nullptr) {
    return StaticCallReturn{res, nullptr};
  }

  // If we are supposed to be returning a primitive, it needs unboxing because
  // our caller expected this to be a static->static direct invoke, we just
  // failed to JIT the callee.
  int ret_code = _PyClassLoader_ResolvePrimitiveType(
      _PyClassLoader_GetReturnTypeDescr(func));
  if (ret_code != TYPED_OBJECT) {
    // we can always unbox to 64-bit, the JIT will just ignore the higher bits.
    // This means that overflow here will give weird results, but overflow in
    // primitive ints in static python is undefined behavior right now anyway,
    // until we implement overflow checking. It doesn't make sense to implement
    // overflow checking just here in the "unjitable" code path, when overflow
    // won't be checked if the code is JITted.
    void* ival;
    if (ret_code == TYPED_BOOL) {
      ival = (void*)(res == Py_True);
    } else if (ret_code & TYPED_INT_SIGNED) {
      ival = (void*)PyLong_AsSsize_t(res);
    } else {
      ival = (void*)PyLong_AsSize_t(res);
    }
    return StaticCallReturn{ival, no_error};
  }

  return StaticCallReturn{res, no_error};
}

namespace {

constexpr size_t kJitToJitReturnAddrSlot = codegen::ARGUMENT_REGS.size() + 1;

std::optional<size_t> resolveJitToJitCall(PyObject** args, bool relink) {
  auto func = reinterpret_cast<PyFunctionObject*>(args[0]);
  uintptr_t call_site = jit::callSiteFromReturnAddress(
      reinterpret_cast<uintptr_t>(args[kJitToJitReturnAddrSlot]));
  FreeThreadedJITEntrypointGuard guard;
  jit::Context* ctx = jit::getContext();
  if (ctx == nullptr) {
    // Preserve the unpatched forwarding path after JIT teardown.
    size_t nargs =
        reinterpret_cast<PyCodeObject*>(func->func_code)->co_argcount;
    if (nargs >= codegen::ARGUMENT_REGS.size()) {
      PyErr_SetString(
          PyExc_TypeError, "JIT-to-JIT argument count changed after teardown");
      return std::nullopt;
    }
    return nargs;
  }
  jit::CompiledFunctionData* caller = ctx->lookupCodeOwner(call_site);
  const jit::JitToJitCallSite* site =
      caller == nullptr ? nullptr : caller->findJitToJitCallSite(call_site);
  if (site == nullptr) {
    PyErr_SetString(PyExc_SystemError, "Unregistered JIT-to-JIT call site");
    return std::nullopt;
  }
  size_t nargs = site->nargs;
  ctx = static_cast<jit::Context*>(caller->jit_to_jit_owner);
  if (ctx == nullptr) {
    return nargs;
  }
  JIT_CHECK(nargs + 1 <= codegen::ARGUMENT_REGS.size(), "Invalid call shape");

  uintptr_t link = reinterpret_cast<uintptr_t>(jit::jitToJitLinkTrampoline());
  if (relink) {
    if (link != 0 && jit::inRelBranchRange(call_site, link)) {
      jit::patchCall(call_site, link);
    }
  } else if (
      BorrowedRef<jit::CompiledFunction> compiled = ctx->lookupFunc(func)) {
    jit::CompiledFunctionData* data = compiled->data();
    auto code = reinterpret_cast<PyCodeObject*>(func->func_code);
    if (compiled->vectorcallEntry() == func->vectorcall &&
        data->jit_to_jit_target && !data->retired &&
        !data->jit_to_jit_entry_diverted && data->runtime != nullptr &&
        data->runtime->code() == code && code->co_argcount == nargs &&
        jit::isJitToJitCallTarget(code) && link != 0 &&
        jit::inRelBranchRange(call_site, link)) {
      auto entry = reinterpret_cast<uintptr_t>(compiled->registerEntry());
      if (entry != 0 && jit::inRelBranchRange(call_site, entry)) {
        ctx->recordJitToJitEdge(caller, data);
        jit::patchCall(call_site, entry);
      }
    }
  }
  return nargs;
}

StaticCallReturn jitToJitShim(PyObject** args, bool relink) {
  auto nargs = resolveJitToJitCall(args, relink);
  if (!nargs.has_value()) {
    return {nullptr, nullptr};
  }
  return {_PyObject_Vectorcall(args[0], args + 1, *nargs, nullptr), nullptr};
}

} // namespace

StaticCallReturn jitToJitLinkShim(PyObject** args) {
  return jitToJitShim(args, false);
}

StaticCallReturn jitToJitRelinkShim(PyObject** args) {
  return jitToJitShim(args, true);
}

PyObject* unpackExToTuple(
    PyThreadState* tstate,
    PyObject* iterable,
    int before,
    int after) {
  JIT_DCHECK(iterable != nullptr, "The iterable cannot be null.");

  Ref<> it = Ref<>::steal(PyObject_GetIter(iterable));
  if (it == nullptr) {
    if (_PyErr_ExceptionMatches(tstate, PyExc_TypeError) &&
        iterable->ob_type->tp_iter == nullptr && !PySequence_Check(iterable)) {
      _PyErr_Format(
          tstate,
          PyExc_TypeError,
          "cannot unpack non-iterable %.200s object",
          iterable->ob_type->tp_name);
    }
    return nullptr;
  }

  int totalargs = before + after + 1;
  Ref<PyTupleObject> tuple = Ref<PyTupleObject>::steal(PyTuple_New(totalargs));
  if (tuple == nullptr) {
    return nullptr;
  }
  int ti = 0;

  for (int i = 0; i < before; i++) {
    PyObject* w = PyIter_Next(it);
    if (w == nullptr) {
      /* Iterator done, via error or exhaustion. */
      if (!_PyErr_Occurred(tstate)) {
        if (after == -1) {
          _PyErr_Format(
              tstate,
              PyExc_ValueError,
              "not enough values to unpack "
              "(expected %d, got %d)",
              before,
              i);
        } else {
          _PyErr_Format(
              tstate,
              PyExc_ValueError,
              "not enough values to unpack "
              "(expected at least %d, got %d)",
              before + after,
              i);
        }
      }
      return nullptr;
    }
    tuple->ob_item[ti++] = w;
  }

  JIT_DCHECK(
      after >= 0,
      "This function should only be used for UNPACK_EX, where after >= 0.");

  PyObject* list = PySequence_List(it);
  if (list == nullptr) {
    return nullptr;
  }
  tuple->ob_item[ti++] = list;

  Py_ssize_t list_size = PyList_GET_SIZE(list);
  if (list_size < after) {
    _PyErr_Format(
        tstate,
        PyExc_ValueError,
        "not enough values to unpack (expected at least %d, got %zd)",
        before + after,
        before + list_size);
    return nullptr;
  }

  /* Pop the "after-variable" args off the list. */
  for (int j = after; j > 0; j--) {
    tuple->ob_item[ti++] = PyList_GET_ITEM(list, list_size - j);
  }
  /* Resize the list. */
  Py_SET_SIZE(list, list_size - after);

  return reinterpret_cast<PyObject*>(tuple.release());
}

int unpackSequence(
    PyThreadState* tstate,
    PyObject* iterable,
    PyObject** items,
    int count) {
  JIT_DCHECK(iterable != nullptr, "The iterable cannot be null.");

  Ref<> it = Ref<>::steal(PyObject_GetIter(iterable));
  if (it == nullptr) {
    if (_PyErr_ExceptionMatches(tstate, PyExc_TypeError) &&
        iterable->ob_type->tp_iter == nullptr && !PySequence_Check(iterable)) {
      _PyErr_Format(
          tstate,
          PyExc_TypeError,
          "cannot unpack non-iterable %.200s object",
          iterable->ob_type->tp_name);
    }
    return -1;
  }

  for (int i = 0; i < count; i++) {
    PyObject* w = PyIter_Next(it);
    if (w == nullptr) {
      /* Iterator done, via error or exhaustion. */
      if (!_PyErr_Occurred(tstate)) {
        _PyErr_Format(
            tstate,
            PyExc_ValueError,
            "not enough values to unpack "
            "(expected %d, got %d)",
            count,
            i);
      }
      /* Clean up any items already stored. */
      for (int j = 0; j < i; j++) {
        Py_DECREF(items[j]);
      }
      return -1;
    }
    items[i] = w;
  }

  /* We should have exhausted the iterator now. */
  PyObject* w = PyIter_Next(it);
  if (w != nullptr) {
    Py_DECREF(w);
    _PyErr_Format(
        tstate,
        PyExc_ValueError,
        "too many values to unpack (expected %d)",
        count);
    for (int j = 0; j < count; j++) {
      Py_DECREF(items[j]);
    }
    return -1;
  }
  if (_PyErr_Occurred(tstate)) {
    for (int j = 0; j < count; j++) {
      Py_DECREF(items[j]);
    }
    return -1;
  }

  return 0;
}

int unicodeEquals(PyObject* s1, PyObject* s2, int equals) {
  // one of these must be unicode for the quality comparison to be okay
  assert(PyUnicode_CheckExact(s1) || PyUnicode_CheckExact(s2));
  if (s1 == s2) {
    return equals == Py_EQ;
  }

  if (PyUnicode_CheckExact(s1) && PyUnicode_CheckExact(s2)) {
    if (PyUnicode_READY(s1) < 0 || PyUnicode_READY(s2) < 0) {
      return -1;
    }

    Py_ssize_t length = PyUnicode_GET_LENGTH(s1);
    if (length != PyUnicode_GET_LENGTH(s2)) {
      return equals == Py_NE;
    }

    Py_hash_t hash1 = ((PyASCIIObject*)s1)->hash;
    Py_hash_t hash2 = ((PyASCIIObject*)s2)->hash;
    if (hash1 != hash2 && hash1 != -1 && hash2 != -1) {
      return equals == Py_NE;
    }

    int kind = PyUnicode_KIND(s1);
    if (kind != PyUnicode_KIND(s2)) {
      return equals == Py_NE;
    }
    void* data1 = PyUnicode_DATA(s1);
    void* data2 = PyUnicode_DATA(s2);
    if (PyUnicode_READ(kind, data1, 0) != PyUnicode_READ(kind, data2, 0)) {
      return equals == Py_NE;
    } else if (length == 1) {
      return equals == Py_EQ;
    } else {
      int result = memcmp(data1, data2, (size_t)(length * kind));
      return (equals == Py_EQ) ? (result == 0) : (result != 0);
    }
  }
  return PyObject_RichCompareBool(s1, s2, equals);
}

int notContainsBool(PyObject* w, PyObject* v) {
  int res = PySequence_Contains(w, v);
  if (res == -1) {
    return -1;
  }
  return !res;
}

/* Perform a rich comparison with integer result.  This wraps
   PyObject_RichCompare(), returning -1 for error, 0 for false, 1 for true. */
int richCompareBool(PyObject* v, PyObject* w, int op) {
  Ref<> res = Ref<>::steal(PyObject_RichCompare(v, w, op));

  if (res == nullptr) {
    return -1;
  } else if (PyBool_Check(res)) {
    return res == Py_True;
  }

  return PyObject_IsTrue(res);
}

/* perform a batch decref to the objects in args */
void batchDecref(TaggedPyObject* args, int nargs) {
  for (int i = 0; i < nargs; i++) {
    // Deferred-RC stack refs are managed by the GC.
    if (kFreeThreadedBuild && isDeferredRcTagged(args[i])) {
      continue;
    }
    Py_XDECREF(untaggedPyObject(args[i]));
  }
}

Py_ssize_t checkSequenceBounds(PyObject* s, Py_ssize_t i) {
  JIT_DCHECK(!PyErr_Occurred(), "called with error set");
  const Py_ssize_t adjusted = i < 0 ? i + Py_SIZE(s) : i;
  if (adjusted < 0 || adjusted >= Py_SIZE(s)) {
    // If the access is out of bounds then call the runtime lookup function just
    // to make sure we get a consistent exceptions between interpreter + JIT.
    // The runtime normalizes a negative index itself, so pass the original.
    Ref<> i_obj = Ref<>::steal(PyLong_FromSsize_t(i));
    if (i_obj == nullptr) {
      return -1;
    }
    JIT_CHECK(
        PyObject_GetItem(s, i_obj) == nullptr,
        "JIT found bound error, but runtime did not");
    return -1;
  }
  return adjusted;
}

#if PY_VERSION_HEX >= 0x030D0000
PyObject* listItemRef(PyObject* list, Py_ssize_t i) {
  if (i < 0) {
    i += PyList_GET_SIZE(list);
  }
  return PyList_GetItemRef(list, i);
}
#endif

int failedInitResult(PyObject* result) {
  JIT_DCHECK(result != Py_None, "__init__ result should not be None here");
  PyErr_Format(
      PyExc_TypeError,
      "__init__() should return None, not '%.200s'",
      Py_TYPE(result)->tp_name);
  return -1;
}

PyObject* getLength(PyObject* obj) {
  // Same as GET_LEN handler in Python/ceval.c
  Py_ssize_t len = PyObject_Length(obj);
  if (len < 0) {
    return nullptr;
  }
  return PyLong_FromSsize_t(len);
}

int dictUpdate(PyThreadState* tstate, PyObject* dict, PyObject* update) {
  if (PyDict_Update(dict, update) < 0) {
    if (_PyErr_ExceptionMatches(tstate, PyExc_AttributeError)) {
      _PyErr_Format(
          tstate,
          PyExc_TypeError,
          "'%.200s' object is not a mapping",
          Py_TYPE(update)->tp_name);
    }
    return -1;
  }
  return 0;
}

int dictMerge(
    PyThreadState* tstate,
    PyObject* dict,
    PyObject* update,
    PyObject* func) {
#if PY_VERSION_HEX >= 0x030F0000
  PyObject* dupkey = nullptr;
  if (_PyDict_MergeUniq(dict, update, &dupkey) < 0) {
    _PyEval_FormatKwargsError(tstate, func, update, dupkey);
    Py_XDECREF(dupkey);
    return -1;
  }
#else
  if (_PyDict_MergeEx(dict, update, 2) < 0) {
    _PyEval_FormatKwargsError(tstate, func, update);
    return -1;
  }
#endif
  return 0;
}

PyObject* copyDictWithoutKeys(PyObject* subject, PyObject* keys) {
  // Copied from Python/ceval.c implementation of COPY_DICT_WITHOUT_KEYS.
  Ref<> rest(Ref<>::steal(PyDict_New()));
  if (rest == nullptr || PyDict_Update(rest, subject)) {
    return nullptr;
  }
  JIT_DCHECK(PyTuple_CheckExact(keys), "Expected keys to be an exact tuple");
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); i++) {
    if (PyDict_DelItem(rest, PyTuple_GET_ITEM(keys, i))) {
      return nullptr;
    }
  }
  return rest.release();
}

void doRaise(PyObject* exc, PyObject* cause) {
  PyThreadState* tstate = _PyThreadState_GET();
  if (exc == nullptr) {
    _PyErr_StackItem* exc_info = _PyErr_GetTopmostException(tstate);
    PyObject* current = exc_info != nullptr ? exc_info->exc_value : nullptr;
    if (current == nullptr || Py_IsNone(current)) {
      _PyErr_SetString(
          tstate, PyExc_RuntimeError, "No active exception to reraise");
      return;
    }
    PyErr_SetRaisedException(Ref<>::create(current).release());
    return;
  }

  Ref<> type;
  Ref<> value;
  if (PyExceptionClass_Check(exc)) {
    type = Ref<>::create(exc);
    value = Ref<>::steal(_PyObject_CallNoArgs(exc));
    if (value == nullptr) {
      return;
    }
    if (!PyExceptionInstance_Check(value)) {
      _PyErr_Format(
          tstate,
          PyExc_TypeError,
          "calling %R should have returned an instance of "
          "BaseException, not %R",
          type.get(),
          Py_TYPE(value.get()));
      return;
    }
  } else if (PyExceptionInstance_Check(exc)) {
    value = Ref<>::create(exc);
    type = Ref<>::create(PyExceptionInstance_Class(exc));
  } else {
    _PyErr_SetString(
        tstate, PyExc_TypeError, "exceptions must derive from BaseException");
    return;
  }

  if (cause != nullptr) {
    Ref<> fixed_cause;
    if (PyExceptionClass_Check(cause)) {
      fixed_cause = Ref<>::steal(_PyObject_CallNoArgs(cause));
      if (fixed_cause == nullptr) {
        return;
      }
      if (!PyExceptionInstance_Check(fixed_cause)) {
        _PyErr_Format(
            tstate,
            PyExc_TypeError,
            "calling %R should have returned an instance of "
            "BaseException, not %R",
            cause,
            Py_TYPE(fixed_cause.get()));
        return;
      }
    } else if (PyExceptionInstance_Check(cause)) {
      fixed_cause = Ref<>::create(cause);
    } else if (!Py_IsNone(cause)) {
      _PyErr_SetString(
          tstate,
          PyExc_TypeError,
          "exception causes must derive from BaseException");
      return;
    }
    PyException_SetCause(value.get(), fixed_cause.release());
  }

  PyErr_SetObject(type.get(), value.get());
}

void formatAwaitableError(
    PyThreadState* tstate,
    PyTypeObject* type,
    bool is_aenter) {
  if (type->tp_as_async != nullptr && type->tp_as_async->am_await != nullptr) {
    return;
  }
  const char* msg = is_aenter
      ? "'async with' received an object from __aenter__ "
        "that does not implement __await__: %.100s"
      : "'async with' received an object from __aexit__ "
        "that does not implement __await__: %.100s";
  _PyErr_Format(tstate, PyExc_TypeError, msg, type->tp_name);
}

void incRefTotal() {
#ifdef Py_REF_DEBUG
  _Py_INCREF_IncRefTotal();
#endif
}

void decRefTotal() {
#ifdef Py_REF_DEBUG
  _Py_DECREF_DecRefTotal();
#endif
}

PyObject*
lookupAttrSpecial(PyObject* obj, PyObject* attr, const char* failure_fmt_str) {
  PyObject* res = _PyObject_LookupSpecial(obj, attr);
  if (res == nullptr && !_PyErr_Occurred(_PyThreadState_GET())) {
    _PyErr_Format(
        _PyThreadState_GET(),
        PyExc_TypeError,
        failure_fmt_str,
        Py_TYPE(obj)->tp_name);
  }
  return res;
}

PyObject* getOptionalAttr(PyObject* obj, PyObject* attr) {
  PyObject* result;
  PyObject_GetOptionalAttr(obj, attr, &result);
  return result;
}

#ifdef Py_GIL_DISABLED
void incRefShared(PyObject* obj) {
  _Py_atomic_add_ssize(&obj->ob_ref_shared, (1 << _Py_REF_SHARED_SHIFT));
}
#endif

LoadMethodResult loadSpecial(
    [[maybe_unused]] PyObject* self,
    [[maybe_unused]] int special_idx) {
#if PY_VERSION_HEX >= 0x030E0000
  _PyStackRef method_and_self[2] = {
      PyStackRef_NULL, PyStackRef_FromPyObjectNew(self)};
  PyObject* name = _Py_SpecialMethods[special_idx].name;
#if PY_VERSION_HEX >= 0x03100000
  int err = _PyObject_LookupSpecialMethod(
      name, &method_and_self[0], &method_and_self[1]);
#else
  int err = _PyObject_LookupSpecialMethod(name, method_and_self);
#endif
  if (err <= 0) {
    PyStackRef_CLOSE(method_and_self[1]);
    if (err < 0) {
      // When __get__ raises, method_and_self[0] holds a ref to the descriptor
      PyStackRef_XCLOSE(method_and_self[0]);
    } else if (err == 0) {
      PyObject* owner = PyStackRef_AsPyObjectBorrow(method_and_self[1]);
      const char* errfmt = _PyEval_SpecialMethodCanSuggest(owner, special_idx)
          ? _Py_SpecialMethods[special_idx].error_suggestion
          : _Py_SpecialMethods[special_idx].error;
      PyThreadState* tstate = PyThreadState_GET();
      JIT_CHECK(!_PyErr_Occurred(tstate), "Unexpected existing exception");
      JIT_CHECK(errfmt, "No error message for special method");
      _PyErr_Format(tstate, PyExc_TypeError, errfmt, owner);
    }
    return {nullptr, nullptr};
  }
  LoadMethodResult result;
  result.callable = PyStackRef_AsPyObjectSteal(method_and_self[0]);
  result.self_or_null = PyStackRef_IsNull(method_and_self[1])
      ? nullptr
      : PyStackRef_AsPyObjectSteal(method_and_self[1]);
  return result;
#endif
  JIT_ABORT("loadSpecial() not valid with this version of Python");
}

void atQuiescentState([[maybe_unused]] PyThreadState* tstate) {
#ifdef Py_GIL_DISABLED
  _Py_qsbr_quiescent_state(
      (reinterpret_cast<_PyThreadStateImpl*>(tstate))->qsbr);
#endif
}

TaggedPyObject tagIfDeferred(PyObject* obj) {
#ifdef Py_GIL_DISABLED
  if (obj != nullptr && _PyObject_HasDeferredRefcount(obj)) {
    return addDeferredRcTag(obj);
  }
#endif
  return untaggedPyObjectRef(obj);
}

PyObject iterDoneSentinel = {
    _PyObject_EXTRA_INIT
#if PY_VERSION_HEX >= 0x030E0000
// clang-format off
#ifdef Py_GIL_DISABLED
    .ob_tid = _Py_UNOWNED_TID,
    .ob_flags = _Py_STATICALLY_ALLOCATED_FLAG,
    .ob_mutex = {0},
    .ob_gc_bits = _PyGC_BITS_DEFERRED,
    .ob_ref_local = _Py_IMMORTAL_REFCNT_LOCAL,
    .ob_ref_shared = 0,
    .ob_type = nullptr,
#else
    {.ob_refcnt = _Py_IMMORTAL_INITIAL_REFCNT,
     .ob_flags = _Py_STATIC_FLAG_BITS},
    nullptr,
#endif
// clang-format on

#else
    {.ob_refcnt = _Py_IMMORTAL_REFCNT},
    nullptr,
#endif
};

PyObject* invokeIterNext(PyObject* iterator) {
  iternextfunc iternext_f = Py_TYPE(iterator)->tp_iternext;
  if (iternext_f == nullptr) {
    PyErr_Format(
        PyExc_TypeError,
        "'%.100s' object is not an iterator",
        Py_TYPE(iterator)->tp_name);
    return nullptr;
  }
  PyObject* val = iternext_f(iterator);
  if (val != nullptr) {
    return val;
  }
  if (PyErr_Occurred()) {
    if (!PyErr_ExceptionMatches(PyExc_StopIteration)) {
      return nullptr;
    }
    PyErr_Clear();
  }
  Py_INCREF(&iterDoneSentinel);
  return &iterDoneSentinel;
}

PyObject*
loadMappingArg(PyObject* mapping, PyObject* name, PyObject* default_value) {
  if (!PyDict_Check(mapping) && !Ci_CheckedDict_Check(mapping)) {
    PyErr_Format(
        PyExc_TypeError,
        "argument after ** must be a dict, not %.200s",
        Py_TYPE(mapping)->tp_name);
    return nullptr;
  }
  Ref<> value = getDictRef(mapping, name);
  if (value != nullptr) {
    return value.release();
  }
  if (PyErr_Occurred()) {
    return nullptr;
  }
  if (default_value == nullptr) {
    PyErr_Format(PyExc_TypeError, "missing argument %U", name);
    return nullptr;
  }
  return Py_NewRef(default_value);
}

PyObject* listSubscript(
    [[maybe_unused]] PyObject* list,
    [[maybe_unused]] PyObject* index) {
#ifdef Py_GIL_DISABLED
  Py_ssize_t i = PyNumber_AsSsize_t(index, PyExc_IndexError);
  if (i == -1 && PyErr_Occurred()) {
    return nullptr;
  }
  if (i < 0) {
    // Resolve negative indices against the current size.
    i += PyList_GET_SIZE(list);
  }
  return PyList_GetItemRef(list, i);
#else
  JIT_ABORT("listSubscript is only used in free-threaded builds");
#endif
}

const void* evalFrameFuncSlot() {
  return &CiInterpPre(ThreadedCompileContext::interpreter())->eval_frame;
}

void* unhookedEvalFrameFunc() {
#if PY_VERSION_HEX >= 0x030D0000 && defined(ENABLE_INTERPRETER_LOOP)
  return reinterpret_cast<void*>(Ci_EvalFrame);
#else
  return nullptr;
#endif
}

} // namespace cinderx::jit::rt
