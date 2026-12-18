// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/compiled_function.h"

#include "internal/pycore_object.h"

#include "cinderx/Common/dict.h"
#include "cinderx/Common/extra-py-flags.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/code_allocator.h"
#include "cinderx/Jit/disassembler.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/profile.h"
#include "cinderx/module_c_state.h"
#include "cinderx/module_state.h"

#include <algorithm>
#include <iostream>
#include <new>
#include <utility>

extern "C" {

bool isJitCompiled(const PyFunctionObject* func) {
  // Possible that this is called during finalization after the module state is
  // destroyed.
  cinderx::ModuleState* mod_state = cinderx::getModuleState();
  if (mod_state == nullptr) {
    return false;
  }
  auto code_allocator = mod_state->code_allocator.get();
  return code_allocator != nullptr &&
      code_allocator->contains(reinterpret_cast<const void*>(func->vectorcall));
}

} // extern "C"

namespace cinderx::jit {

namespace {

void restoreInterpretedVectorcallIfCurrent(
    BorrowedRef<PyFunctionObject> func,
    vectorcallfunc jit_entry) {
  if (getVectorcall(func) != jit_entry) {
    return;
  }
  const vectorcallfunc interpreted = getInterpretedVectorcall(func);
  if constexpr (kFreeThreadedBuild) {
    // PyFunction_SetVectorcall() can write without taking the function lock.
    AtomicRef<vectorcallfunc> vectorcall(func->vectorcall);
    vectorcallfunc expected = jit_entry;
    while (!vectorcall.compareExchangeWeak(
        expected,
        interpreted,
        std::memory_order_release,
        std::memory_order_relaxed)) {
      if (expected != jit_entry) {
        return;
      }
    }
    AtomicRef<uint32_t>(func->func_version)
        .store(0 /* FUNC_VERSION_UNSET */, std::memory_order_release);
  } else {
    setVectorcall(func, interpreted);
  }
}

void compiledfunc_dealloc(PyObject* self) {
  PyTypeObject* type = Py_TYPE(self);
  auto cf = reinterpret_cast<CompiledFunction*>(self);
  PyObject_GC_UnTrack(self);

  // Call destructor for C++ members.
  cf->~CompiledFunction();

  type->tp_free(self);

  Py_DECREF(type);
}

int compiledfunc_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  auto cf = reinterpret_cast<CompiledFunction*>(self);
  return cf->traverse(visit, arg);
}

int compiledfunc_clear(PyObject* self) {
  CompiledFunction* cf = reinterpret_cast<CompiledFunction*>(self);
  // Break the function <-> CompiledFunction cycle from this side as well: the
  // functions themselves may already have been cleared, and so may no longer be
  // able to find their way back here to release what they own.
  if constexpr (!kCodeObjectGC) {
    cf->releaseFunctionRefs();
  }
  cf->clear();
  return 0;
}

// A CompiledFunction holds per-process JIT state (machine code, native entry
// point, CodeRuntime). It cannot and need not survive pickling or copying: the
// underlying function serializes normally and is re-JIT'd in the destination
// process. Reduce it to a call that yields a harmless None placeholder.
PyObject* compiledfunc_reduce(PyObject* /*self*/, PyObject* /*ignored*/) {
  // The reconstructor lives in the native _cinderx module (not the cinderx
  // Python layer), keeping this a native -> native reference.  It is always
  // loaded when a CompiledFunction exists.
  auto jit_module = Ref<>::steal(PyImport_ImportModule("_cinderx"));
  if (jit_module == nullptr) {
    return nullptr;
  }
  auto reconstructor = Ref<>::steal(PyObject_GetAttrString(
      jit_module.get(), "_reconstruct_pickled_compiled_function"));
  if (reconstructor == nullptr) {
    return nullptr;
  }
  // The 2-tuple (reconstructor, ()) tells pickle/copy to rebuild the value by
  // calling reconstructor(), which returns None.
  return Py_BuildValue("(O())", reconstructor.get());
}

PyMethodDef compiledfunc_methods[] = {
    {"__reduce__",
     compiledfunc_reduce,
     METH_NOARGS,
     PyDoc_STR(
         "Reduce to a picklable None placeholder, dropping JIT machine "
         "code so a JIT-compiled function can be pickled/copied.")},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot compiled_function_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(compiledfunc_dealloc)},
    {Py_tp_traverse, reinterpret_cast<void*>(compiledfunc_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(compiledfunc_clear)},
    {Py_tp_methods, reinterpret_cast<void*>(compiledfunc_methods)},
    {0, nullptr}};

void compiledfuncdata_dealloc(PyObject* self) {
  PyTypeObject* type = Py_TYPE(self);
  CompiledFunctionData* cfd = reinterpret_cast<CompiledFunctionData*>(self);
  PyObject_GC_UnTrack(self);
  cfd->releaseRuntimeResources();
  cinderx::ModuleState* mod_state = cinderx::getModuleState();
  JIT_CHECK(
      !cfd->jit_to_jit_registered || mod_state == nullptr ||
          mod_state->jit_context == nullptr,
      "JIT-to-JIT code must be detached before deallocation");

  // Release the code buffer back to the allocator, which deregisters
  // the code's unwind info before the memory is freed.  For the contiguous
  // (immortal) case this is handled by the CompiledFunction destructor
  // instead.
  if (mod_state != nullptr && cfd->code.data() != nullptr) {
    auto code_allocator = mod_state->code_allocator.get();
    if (code_allocator != nullptr) {
      code_allocator->releaseCode(const_cast<std::byte*>(cfd->code.data()));
    }
  }

  cfd->~CompiledFunctionData();
  type->tp_free(self);

  Py_DECREF(type);
}

int compiledfuncdata_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  auto cfd = reinterpret_cast<CompiledFunctionData*>(self);
  if (cfd->runtime != nullptr) {
#ifdef ENABLE_PREFORK_MODEL
    // During shutdown the Context (and its CodeRuntime slab) may be destroyed
    // while CFs still exist in function dicts.  Skip traversal if the JIT
    // context is gone.
    cinderx::ModuleState* mod_state = cinderx::getModuleState();
    if (mod_state != nullptr && mod_state->jit_context != nullptr) {
      if (const int err = cfd->runtime->traverse(visit, arg); err != 0) {
        return err;
      }
    }
#else
    if (const int err = cfd->runtime->traverse(visit, arg); err != 0) {
      return err;
    }
#endif
  }

  return 0;
}

PyType_Slot compiled_function_data_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(compiledfuncdata_dealloc)},
    {Py_tp_traverse, reinterpret_cast<void*>(compiledfuncdata_traverse)},
    {0, nullptr}};

PyType_Spec CompiledFunction_Spec = {
    .name = "_cinderx.CompiledFunction",
    .basicsize = sizeof(CompiledFunction),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
        Py_TPFLAGS_DISALLOW_INSTANTIATION | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = compiled_function_slots,
};

PyType_Spec CompiledFunctionData_Spec = {
    .name = "_cinderx.CompiledFunctionData",
    .basicsize = sizeof(CompiledFunctionData),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
        Py_TPFLAGS_DISALLOW_INSTANTIATION | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = compiled_function_data_slots,
};

} // namespace

int initCompiledFunctionType() {
  cinderx::ModuleState* mod_state = cinderx::getModuleState();
  if (mod_state == nullptr) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "Can't initialize compiled function types, lacking module state");
    return -1;
  }

  auto data_type = reinterpret_cast<PyTypeObject*>(
      PyType_FromSpec(&CompiledFunctionData_Spec));
  if (data_type == nullptr) {
    return -1;
  }
  mod_state->compiled_function_data_type = Ref<PyTypeObject>::steal(data_type);

  auto func_type =
      reinterpret_cast<PyTypeObject*>(PyType_FromSpec(&CompiledFunction_Spec));
  if (func_type == nullptr) {
    return -1;
  }
  mod_state->compiled_function_type = Ref<PyTypeObject>::steal(func_type);

  return 0;
}

BorrowedRef<PyTypeObject> getCompiledFunctionType() {
  cinderx::ModuleState* mod_state = cinderx::getModuleState();
  if (mod_state == nullptr) {
    return nullptr;
  }
  return mod_state->compiled_function_type;
}

CompiledFunction::CompiledFunction(
    CompiledFunctionData* data,
    CompiledFunctionOwner& owner,
    bool contiguous)
    : owner_(&owner), data_(data), contiguous_data_(contiguous) {
  data_->owner = &owner;
}

std::span<const std::byte> CompiledFunction::codeBuffer() const {
  return data_->code;
}

PyObject* CompiledFunction::invoke(
    PyObject* func,
    PyObject** args,
    Py_ssize_t nargs) const {
  return data_->vectorcall_entry(func, args, nargs, nullptr);
}

size_t CompiledFunction::codeSize() const {
  return data_->code.size();
}

int CompiledFunction::stackSize() const {
  return data_->stack_size;
}

int CompiledFunction::spillStackSize() const {
  return data_->spill_stack_size;
}

const hir::Function::InlineFunctionStats&
CompiledFunction::inlinedFunctionsStats() const {
  return data_->inline_function_stats;
}

const hir::OpcodeCounts& CompiledFunction::hirOpcodeCounts() const {
  return data_->hir_opcode_counts;
}

#ifndef ENABLE_PREFORK_MODEL
const std::vector<InlineCacheSite>& CompiledFunction::inlineCacheSites() const {
  JIT_DCHECK(
      data_ != nullptr && data_->stable_storage != nullptr,
      "stable storage is not available");
  return data_->stable_storage->inlineCacheSites();
}
#endif

Profile CompiledFunction::snapshotProfile() const {
  JIT_DCHECK(
      data_ != nullptr && data_->profile_collector != nullptr,
      "profile collector is not available");
  return data_->profile_collector->snapshot();
}

void CompiledFunction::removeProfileEntry(const ProfileLocation& location) {
  if (data_ == nullptr || data_->profile_collector == nullptr) {
    return;
  }
  data_->profile_collector->remove(location);
}

bool CompiledFunction::isProfileEntryRemoved(
    const ProfileLocation& location) const {
  if (data_ == nullptr || data_->profile_collector == nullptr) {
    return true;
  }
  return data_->profile_collector->isRemoved(location);
}

bool CompiledFunction::isContiguous() const {
  return contiguous_data_;
}

CompiledFunctionData* CompiledFunction::data() const {
  return data_;
}

CompiledFunctionData* CompiledFunction::stealData() {
  CompiledFunctionData* d = data_;
  data_ = nullptr;
  return d;
}

Ref<CompiledFunction> CompiledFunction::create(
    CompiledFunctionData&& compiled_func,
    CompiledFunctionOwner& owner,
    bool immortal) {
  cinderx::ModuleState* mod_state = cinderx::getModuleState();
  JIT_DCHECK(
      mod_state != nullptr && mod_state->compiled_function_type != nullptr &&
          mod_state->compiled_function_data_type != nullptr,
      "CompiledFunction types not initialized");

  CompiledFunction* cf;
  // If the CompiledFunction is not being allocated as immortal we need a second
  // object to properly track the lifetime and free the underlying code. If it
  // is immortal we'll just never free the code anyway.
  if (!immortal) {
    // Allocate CompiledFunctionData as a separate GC-tracked Python object.
    CompiledFunctionData* cfd = PyObject_GC_New(
        CompiledFunctionData, mod_state->compiled_function_data_type);
    if (cfd == nullptr) {
      return nullptr;
    }
    PyObject saved_base = cfd->ob_base;
    new (cfd) CompiledFunctionData(std::move(compiled_func));
    cfd->ob_base = saved_base;
    cfd->owner = &owner;
    PyObject_GC_Track(reinterpret_cast<PyObject*>(cfd));

    cf = PyObject_GC_New(CompiledFunction, mod_state->compiled_function_type);
    if (cf == nullptr) {
      Py_DECREF(cfd);
      return nullptr;
    }
    new (cf) CompiledFunction(cfd, owner, false);
    PyObject_GC_Track(reinterpret_cast<PyObject*>(cf));
  } else {
    // Single contiguous allocation for CompiledFunction + CompiledFunctionData.
    constexpr size_t cf_size = sizeof(CompiledFunction);
    constexpr size_t cfd_align = alignof(CompiledFunctionData);
    constexpr size_t cfd_offset = (cf_size + cfd_align - 1) & ~(cfd_align - 1);
    size_t total_size = cfd_offset + sizeof(CompiledFunctionData);

    char* raw = static_cast<char*>(::operator new(total_size));
    CompiledFunctionData* cfd =
        new (raw + cfd_offset) CompiledFunctionData(std::move(compiled_func));
    cf = new (raw) CompiledFunction(cfd, owner, true);

    PyObject_Init(&cf->ob_base, mod_state->compiled_function_type);
    PyObject_Init(&cfd->ob_base, mod_state->compiled_function_data_type);
#if PY_VERSION_HEX >= 0x030E0000
    _Py_SetImmortalUntracked(&cf->ob_base);
    _Py_SetImmortalUntracked(&cfd->ob_base);
#else
    _Py_SetImmortal(&cf->ob_base);
    _Py_SetImmortal(&cfd->ob_base);
#endif
  }

  if (cf->runtime() != nullptr) {
    cf->runtime()->setCompilationData(cf->data());
  }
  return Ref<CompiledFunction>::steal(cf);
}

const JitToJitCallSite* CompiledFunctionData::findJitToJitCallSite(
    uintptr_t address) const {
  if (jit_to_jit_call_sites.size() == 0) {
    return nullptr;
  }
  auto it = std::lower_bound(
      jit_to_jit_call_sites.begin(),
      jit_to_jit_call_sites.end(),
      address,
      [](const JitToJitCallSite& site, uintptr_t value) {
        return site.address < value;
      });
  return it != jit_to_jit_call_sites.end() && it->address == address ? &*it
                                                                     : nullptr;
}

CompiledFunctionData::~CompiledFunctionData() {
  releaseRuntimeResources();
}

bool CompiledFunctionData::defer() {
  FreeThreadedJITEntrypointGuard guard;
  if (owner == nullptr || runtime == nullptr) {
    return false;
  }
  Ref<> code_ref = Ref<>::create(runtime->code());
  Ref<> builtins = Ref<>::create(runtime->builtins());
  Ref<> globals = Ref<>::create(runtime->globals());
  Py_INCREF(this);
  owner->deferCompiledData(
      std::move(code_ref), std::move(builtins), std::move(globals), this);
  return true;
}

void CompiledFunctionData::releaseRuntimeResources() {
  if (jit_to_jit_registered && jit_to_jit_owner != nullptr) {
    jit_to_jit_owner->retireJitToJitCode(this);
  }
  auto* saved_owner = std::exchange(owner, nullptr);
  if (saved_owner == nullptr) {
    return;
  }
  auto* state = cinderx::getModuleState();
  if (state == nullptr || state->jit_context == nullptr || runtime == nullptr) {
    return;
  }
  for (auto& patcher : code_patchers) {
    if (auto typed_patcher = dynamic_cast<TypeDeoptPatcher*>(patcher.get())) {
      saved_owner->unwatch(typed_patcher);
    }
    if (auto func_patcher =
            dynamic_cast<FuncCodeDeoptPatcher*>(patcher.get())) {
      saved_owner->unwatchFunc(func_patcher);
    }
  }
  releaseRuntimeReferences();
}

void CompiledFunctionData::transferPendingReferences() {
  if (pending_references.empty() && pending_strong_references.empty() &&
      pending_reifier == nullptr) {
    return;
  }
  JIT_DCHECK(runtime != nullptr, "pending references need a CodeRuntime");
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(), "lock should be held");
  runtime->setReifier(Ref<>::create(pending_reifier));
  auto pending = std::move(pending_references);
  pending_references.clear();
  for (BorrowedRef<> obj : pending) {
    runtime->addReference(obj);
  }
  runtime->transferReferences(std::move(pending_strong_references));
  pending_strong_references.clear();
  pending_reifier = nullptr;
}

void CompiledFunctionData::releaseRuntimeReferences() {
  if (runtime == nullptr) {
    return;
  }
  auto references = runtime->releaseReferences();
  runtime = nullptr;
}

CompiledFunction::~CompiledFunction() {
  clear();

  if (data_ == nullptr) {
    return;
  }

  // clear() can release the last references to our module during finalization
  auto* mod_state = cinderx::getModuleState();

  if (contiguous_data_) {
    if (mod_state != nullptr && data_->code.data() != nullptr) {
      auto code_allocator = mod_state->code_allocator.get();
      if (code_allocator != nullptr) {
        code_allocator->releaseCode(const_cast<std::byte*>(data_->code.data()));
      }
    }
    data_->~CompiledFunctionData();
  } else {
    Py_DECREF(data_);
  }
  data_ = nullptr;
}

void CompiledFunction::disassemble() const {
  auto start = reinterpret_cast<const char*>(codeBuffer().data());
  auto* module_state = cinderx::getModuleState();
  auto* symbolizer =
      module_state != nullptr ? module_state->symbolizer.get() : nullptr;
  Disassembler dis{symbolizer, start, codeSize()};
  dis.disassembleAll(std::cout);
}

void CompiledFunction::printHIR() const {
  JIT_CHECK(
      data_->irfunc != nullptr,
      "Can only call CompiledFunction::printHIR() from a debug build");
  hir::HIRPrinter printer{/*symbolize*/ true};
  printer.print(std::cout, *data_->irfunc);
}

std::chrono::nanoseconds CompiledFunction::compileTime() const {
  return data_->compile_time;
}

void CompiledFunction::setCompileTime(std::chrono::nanoseconds time) {
  data_->compile_time = time;
}

void CompiledFunction::setCodePatchers(
    std::vector<std::unique_ptr<CodePatcher>>&& code_patchers) {
  data_->code_patchers = std::move(code_patchers);
}

void CompiledFunction::setHirFunc(std::unique_ptr<hir::Function>&& irfunc) {
  data_->irfunc = std::move(irfunc);
}

void* CompiledFunction::staticEntry() const {
  if (data_->runtime == nullptr ||
      !(data_->runtime->code()->co_flags & CI_CO_STATICALLY_COMPILED)) {
    return nullptr;
  }

  return reinterpret_cast<void*>(
      JITRT_GET_STATIC_ENTRY(data_->vectorcall_entry));
}

void* CompiledFunction::registerEntry() const {
  if (data_ == nullptr || !data_->jit_to_jit_target ||
      data_->vectorcall_entry == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<void*>(
      JITRT_GET_JIT_TO_JIT_ENTRY(data_->vectorcall_entry));
}

void CompiledFunction::patchRegisterEntryForDeopt() {
  if (data_ == nullptr || !data_->jit_to_jit_target ||
      data_->vectorcall_entry == nullptr ||
      data_->jit_to_jit_far_relink_stub == nullptr) {
    return;
  }
  // Don't touch the code while the runtime is being torn down: at interpreter
  // shutdown the code allocator (and its pages) may already be gone, and
  // patching is pointless anyway.  contains() also guards against a stale
  // entry.
  cinderx::ModuleState* mod_state = cinderx::getModuleState();
  if (mod_state == nullptr) {
    return;
  }
  CodeAllocator* code_allocator = mod_state->code_allocator.get();
  if (code_allocator == nullptr) {
    return;
  }
  auto entry = reinterpret_cast<uintptr_t>(
      JITRT_GET_JIT_TO_JIT_ENTRY(data_->vectorcall_entry));
  if (!code_allocator->contains(reinterpret_cast<void*>(entry))) {
    return;
  }
  // Patch the register entry to branch to this function's own far-relink stub,
  // which jumps to the relink trampoline.  The stub lives in the same code as
  // the entry, so the relative branch always reaches it regardless of how far
  // the relink trampoline is.
  auto target = reinterpret_cast<uintptr_t>(data_->jit_to_jit_far_relink_stub);
  JIT_CHECK(
      inRelBranchRange(entry, target),
      "JIT-to-JIT far-relink stub unreachable from register entry {:#x}",
      entry);
  patchJump(entry, target);
  data_->jit_to_jit_entry_diverted = true;
}

void CompiledFunction::addFunction(
    BorrowedRef<PyFunctionObject> func,
    bool parked) {
#if Py_DEBUG || defined(ENABLE_CODE_OBJECT_GC)
  JIT_DCHECK(!functions_.contains(func), "no duplicates");
  functions_.insert(func.get());
#endif
  num_functions_++;
  if constexpr (!kCodeObjectGC) {
    Py_INCREF(this);
  }
  if (parked) {
    deoptFunction(func);
  } else {
    setVectorcall(func, vectorcallEntry());
  }
}

Ref<CompiledFunction> CompiledFunction::stealFunction(
    BorrowedRef<PyFunctionObject> func) {
#ifdef ENABLE_CODE_OBJECT_GC
  // functions_ is the record of registration: PyFunction_SetVectorcall() can
  // move a registered function off this compile's entry point, and functions_
  // must not keep a pointer to it once it dies.
  if (functions_.erase(func.get()) == 0) {
    return nullptr;
  }
#else
  if (num_functions_ == 0 || getVectorcall(func) != vectorcallEntry()) {
    return nullptr;
  }
#if Py_DEBUG
  JIT_DCHECK(functions_.contains(func), "should be registered");
  functions_.erase(func.get());
#endif
#endif
  num_functions_--;
  patchRegisterEntryForDeopt();
  restoreInterpretedVectorcallIfCurrent(func, vectorcallEntry());
  if constexpr (kCodeObjectGC) {
    return Ref<CompiledFunction>::create(this);
  } else {
    return Ref<CompiledFunction>::steal(this);
  }
}

void CompiledFunction::removeFunction(BorrowedRef<PyFunctionObject> func) {
  if constexpr (kCodeObjectGC) {
    auto registration = stealFunction(func);
    if (registration != nullptr && num_functions_ == 0) {
      clear();
    }
  } else {
    // This may be the last reference, so nothing may touch the object after
    // this point.
    stealFunction(func).reset();
  }
}

void CompiledFunction::deoptFunction(BorrowedRef<PyFunctionObject> func) {
#if Py_DEBUG || defined(ENABLE_CODE_OBJECT_GC)
  JIT_DCHECK(functions_.contains(func), "should be registered");
#endif
  // Preserve the registration while the function is parked.
  patchRegisterEntryForDeopt();
  setVectorcall(func, getInterpretedVectorcall(func));
}

void CompiledFunction::reoptFunction(BorrowedRef<PyFunctionObject> func) {
#if Py_DEBUG || defined(ENABLE_CODE_OBJECT_GC)
  JIT_DCHECK(functions_.contains(func), "should be registered");
#endif
  JIT_DCHECK(num_functions_ > 0, "reopting an unregistered function");
  setVectorcall(func, vectorcallEntry());
}

Ref<CompiledFunction> CompiledFunction::stealDeoptedFunction(
    BorrowedRef<PyFunctionObject> func) {
  if (num_functions_ == 0) {
    // releaseFunctionRefs() already handed every registration back.
    return nullptr;
  }
#if Py_DEBUG || defined(ENABLE_CODE_OBJECT_GC)
  JIT_DCHECK(functions_.contains(func), "should be registered");
  functions_.erase(func.get());
#endif
  num_functions_--;
  if constexpr (kCodeObjectGC) {
    return Ref<CompiledFunction>::create(this);
  } else {
    return Ref<CompiledFunction>::steal(this);
  }
}

void CompiledFunction::releaseDeoptedFunction(
    BorrowedRef<PyFunctionObject> func) {
  if constexpr (kCodeObjectGC) {
    auto registration = stealDeoptedFunction(func);
    if (registration != nullptr && num_functions_ == 0) {
      clear();
    }
  } else {
    // This may be the last reference, so nothing may touch the object after
    // this point.
    stealDeoptedFunction(func).reset();
  }
}

int CompiledFunction::traverse(visitproc visit, void* arg) {
  // Don't traverse functions_ - these are borrowed references that we don't
  // own. The functions are responsible for removing themselves via
  // funcDestroyed() when they are deallocated. Not traversing them allows
  // functions to be garbage collected independently of this CompiledFunction.

  if (data_ == nullptr) {
    return 0;
  }

  if (!contiguous_data_) {
    Py_VISIT(data_);
  } else {
    if (data_->runtime != nullptr) {
#ifdef ENABLE_PREFORK_MODEL
      // During shutdown the Context (and its CodeRuntime slab) may be destroyed
      // while CFs still exist in function dicts.  Skip traversal if the JIT
      // context is gone.
      cinderx::ModuleState* mod_state = cinderx::getModuleState();
      if (mod_state != nullptr && mod_state->jit_context != nullptr) {
        if (const int err = data_->runtime->traverse(visit, arg); err != 0) {
          return err;
        }
      }
#else
      if (const int err = data_->runtime->traverse(visit, arg); err != 0) {
        return err;
      }
#endif
    }
  }

  return 0;
}

void CompiledFunction::clear(ClearReason reason) {
  bool context_finalizing = reason == ClearReason::kContextFinalizing;
  FreeThreadedJITEntrypointGuard guard;
  if (owner_ == nullptr) {
    return;
  }
  Ref<CompiledFunction> self;
  if constexpr (kCodeObjectGC) {
    self = Py_REFCNT(this) > 0 ? Ref<CompiledFunction>::create(this) : nullptr;
    releaseFunctionRefs();
  }

  // Divert any patched JIT-to-JIT callers away from this (now superseded) code
  // before tearing it down.  Idempotent, so safe if clear() runs more than
  // once.
  patchRegisterEntryForDeopt();

  // During shutdown the Context and its prefork stable storage may be destroyed
  // while CFs still exist in function dicts. Null out borrowed pointers to
  // avoid dereferencing them later.
  if (owner_ != nullptr) {
    cinderx::ModuleState* mod_state = cinderx::getModuleState();
    if (mod_state == nullptr || mod_state->jit_context == nullptr) {
      owner_ = nullptr;
#ifdef ENABLE_PREFORK_MODEL
      if (data_ != nullptr) {
        data_->runtime = nullptr;
      }
#endif
    }
  }

  auto* owner = std::exchange(owner_, nullptr);
  if (data_ != nullptr) {
    data_->retired = true;
  }
  if (owner != nullptr && !context_finalizing) {
    owner->forgetCompiledFunction(*this);
  }

  // An immortal compile's code is never freed, so frames already running it
  // and suspended generators can keep using it for as long as the process
  // lives.  Keep what it borrows from the runtime alive just as long.
  if (contiguous_data_ && !context_finalizing) {
    return;
  }

  bool deferred = false;
  if (!contiguous_data_ && reason == ClearReason::kNormal && owner != nullptr &&
      data_ != nullptr && data_->runtime != nullptr) {
    deferred = data_->defer();
  }

  if (!deferred && data_ != nullptr) {
    if (owner != nullptr) {
      data_->releaseRuntimeResources();
    } else {
      data_->releaseRuntimeReferences();
    }
  }
}

void CompiledFunction::releaseFunctionRefs() {
#ifdef ENABLE_CODE_OBJECT_GC
  for (BorrowedRef<PyFunctionObject> func : functions_) {
    if (owner_ != nullptr) {
      owner_->forgetDeoptedFunction(func, this);
    }
    restoreInterpretedVectorcallIfCurrent(func, vectorcallEntry());
  }
  functions_.clear();
  num_functions_ = 0;
#else
  // Only for tp_clear: the collector has decided this compile is cyclic
  // garbage, so every function still using it is garbage too and none of them
  // will come back through removeFunction().
  //
  // Deliberately NOT done from clear(): forgetCode() and deoptFunc() clear a
  // compile while its functions are alive and, in the middle of a recursion,
  // still running its machine code.  Those references belong to the functions
  // until the functions themselves go away.
  size_t count = std::exchange(num_functions_, 0);
#if Py_DEBUG
  JIT_DCHECK(
      functions_.size() == count,
      "{} registered functions but a count of {}",
      functions_.size(),
      count);
  functions_.clear();
#endif
  for (size_t i = 0; i < count; i++) {
    Py_DECREF(this);
  }
#endif
}

} // namespace cinderx::jit
