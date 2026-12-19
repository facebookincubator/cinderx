// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/ref.h"
#include "cinderx/Common/sorted_vec_map.h"
#include "cinderx/Jit/compilation_key.h"
#include "cinderx/Jit/hir/annotation_index.h"
#include "cinderx/Jit/hir/function.h"
#include "cinderx/Jit/hir/type.h"
#include "cinderx/StaticPython/typed-args-info.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinderx::jit::hir {

// Maps keyed on local indices or name indices.  Keys are small dense integers,
// so a sorted vector is cheaper than a hash table or tree.
using ArgTypeMap = SortedVecMap<int, Type>;
using GlobalNamesMap = SortedVecMap<int, BorrowedRef<>>;
using GlobalsCacheMap = SortedVecMap<int, PyObject**>;

// A dict value observed during preload, paired with the GlobalCache slot that
// tracks that dict entry.  The compiled fast path is only correct while the
// slot still holds `expected`; any mutation of the dict replaces it.
struct CachedValue {
  PyObject** cache{nullptr};
  Ref<> expected;

  bool isValid() const;
};

// One name from the fromlist of a `from <module> import a, b` instruction.
struct PreloadedImportMember {
  // Index of `name` in the code object's co_names.
  Py_ssize_t name_idx;
  Ref<PyUnicodeObject> name;
  // The member, as read out of the source module's dict.
  CachedValue value;
};

// Everything needed to compile an IMPORT_NAME, and the IMPORT_FROMs consuming
// its result, into guarded cache reads rather than a call into importlib.
// Built while the GIL is held, and owns strong references to every object it
// names so a background compile can use it after the GIL is released.
struct PreloadedImport {
  // IMPORT_NAME or EAGER_IMPORT_NAME.
  int opcode;
  // Index of `full_name` in the code object's co_names.
  Py_ssize_t name_idx;
  // The dotted name as written in the source, e.g. `a.b` for `import a.b`.
  Ref<PyUnicodeObject> full_name;
  // Name of the module the import expression evaluates to.  Equal to
  // `full_name` for `from a.b import c`, but the top-level package `a` for a
  // bare `import a.b`, which binds `a`.
  Ref<PyUnicodeObject> returned_name;
  // sys.modules, plus the entries of it named by the two names above.
  Ref<PyDictObject> modules;
  CachedValue full_module;
  CachedValue returned_module;
  // builtins.__import__, guarded so that replacing it falls back to the
  // interpreter's import.
  CachedValue import_func;
  // __dict__ of `full_name`'s module; `from_members` are read out of it.
  Ref<PyDictObject> source_module_dict;
  std::vector<PreloadedImportMember> from_members;
};

using PreloadedImportMap = SortedVecMap<BCOffset, PreloadedImport>;

// A map keyed by type descr tuples.
template <class T>
using DescrMap = std::unordered_map<BorrowedRef<>, T>;

struct FieldInfo {
  Py_ssize_t offset;
  Type type;
  BorrowedRef<PyUnicodeObject> name;
  std::string name_str;
};

// The target of an INVOKE_FUNCTION or INVOKE_METHOD
struct InvokeTarget {
  BorrowedRef<PyFunctionObject> func() const;

  bool isBuiltin() const;
  bool isFunction() const;

  // Vector-callable Python object
  Ref<> callable;
  // python-level return type (None for void/error-code builtins)
  Type return_type{TObject};
  // Strong reference keeping return_type's spec PyTypeObject alive for the
  // lifetime of this target (which spans compilation).  return_type only holds
  // a borrowed reference, so without this the type could be freed by the
  // interpreter mid-compile -- a use-after-free during a background compile.
  OwnedType return_type_owned;
  // map argnum to primitive type code for primitive args only
  ArgTypeMap primitive_arg_types;
  // patching indirection, nullptr if container_is_immutable
  PyObject** indirect_ptr{nullptr};
  // vtable slot number (LOAD_METHOD_STATIC only)
  Py_ssize_t slot{-1};
  // underlying C function implementation for builtins
  void* builtin_c_func{nullptr};
  // the builtin's name, for printing calls to builtin_c_func without having to
  // symbolize its address
  std::string builtin_name;
  // expected nargs for builtin; if matched, can x64 invoke even if untyped
  int builtin_expected_nargs{-1};
  // container is immutable (target is not patchable)
  bool container_is_immutable{false};
  // is a CI_CO_STATICALLY_COMPILED Python function or METH_TYPED builtin
  bool is_statically_typed{false};
  // is a METH_TYPED builtin that returns void
  bool builtin_returns_void{false};
  // is a METH_TYPED builtin that returns integer error code
  bool builtin_returns_error_code{false};
};

// The target of an INVOKE_NATIVE
struct NativeTarget {
  // the address of target
  void* callable;
  // the symbol name of the target
  std::string name;
  // return type (must be a primitive int for native calls)
  Type return_type{TObject};
  // map argnum to primitive type code for primitive args only
  ArgTypeMap primitive_arg_types;
};

// Owns the compilation inputs across reentrant Python execution in preloading.
struct PreloadUnit {
  OwnedCompilationKey key;
  Ref<PyFunctionObject> func;
  Ref<> module;

  explicit PreloadUnit(BorrowedRef<PyFunctionObject> func)
      : PreloadUnit(
            CompilationKey{func},
            ftAtomicLoadPtrAcquire(func->func_module),
            func) {}

  PreloadUnit(
      const CompilationKey& key,
      BorrowedRef<> module,
      BorrowedRef<PyFunctionObject> func = nullptr)
      : key{key},
        func{Ref<PyFunctionObject>::create(func)},
        module{Ref<>::create(module)} {}

  std::string name() const;
};

// Preloads all globals and classloader type descrs referenced by a code object.
// We need to do this in advance because it can resolve lazy imports (or
// generally just trigger imports) which is Python code execution, which we
// can't allow mid-compile.
class Preloader {
 public:
  Preloader(Preloader&&) = default;
  Preloader() = default;

  static std::unique_ptr<Preloader> make(
      const PreloadUnit& unit,
      Ref<> reifier = nullptr);

  // Fetch the type represented by a type descr tuple.
  const OwnedType* preloadedType(BorrowedRef<> descr) const;

  const FieldInfo* fieldInfo(BorrowedRef<> descr) const;

  const InvokeTarget& invokeFunctionTarget(BorrowedRef<> descr) const;
  const InvokeTarget& invokeMethodTarget(BorrowedRef<> descr) const;
  const NativeTarget& invokeNativeTarget(BorrowedRef<> descr) const;

  // All functions (not methods) invoked by the code object.
  const DescrMap<std::unique_ptr<InvokeTarget>>& invokeFunctionTargets() const;

  // All global names used by the code object.
  const GlobalNamesMap& globalNames() const;

  // Precomputed UTF-8 names from co_names, for use during HIR building without
  // GIL.
  const std::vector<std::string>& names() const;
  const std::string& name(Py_ssize_t idx) const;

  // Get the type from argument check info for the given locals index.  Will
  // return TObject for untyped values.
  Type checkArgType(int local_idx) const;

  // Locals index -> declared type, for the Static Python locals that hold an
  // unboxed primitive.
  const ArgTypeMap& primitiveLocalTypes() const;

  // Get the global value at a given name index.
  BorrowedRef<> global(int name_idx) const;

  // Get the global cache at a given name index
  PyObject** globalCache(int name_idx) const;

  // Get import information for the instruction at a bytecode offset.
  const PreloadedImport* preloadedImport(BCOffset bc_off) const;

  std::unique_ptr<Function> makeFunction() const;

  BorrowedRef<PyCodeObject> code() const;
  BorrowedRef<PyDictObject> globals() const;
  BorrowedRef<PyDictObject> builtins() const;

  AnnotationIndex* annotations() const;

  const std::string& fullname() const;

  // Return type of the function.  Object for untyped Python functions, can only
  // be a more specific type for Static Python functions.
  Type returnType() const;

  int numArgs() const;

  bool hasPrimitiveArgs() const;

  BorrowedRef<> reifier() const;

  // Whether the frame's executable (reifier on 3.14+ with lightweight frames,
  // the code object otherwise) was immortal when preloaded.  Codegen can run
  // without the GIL, when it must not read refcounts.
  bool executableIsImmortal() const;

  // func_defaults captured while attached. Background workers use this
  // because they run detached.
  BorrowedRef<PyTupleObject> funcDefaults() const;

 private:
  explicit Preloader(
      Ref<PyCodeObject> code,
      Ref<PyDictObject> builtins,
      Ref<PyDictObject> globals,
      std::unique_ptr<AnnotationIndex> annotations,
      const std::string& fullname,
      Ref<> reifier);

  static std::unique_ptr<Preloader> makeImpl(
      Ref<PyCodeObject> code,
      Ref<PyDictObject> builtins,
      Ref<PyDictObject> globals,
      BorrowedRef<> module,
      std::unique_ptr<AnnotationIndex> annotations,
      const std::string& fullname,
      Ref<> reifier,
      bool register_code);

  BorrowedRef<> constArg(BytecodeInstruction& bc_instr) const;
  PyObject** getGlobalCache(BorrowedRef<> name) const;
  bool canCacheGlobals() const;
  bool preload(BorrowedRef<> module, bool register_code);

  // Preload information only relevant to Static Python functions.
  bool preloadStatic();

  // Check if a code object is for the top-level code in a module.
  bool isModuleCodeObject() const;

  std::unique_ptr<InvokeTarget> resolveTargetDescr(
      BorrowedRef<> descr,
      int opcode);

  Ref<PyCodeObject> code_;
  Ref<PyDictObject> builtins_;
  Ref<PyDictObject> globals_;
  Ref<PyTupleObject> func_defaults_;
  std::unique_ptr<AnnotationIndex> annotations_;
  std::string fullname_;
  std::string perf_name_;
  Ref<> reifier_;
  bool executable_immortal_{false};
  std::vector<std::string> names_;

  DescrMap<OwnedType> types_;
  DescrMap<FieldInfo> fields_;
  DescrMap<std::unique_ptr<InvokeTarget>> func_targets_;
  DescrMap<std::unique_ptr<InvokeTarget>> meth_targets_;
  DescrMap<std::unique_ptr<NativeTarget>> native_targets_;

  // Keyed by locals index.
  SortedVecMap<int, OwnedType> check_arg_types_;
  // Keyed by locals index, primitive-typed locals only.
  ArgTypeMap primitive_local_types_;
  // Keyed by name index, names borrowed from code object.
  GlobalNamesMap global_names_;
  // keyed by name index; stable GlobalCache value slots captured during
  // preload (while the GIL is held).  Preloader::global() reads these slots
  // directly during HIR building rather than re-entering the
  // GlobalCacheManager, which is unsafe with the GIL released in a background
  // compile.
  GlobalsCacheMap global_caches_;
  // Strong references to global values preloaded during LOAD_GLOBAL handling.
  // Keeps the values alive during background compilation even if the Python
  // dict deletes them, avoiding UAF when the compiler infers types via
  // Type::fromObject. See test_delete_global_during_background_compile.
  SortedVecMap<int, Ref<>> global_values_;
  // Keyed by import instruction bytecode offset. These records own all Python
  // objects needed to build the import fast path without the GIL.
  PreloadedImportMap preloaded_imports_;
  OwnedType return_type_;
  // for primitive args only, null unless has_primitive_args_
  Ref<_PyTypedArgsInfo> prim_args_info_;
};

using PreloaderMap =
    std::unordered_map<CompilationKey, std::unique_ptr<Preloader>>;

// Manages preloaders keyed by the code, globals, and builtins identity that
// determines their compilation context.
class PreloaderManager {
 public:
  // Trys to add the preloader and returns either the added preloader or the
  // existing preloader
  Preloader* add(std::unique_ptr<Preloader> preloader);

  // Creates and adds a new preloader from the unit and reifier.
  Preloader* add(const PreloadUnit& unit, Ref<> reifier);

  // Find the preloader for the given compilation context or function object.
  Preloader* find(const CompilationKey& key);
  Preloader* find(const PreloadUnit& unit);
  Preloader* find(BorrowedRef<PyFunctionObject> func);

  // Check if there are any preloaders registered.
  bool empty() const;

  size_t size() const;

  // Clear out all preloaders.
  void clear();

  // Move all preloaders out of this manager, leaving it empty.  Used to hand
  // ownership of a set of preloaders to a background compilation thread.
  PreloaderMap extract();

  // Take ownership of a set of preloaders, replacing any current contents.
  // Used by a background compilation thread to re-install preloaders that were
  // created on the GIL-holding thread, so the inliner can find dependent
  // preloaders during compilation.
  void install(PreloaderMap preloaders);

 private:
  PreloaderMap preloaders_;
};

// Get the global PreloaderManager object.
PreloaderManager& preloaderManager();

// Set the thread-local preloader manager to a specific manager. This is used
// to share an isolated manager with worker threads during multi-threaded
// compile.
void setThreadLocalPreloaderManager(PreloaderManager* mgr);

// RAII device for isolating preloaders state.
// Uses thread-local storage to give each thread its own PreloaderManager
// while isolation is active, avoiding race conditions between threads.
class IsolatedPreloaders {
 public:
  IsolatedPreloaders();
  ~IsolatedPreloaders();

  PreloaderManager* manager();
  const PreloaderManager* manager() const;

 private:
  PreloaderManager local_manager_;
  PreloaderManager* prev_manager_;
};

} // namespace cinderx::jit::hir
