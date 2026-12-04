// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/generators_rt.h"

#include "internal/pycore_ceval.h" // _PyEval_StopTheWorld()
#include "internal/pycore_frame.h"
#include "internal/pycore_genobject.h"
#include "internal/pycore_object.h" // _PyObject_GC_TRACK()/_PyObject_GC_UNTRACK()
#include "internal/pycore_pyerrors.h" // _PyErr_ClearExcState()

#include "cinderx/Common/log.h"
#include "cinderx/Common/py_object_allocator.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/deopt.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/UpstreamBorrow/borrowed.h"
#include "cinderx/module_state.h"

#include <string_view>
#include <utility>

namespace cinderx::jit {

PyObject* JitGenObject::yieldFrom() {
  GenDataFooter* gen_footer = genDataFooter();
  const GenYieldPoint* yield_point = gen_footer->yieldPoint;
  PyObject* yield_from = nullptr;
  if (!FRAME_STATE_FINISHED(gi_frame_state) && yield_point) {
    yield_from = yieldFromValue(gen_footer, yield_point);
    Py_XINCREF(yield_from);
  }
  return yield_from;
}

namespace {

const destructor original_gen_dealloc = PyGen_Type.tp_dealloc;
const destructor original_coro_dealloc = PyCoro_Type.tp_dealloc;

// Track a GC object whose type is known to have GC support.
template <class T>
void track(T arg) {
  BorrowedRef<> obj{_PyObject_CAST(arg)};
#if defined(META_PYTHON)
  _PyObject_GC_TRACK(obj);
#else
  PyObject_GC_Track(obj);
#endif
}

// Untrack a GC object whose type is known to have GC support.
template <class T>
void untrack(T arg) {
  BorrowedRef<> obj{_PyObject_CAST(arg)};
#if defined(META_PYTHON)
  _PyObject_GC_UNTRACK(obj);
#else
  PyObject_GC_UnTrack(obj);
#endif
}

GenDataFooter* neverResumedGeneratorFooter(PyObject* obj, ModuleState* state) {
  auto* gen = reinterpret_cast<JitGenObject*>(obj);
  if (gen->gi_frame_state != FRAME_CREATED || Py_TYPE(obj) != state->gen_type) {
    return nullptr;
  }

  _PyInterpreterFrame* frame = generatorFrame(gen);
  if (frame->frame_obj != nullptr) {
    return nullptr;
  }
  GenDataFooter* footer = gen->genDataFooter();
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  if (footer->frame_header.frame_status & JIT_FRAME_INITIALIZED) {
    return nullptr;
  }
#endif
  return footer;
}

void clearNeverResumedGenerator(
    JitGenObject* gen,
    GenDataFooter* footer,
    ModuleState* state) {
  JIT_DCHECK(footer->yieldPoint != nullptr, "Missing initial yield point");
  const DeoptMetadata& deopt_meta =
      footer->code_runtime->getDeoptMetadata(footer->yieldPoint->deoptIdx());
  JIT_DCHECK(
      deopt_meta.inline_depth() == 0,
      "inline functions not supported for generators");

  _PyInterpreterFrame* frame = generatorFrame(gen);
  gen->gi_frame_state = FRAME_CLEARED;
  frame->previous = nullptr;
  footer->yieldPoint = nullptr;
  releaseGeneratorOwnedRefs(deopt_meta, footer);
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  jitFrameClearExceptCode(frame, &footer->frame_header);
#else
  jitFrameClearExceptCode(frame);
#endif
  _PyErr_ClearExcState(&gen->gi_exc_state);
  deopt_jit_gen_object_only(gen, footer, state);
}

// Reimplementation of CPython's gen_dealloc that releases memory through
// our generator allocator instead of PyObject_GC_Del directly.
void gen_dealloc_with_custom_free(
    PyObject* self,
    bool clear_never_resumed = false,
    GenDataFooter* footer = nullptr,
    ModuleState* state = nullptr) {
  JIT_DCHECK(
      PyGen_Check(self) || PyCoro_CheckExact(self) || clear_never_resumed,
      "gen_dealloc_with_custom_free called on a non-generator object");

  auto* gen = reinterpret_cast<PyGenObject*>(self);

  bool has_weakref = gen->gi_weakreflist != nullptr;
  bool finalizer_is_inert = FRAME_STATE_FINISHED(gen->gi_frame_state);
  bool needs_untrack_retrack = has_weakref || !finalizer_is_inert;

  // The object is GC-tracked on entry. Only untrack here to clear weakrefs
  // (their callbacks can run arbitrary Python code), when clearing a
  // never-resumed generator, or when the finalizer can still run Python code
  // (frame not yet finished); otherwise leave it tracked for the finalizer.
  if (clear_never_resumed || needs_untrack_retrack) {
    untrack(gen);
  }

  if (has_weakref) {
    PyObject_ClearWeakRefs(self);
  }

  if (clear_never_resumed) {
#if PY_VERSION_HEX >= 0x030F0000
    gen->gi_frame_state = FRAME_CLEARED;
#else
    gen->gi_frame_state = FRAME_COMPLETED;
#endif
  } else {
    if (needs_untrack_retrack) {
      // Re-track into gen 0 so the finalizer sees correct GC state and any
      // resurrection lands in gen 0.
      track(self);
    }
    if (PyObject_CallFinalizerFromDealloc(self)) {
      return;
    }
    untrack(self);
  }

  JIT_DCHECK(
      !PyAsyncGen_CheckExact(gen),
      "Async generators aren't supported by the JIT");

  if (PyCoro_CheckExact(gen)) {
    Py_CLEAR(reinterpret_cast<PyCoroObject*>(gen)->cr_origin_or_finalizer);
  }

  _PyInterpreterFrame* frame = generatorFrame(gen);
  if (clear_never_resumed) {
    clearNeverResumedGenerator(
        reinterpret_cast<JitGenObject*>(gen), footer, state);
  } else if (gen->gi_frame_state < FRAME_CLEARED) {
    gen->gi_frame_state = FRAME_CLEARED;
    frame->previous = nullptr;
    _PyFrame_ClearExceptCode(frame);
    _PyErr_ClearExcState(&gen->gi_exc_state);
  }

  Ci_STACK_CLEAR(frame->FRAME_EXECUTABLE);

  Py_CLEAR(gen->gi_name);
  Py_CLEAR(gen->gi_qualname);

#ifdef ENABLE_GENERATOR_AWAITER
  Py_CLEAR(gen->gi_ci_awaiter);
#endif

  state = state != nullptr ? state : cinderx::getModuleState();
  state->jit_gen_allocator->free(self);
}

void jitgen_dealloc(PyObject* self) {
  ModuleState* state = cinderx::getModuleState();
  // Deopting a JIT generator can drop the last reference to the CinderX module,
  // whose state the rest of this function uses.
  Ref<> module =
      JitGen_CheckAny(self) ? Ref<>::create(state->cinderx_module) : Ref<>{};
  GenDataFooter* footer = neverResumedGeneratorFooter(self, state);
  bool clear_never_resumed = footer != nullptr;
  if (!clear_never_resumed && !deopt_jit_gen(self)) {
    JIT_ABORT("Tried to dealloc a running JIT generator");
  }

  gen_dealloc_with_custom_free(self, clear_never_resumed, footer, state);
}

int jitgen_traverse(PyObject* obj, visitproc visit, void* arg) {
  JitGenObject* jit_gen = JitGenObject::cast(obj);
  if (jit_gen != nullptr) {
    const GenDataFooter* gen_footer = jit_gen->genDataFooter();
    BorrowedRef<CompiledFunctionData> compiled_data =
        gen_footer->code_runtime->compilationData();
    if (!_Py_IsImmortal(compiled_data)) {
      // If we immortalized it then we didn't allocate the GC header either.
      Py_VISIT(compiled_data.get());
    }
    // Only visit JIT-specific live values if we have a valid yield point.
    // If yieldPoint is null, the generator hasn't yielded yet or has completed,
    // but we still need to call PyGen_Type.tp_traverse below to visit standard
    // generator references (gi_code, gi_frame, etc.).
    if (gen_footer->yieldPoint != nullptr) {
      size_t deopt_idx = gen_footer->yieldPoint->deoptIdx();
      const DeoptMetadata& meta =
          gen_footer->code_runtime->getDeoptMetadata(deopt_idx);
      for (const LiveValue& value : meta.live_values) {
        if (value.ref_kind != hir::RefKind::kOwned) {
          continue;
        }
        codegen::PhyLocation loc = value.location;
        JIT_CHECK(
            !loc.isRegister(),
            "DeoptMetadata for Yields should not reference registers");
        PyObject* v = *reinterpret_cast<PyObject**>(
            reinterpret_cast<uintptr_t>(gen_footer) + loc.loc);
        Py_VISIT(v);
      }
      JIT_CHECK(JitGen_CheckAny(obj), "Deopted during GC traversal");
    }

#if PY_VERSION_HEX < 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
    // In lightweight frame mode, frame->f_funcobj is set to a reifier singleton
    // rather than the actual function. The real function is stored in the
    // FrameHeader and contains func_closure with closure cells that may
    // participate in reference cycles. We must visit it explicitly since
    // _PyFrame_Traverse won't see it.
    if (jit_gen->gi_frame_state < FRAME_CLEARED) {
      _PyInterpreterFrame* frame = generatorFrame(jit_gen);
      BorrowedRef<PyFunctionObject> func = jitFrameGetFunction(frame);
      Py_VISIT(func.get());
    }
#endif
  }
  // Try to use CPython traverse as much as we can as it has internals which
  // are hard to borrow in 3.14 (compares 'visit' to a specific internal
  // function).
  return PyGen_Type.tp_traverse(obj, visit, arg);
}

void raise_already_running_exception(JitGenObject* jit_gen) {
  // If the executor is running we cannot deopt so have to replicate the
  // errors from CPython here.
  const char* msg = "generator already executing";
  if (Py_TYPE(jit_gen) == cinderx::getModuleState()->coro_type) {
    msg = "coroutine already executing";
  }
  PyErr_SetString(PyExc_ValueError, msg);
}

// Result of sending into a generator that has already finished, mirroring the
// FRAME_STATE_FINISHED arm of CPython's gen_send_ex().
PySendResult
send_to_exhausted_gen(JitGenObject* gen, PyObject* arg, PyObject** presult) {
  if (Py_TYPE(gen) == cinderx::getModuleState()->coro_type) {
    PyErr_SetString(
        PyExc_RuntimeError, "cannot reuse already awaited coroutine");
  } else if (arg != nullptr) {
    // Only send() gets a value back; next() wants a bare StopIteration.
    *presult = Py_None;
    return PYGEN_RETURN;
  }
  *presult = nullptr;
  return PYGEN_ERROR;
}

bool is_reentered_during_teardown(JitGenObject* gen) {
  return FRAME_STATE_FINISHED(gen->gi_frame_state) &&
      gen->gi_exc_state.previous_item != nullptr;
}

// Resumes a JIT generator. Calling this performs the same work as invoking the
// interpreter on a generator with a freshly created/suspended frame. As much
// as possible is broken out into C++ before control is passed to JIT code.
Ref<> send_core(JitGenObject* jit_gen, PyObject* arg, PyThreadState* tstate) {
  PyObject* gen_obj = reinterpret_cast<PyObject*>(jit_gen);
  GenDataFooter* gen_footer = jit_gen->genDataFooter();

  _PyInterpreterFrame* frame = generatorFrame(jit_gen);
  // See comment about reusing the cframe in jit_rt.cpp,
  // allocate_and_link_interpreter_frame().

  frame->previous = currentFrame(tstate);
  setCurrentFrame(tstate, frame);

  // Enter generated code.
  JIT_DCHECK(
      gen_footer->yieldPoint != nullptr,
      "Attempting to resume a generator with no yield point");
  Ref<> result = Ref<>::steal(gen_footer->resumeEntry(
      gen_obj, arg, 0 /* finish_yield_from (not used in 3.12+) */, tstate));

  // If we deopted then the interpreter will handle setting frame state and
  // there will no longer be any JIT state. We can check if this happened by
  // seeing if the type of the generator object is no longer a JitGenObject.
  if (JitGen_CheckAny(gen_obj)) {
    tstate->exc_info = jit_gen->gi_exc_state.previous_item;
    jit_gen->gi_exc_state.previous_item = nullptr;

    setCurrentFrame(tstate, frame->previous);

    frame->previous = nullptr;
    if (FRAME_STATE_FINISHED(jit_gen->gi_frame_state)) {
      jit_gen->gi_frame_state = FRAME_CLEARED;
      jitFrameClearExceptCode(frame);
      _PyErr_ClearExcState(&jit_gen->gi_exc_state);
    } else {
#if PY_VERSION_HEX >= 0x030E0000
      jit_gen->gi_frame_state = gen_footer->yieldPoint->isYieldFrom()
          ? FRAME_SUSPENDED_YIELD_FROM
          : FRAME_SUSPENDED;
#else
      jit_gen->gi_frame_state = FRAME_SUSPENDED;
#endif
    }
  }

  return result;
}

// This is a cut down version of gen_send_ex2() from genobject.c which only
// handles sending in values, and calls send_core() above to dispatch to a
// JIT function rather than executing with the interpreter. If any of the
// inputs would lead to an exception, try to deopt and hand back to the CPython
// version.
PySendResult jitgen_am_send(PyObject* obj, PyObject* arg, PyObject** presult) {
  JitGenObject* gen = JitGenObject::cast(obj);
  if (gen == nullptr) {
    return Py_TYPE(obj)->tp_as_async->am_send(obj, arg, presult);
  }

  if (is_reentered_during_teardown(gen)) {
    return send_to_exhausted_gen(gen, arg, presult);
  }

  // Check for user programming errors.
  if (gen->gi_frame_state >= FRAME_EXECUTING ||
      (gen->gi_frame_state == FRAME_CREATED && arg && !Py_IsNone(arg))) {
    // Try to deopt to easily reproduce CPython errors.
    if (!deopt_jit_gen(obj)) {
      raise_already_running_exception(gen);
      *presult = nullptr;
      return PYGEN_ERROR;
    }
    return Py_TYPE(obj)->tp_as_async->am_send(obj, arg, presult);
  }

  if (arg == nullptr) {
    arg = Py_None;
  }

  PyThreadState* tstate = PyThreadState_Get();
  _PyErr_StackItem* prev_exc_info = tstate->exc_info;
  gen->gi_exc_state.previous_item = prev_exc_info;
  tstate->exc_info = &gen->gi_exc_state;

  gen->gi_frame_state = FRAME_EXECUTING;
  EVAL_CALL_STAT_INC(EVAL_CALL_GENERATOR);

  // Execution happens here
  PyObject* result = send_core(gen, arg, tstate).release();

  JIT_DCHECK(tstate->exc_info == prev_exc_info, "Invalid exc_info");
  JIT_DCHECK(gen->gi_exc_state.previous_item == nullptr, "Invalid exc_state");
  JIT_DCHECK(gen->gi_frame_state != FRAME_EXECUTING, "Invalid frame state");
  _PyInterpreterFrame* frame = generatorFrame(gen);
  JIT_DCHECK(
      JitGen_CheckAny(obj) || frame->previous == nullptr,
      "Previous frame still linked");

  /* If the generator just returned (as opposed to yielding), signal
   * that the generator is exhausted. */
  if (result) {
    if (!FRAME_STATE_FINISHED(gen->gi_frame_state)) {
      *presult = result;
      return PYGEN_NEXT;
    }

    JIT_DCHECK(
        Py_IsNone(result) || !PyAsyncGen_CheckExact(gen), "Invalid result");
    if (Py_IsNone(result) && !PyAsyncGen_CheckExact(gen) && !arg) {
      /* Return NULL if called by gen_iternext() */
      Py_CLEAR(result);
    }

  } else {
    JIT_DCHECK(
        !PyErr_ExceptionMatches(PyExc_StopIteration),
        "Generator should not raise StopIteration");
    JIT_DCHECK(
        !PyAsyncGen_CheckExact(gen) ||
            !PyErr_ExceptionMatches(PyExc_StopAsyncIteration),
        "Async gen should not raise StopAsyncIteration");
  }

#ifdef ENABLE_GENERATOR_AWAITER
  Py_CLEAR(gen->gi_ci_awaiter);
#endif

#if PY_VERSION_HEX < 0x030E0000
  _PyErr_ClearExcState(&gen->gi_exc_state);
#else
  JIT_DCHECK(
      gen->gi_exc_state.exc_value == nullptr,
      "Should not have an exception by now");
#endif
  JIT_DCHECK(gen->gi_frame_state == FRAME_CLEARED, "Frame not cleared");

  *presult = result;
  return result ? PYGEN_RETURN : PYGEN_ERROR;
}

// Wrapper installed as am_send when the JIT is paused (e.g. instrumentation
// active). Deopts the generator so it resumes in interpreter mode with proper
// monitoring support, then delegates to the (now CPython) type's am_send.
PySendResult
jitgen_am_send_with_deopt(PyObject* obj, PyObject* arg, PyObject** presult) {
  auto* gen = reinterpret_cast<JitGenObject*>(obj);
  if (is_reentered_during_teardown(gen)) {
    return jitgen_am_send(obj, arg, presult);
  }
  if (deopt_jit_gen(obj)) {
    return Py_TYPE(obj)->tp_as_async->am_send(obj, arg, presult);
  }
  // Generator is FRAME_EXECUTING and can't be deopted right now.
  return jitgen_am_send(obj, arg, presult);
}

// The descriptors of send(), throw() and close() accept any receiver (see
// acceptAnyReceiver()). Besides JIT generators, allow the CPython generators
// and coroutines that JIT generators become when they deopt.
bool checkReceiver(PyObject* obj, const char* method) {
  if (JitGen_CheckAny(obj) || PyGen_CheckExact(obj) || PyCoro_CheckExact(obj)) {
    return true;
  }
  PyErr_Format(
      PyExc_TypeError,
      "descriptor '%s' for 'generator' or 'coroutine' objects doesn't apply to "
      "a '%.100s' object",
      method,
      Py_TYPE(obj)->tp_name);
  return false;
}

PyObject* jitgen_send(PyObject* obj, PyObject* arg) {
  if (!checkReceiver(obj, "send")) {
    return nullptr;
  }
  PyObject* result = nullptr;
  if (Py_TYPE(obj)->tp_as_async->am_send(obj, arg, &result) == PYGEN_RETURN) {
    if (result == Py_None) {
      PyErr_SetNone(PyExc_StopIteration);
    } else {
      _PyGen_SetStopIterationValue(result);
    }
    Py_CLEAR(result);
  }
  return result;
}

PyObject* jitgen_iternext(PyObject* obj) {
  PyObject* result = nullptr;
  if (Py_TYPE(obj)->tp_as_async->am_send(obj, nullptr, &result) ==
      PYGEN_RETURN) {
    if (result != Py_None) {
      _PyGen_SetStopIterationValue(result);
    }
    Py_CLEAR(result);
  }
  return result;
}

// Cached methods from base generator filled in by init_jit_genobject_type().
// These are unlikely to be performance sensitive and don't need to run
// particularly fast so we could do dynamic lookups. However, the obvious way
// of doing this is to first deopt and then do a method call. Deopting on throw
// or close isn't too bad, but doing so on __sizeof__() is a bit dubious as the
// generator may end up in the interpreter unnecessarily. So, I made the
// machinery to cache methods anyway and we may as well use it. This does all
// make the assumption that the methods on PyGen_Type don't change.
using GenThrowMeth = PyObject* (*)(PyObject * obj,
                                   PyObject* const* args,
                                   Py_ssize_t nargs);
GenThrowMeth gen_throw_meth;
PyCFunction gen_close_meth;
PyCFunction gen___sizeof___meth;

PyObject* jitgen_throw(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
  if (!checkReceiver(obj, "throw")) {
    return nullptr;
  }
  if (!JitGen_CheckAny(obj)) {
    return gen_throw_meth(obj, args, nargs);
  }
  auto* gen = reinterpret_cast<JitGenObject*>(obj);
  if (is_reentered_during_teardown(gen)) {
    if (Py_TYPE(gen) == cinderx::getModuleState()->coro_type) {
      PyErr_SetString(
          PyExc_RuntimeError, "cannot reuse already awaited coroutine");
      return nullptr;
    }
    return gen_throw_meth(obj, args, nargs);
  }
  // Always deopt as an exception being raised internally would cause a JIT
  // generator to deopt anyway.
  if (!deopt_jit_gen(obj)) {
    raise_already_running_exception(gen);
    return nullptr;
  }
  return gen_throw_meth(obj, args, nargs);
}

PyObject* jitgen_close(PyObject* obj, PyObject*) {
  if (!checkReceiver(obj, "close")) {
    return nullptr;
  }
  if (!JitGen_CheckAny(obj)) {
    return gen_close_meth(obj, nullptr);
  }
  auto* gen = reinterpret_cast<JitGenObject*>(obj);
  if (is_reentered_during_teardown(gen)) {
    Py_RETURN_NONE;
  }
  // Always deopt as closing either raises an exception in the generator which
  // would cause a deopt anyway or if the generator is already done then deopt
  // is cheap and won't rexecute in the interpreter.
  if (!deopt_jit_gen(obj)) {
    raise_already_running_exception(gen);
    return nullptr;
  }
  return gen_close_meth(obj, nullptr);
}

PyObject* jitgen_sizeof(PyObject* obj, PyObject*) {
  Ref<> base_size = Ref<>::steal(gen___sizeof___meth(obj, nullptr));
  if (base_size == nullptr) {
    return nullptr;
  }
  JitGenObject* jit_gen = JitGenObject::cast(obj);
  if (jit_gen == nullptr) {
    return base_size.release();
  }
  Py_ssize_t base_size_int = PyLong_AsSsize_t(base_size);
  if (base_size_int == -1 && PyErr_Occurred()) {
    return nullptr;
  }
  // The base size comes from CPython's gen_sizeof(), which derives everything
  // from the code object and so cannot see the JIT data in the generator's
  // tail.  Add:
  // +1 word for storing the GenDataFooter pointer
  // +size of the GenDataFooter
  // +the size of the JIT register spill area.
  uint32_t spill_size = jit_gen->genDataFooter()->code_runtime->spillSize();
  return PyLong_FromSsize_t(
      base_size_int + sizeof(GenDataFooter*) + sizeof(GenDataFooter) +
      spill_size);
}

PyObject* jitgen_getyieldfrom(PyObject* obj, void*) {
  JitGenObject* jit_gen = JitGenObject::cast(obj);
  if (jit_gen == nullptr) {
    return PyObject_GetAttrString(obj, "gi_yieldfrom");
  }
  PyObject* yield_from = jit_gen->yieldFrom();
  if (yield_from == nullptr) {
    Py_RETURN_NONE;
  }
  return yield_from;
}

PyObject* jitgen_getclass(PyObject*, void*) {
  return Py_NewRef(&PyGen_Type);
}

PyObject* jitcoro_getclass(PyObject*, void*) {
  return Py_NewRef(&PyCoro_Type);
}

void jitgen_finalize(PyObject* obj) {
  PyGenObject* gen = reinterpret_cast<PyGenObject*>(obj);

  ModuleState* state = cinderx::getModuleState();
  if (GenDataFooter* footer = neverResumedGeneratorFooter(obj, state)) {
    clearNeverResumedGenerator(
        reinterpret_cast<JitGenObject*>(gen), footer, state);
    return;
  }

  // Fast-path: generator has completed so there's nothing to do.
  if (FRAME_STATE_FINISHED(gen->gi_frame_state)) {
    return;
  }

  // Slow-path: generator is still running, so we deopt and defer to runtime
  // logic for raising errors/warnings and possibly closing the generator (which
  // would require a deopt anyway).
  JIT_CHECK(deopt_jit_gen(obj), "Tried to finalize a running JIT generator");
  PyGen_Type.tp_finalize(obj);
}

int jitgen_clear(PyObject* obj) {
  // tp_clear is called by the cyclic GC to break reference cycles.
  // We need to deopt the JIT generator so that the standard generator
  // tp_clear can properly clear all references.
  //
  // We cannot deopt while the generator's JIT code is on the stack, either
  // because it is still running or because it has finished and is releasing
  // its locals. In that case, return 0 without clearing - the GC will try
  // again later or the generator will complete and be collected normally.
  if (!deopt_jit_gen(obj)) {
    return 0;
  }
  // After deopting, the object is now a regular PyGenObject/PyCoroObject.
  // Delegate to the base type's tp_clear to break cycles.
  if (PyGen_Type.tp_clear != nullptr) {
    return PyGen_Type.tp_clear(obj);
  }
  return 0;
}

struct JitCoroWrapper {
  PyObject_HEAD
  PyObject* cw_coroutine;
};

void jitcoro_wrapper_dealloc(JitCoroWrapper* cw) {
  untrack(reinterpret_cast<PyObject*>(cw));
  Py_CLEAR(cw->cw_coroutine);
  PyTypeObject* tp = Py_TYPE(cw);
  PyObject_GC_Del(cw);
  Py_DECREF(tp);
}

PyObject* jitcoro_wrapper_iternext(JitCoroWrapper* cw) {
  return jitgen_iternext(cw->cw_coroutine);
}

PyObject* jitcoro_wrapper_send(JitCoroWrapper* cw, PyObject* arg) {
  return jitgen_send(cw->cw_coroutine, arg);
}

PyObject* jitcoro_wrapper_throw(
    JitCoroWrapper* cw,
    PyObject* const* args,
    Py_ssize_t nargs) {
  return jitgen_throw(cw->cw_coroutine, args, nargs);
}

PyObject* jitcoro_wrapper_close(JitCoroWrapper* cw, PyObject* args) {
  return jitgen_close(cw->cw_coroutine, args);
}

int jitcoro_wrapper_traverse(JitCoroWrapper* cw, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(cw));
  Py_VISIT(cw->cw_coroutine);
  return 0;
}

static PyMethodDef jitcoro_wrapper_methods[] = {
    {"send",
     reinterpret_cast<PyCFunction>(jitcoro_wrapper_send),
     METH_O,
     nullptr},
    {"throw", _PyCFunction_CAST(jitcoro_wrapper_throw), METH_FASTCALL, nullptr},
    {"close",
     reinterpret_cast<PyCFunction>(jitcoro_wrapper_close),
     METH_NOARGS,
     nullptr},
    {} /* Sentinel */
};

#ifdef ENABLE_GENERATOR_AWAITER

static void jitocorowrapper_set_awaiter(
    JitCoroWrapper* self,
    PyObject* awaiter) {
  Ci_PyAwaitable_SetAwaiter(self->cw_coroutine, awaiter);
}

static Ci_AsyncMethodsWithExtra jitcorowrapper_as_async = {
    .ame_async_methods = {},
    // Filled in by init_jit_genobject_type()
    .ame_setawaiter =
        reinterpret_cast<setawaiterfunc>(jitocorowrapper_set_awaiter),
};

[[maybe_unused]] PyAsyncMethods* jitcorowrapper_async_methods =
    &jitcorowrapper_as_async.ame_async_methods;

#else

#ifdef Ci_TPFLAGS_HAVE_AM_EXTRA
#undef Ci_TPFLAGS_HAVE_AM_EXTRA
#endif
#define Ci_TPFLAGS_HAVE_AM_EXTRA 0

[[maybe_unused]] PyAsyncMethods* jitcorowrapper_async_methods = nullptr;

#endif
} // namespace

PyType_Slot JitCoroWrapper_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(jitcoro_wrapper_dealloc)},
    {Py_tp_traverse, reinterpret_cast<void*>(jitcoro_wrapper_traverse)},
    {Py_tp_methods, jitcoro_wrapper_methods},
    {Py_tp_iter, reinterpret_cast<void*>(PyObject_SelfIter)},
    {Py_tp_iternext, reinterpret_cast<void*>(jitcoro_wrapper_iternext)},
    {Py_tp_getattro, reinterpret_cast<void*>(PyObject_GenericGetAttr)},
    {Py_tp_doc,
     (void*)"A wrapper object implementing __await__ for coroutines."},
    {0, nullptr},
};

PyType_Spec JitCoroWrapper_Spec = {
    .name = "_cinderx.coroutine_wrapper",
    .basicsize = sizeof(JitCoroWrapper),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
        Ci_TPFLAGS_HAVE_AM_EXTRA | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = JitCoroWrapper_slots,
};

namespace {

PyObject* jitcoro_await(PyCoroObject* coro) {
  auto state = cinderx::getModuleState();
  if (state == nullptr) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "Can't await JIT'd coroutine, CinderX module state doesn't exist");
    return nullptr;
  }
  if (state->coro_wrapper_type == nullptr) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "Can't await JIT'd coroutine, JIT coroutine wrapper type is null");
    return nullptr;
  }

  JitCoroWrapper* cw =
      PyObject_GC_New(JitCoroWrapper, state->coro_wrapper_type.get());
  if (cw == nullptr) {
    return nullptr;
  }
  cw->cw_coroutine = Py_NewRef(coro);
  track(cw);
  return reinterpret_cast<PyObject*>(cw);
}

// Unfortunately we need to fork this because it uses _PyCoroObject_CAST which
// includes an assert on the exact type of coroutine.
PyObject* jitcoro_repr(PyObject* self) {
  PyCoroObject* coro = reinterpret_cast<PyCoroObject*>(self);
  return PyUnicode_FromFormat(
      "<coroutine object %S at %p>", coro->cr_qualname, coro);
}

static PyMethodDef jitgen_methods[] = {
    {"send", reinterpret_cast<PyCFunction>(jitgen_send), METH_O, nullptr},
    {"throw",
     reinterpret_cast<PyCFunction>(jitgen_throw),
     METH_FASTCALL,
     nullptr},
    {"close",
     reinterpret_cast<PyCFunction>(jitgen_close),
     METH_NOARGS,
     nullptr},
    {"__sizeof__",
     reinterpret_cast<PyCFunction>(jitgen_sizeof),
     METH_NOARGS,
     nullptr},
#if PY_VERSION_HEX >= 0x030E0000
    {"__class_getitem__", nullptr, METH_O | METH_CLASS, nullptr},
#endif
    {} /* Sentinel */
};

// Null fields are copied from the base generator type by
// init_jit_genobject_type(). The order must match the one in genobject.c
static PyGetSetDef jitgen_getsetlist[] = {
    {"__name__", nullptr, nullptr, nullptr},
    {"__qualname__", nullptr, nullptr, nullptr},
    {"gi_yieldfrom", (getter)jitgen_getyieldfrom, nullptr, nullptr},
    {"gi_running", nullptr, nullptr, nullptr},
    {"gi_frame", nullptr, nullptr, nullptr},
    {"gi_suspended", nullptr, nullptr, nullptr},
    {"gi_code", nullptr, nullptr, nullptr},
#if PY_VERSION_HEX >= 0x030F0000
    {"gi_state", nullptr, nullptr, nullptr},
#endif
    {"__class__", jitgen_getclass, nullptr, nullptr},
    {} /* Sentinel */
};

// The fully null entries are filled in by init_jit_genobject_type()
static PyGetSetDef jitcoro_getsetlist[] = {
    {"__name__", nullptr, nullptr, nullptr},
    {"__qualname__", nullptr, nullptr, nullptr},
    {"cr_await", (getter)jitgen_getyieldfrom, nullptr, nullptr},
#if PY_VERSION_HEX >= 0x030E0000 && PY_VERSION_HEX < 0x030F0000
    {"cr_running", (getter)Cix_cr_getrunning, nullptr, nullptr},
#else
    {"cr_running", nullptr, nullptr, nullptr},
#endif
    {"cr_frame", nullptr, nullptr, nullptr},
    {"cr_code", nullptr, nullptr, nullptr},
#if PY_VERSION_HEX >= 0x030E0000 && PY_VERSION_HEX < 0x030F0000
    {"cr_suspended", (getter)Cix_cr_getsuspended, nullptr, nullptr},
#else
    {"cr_suspended", nullptr, nullptr, nullptr},
#endif
#if PY_VERSION_HEX >= 0x030F0000
    {"cr_state", nullptr, nullptr, nullptr},
#endif
#ifdef ENABLE_GENERATOR_AWAITER
    {"cr_ci_awaiter", nullptr, nullptr, nullptr},
    {"cr_awaiter", nullptr, nullptr, nullptr},
#endif
    {"__class__", jitcoro_getclass, nullptr, nullptr},
    {} /* Sentinel */
};

static PyMemberDef jitcoro_memberlist[] = {
    {"cr_origin",
     T_OBJECT,
     offsetof(PyCoroObject, cr_origin_or_finalizer),
     READONLY},
    {} /* Sentinel */
};

static PyMethodDef jitcoro_methods[] = {
    {"send", (PyCFunction)jitgen_send, METH_O, nullptr},
    {"throw", _PyCFunction_CAST(jitgen_throw), METH_FASTCALL, nullptr},
    {"close", (PyCFunction)jitgen_close, METH_NOARGS, nullptr},
    {"__sizeof__", (PyCFunction)jitgen_sizeof, METH_NOARGS, nullptr},
#if PY_VERSION_HEX >= 0x030E0000
    {"__class_getitem__", nullptr, METH_O | METH_CLASS, nullptr},
#endif
#ifdef ENABLE_GENERATOR_AWAITER
    {"__set_awaiter__", nullptr, METH_O, nullptr},
#endif
    {} /* Sentinel */
};

#ifdef ENABLE_GENERATOR_AWAITER

static Ci_AsyncMethodsWithExtra jitcoro_as_async = {
    .ame_async_methods =
        {
            .am_await = reinterpret_cast<unaryfunc>(jitcoro_await),
            .am_aiter = nullptr,
            .am_anext = nullptr,
            .am_send = (sendfunc)jitgen_am_send,
        },
    // Filled in by init_jit_genobject_type()
    .ame_setawaiter = nullptr,
};

#else

#ifdef Ci_TPFLAGS_HAVE_AM_EXTRA
#undef Ci_TPFLAGS_HAVE_AM_EXTRA
#endif
#define Ci_TPFLAGS_HAVE_AM_EXTRA 0

static PyAsyncMethods jitcoro_as_async = {
    .am_await = reinterpret_cast<unaryfunc>(jitcoro_await),
    .am_aiter = NULL,
    .am_anext = NULL,
    .am_send = (sendfunc)jitgen_am_send,
};

#endif

} // namespace

namespace {

// Other threads call am_send without synchronization (CPython reads the slot
// with plain loads), so on free-threaded builds it is only replaced while the
// world is stopped.
void setJitGenAmSend(sendfunc am_send) {
  BorrowedRef<PyTypeObject> gen_type = cinderx::getModuleState()->gen_type;
  BorrowedRef<PyTypeObject> coro_type = cinderx::getModuleState()->coro_type;
#ifdef Py_GIL_DISABLED
  PyInterpreterState* interp = PyInterpreterState_Get();
  bool stop_world = !isWorldStopped();
  if (stop_world) {
    _PyEval_StopTheWorld(interp);
  }
#endif
  gen_type->tp_as_async->am_send = am_send;
  coro_type->tp_as_async->am_send = am_send;
#ifdef Py_GIL_DISABLED
  if (stop_world) {
    _PyEval_StartTheWorld(interp);
  }
#endif
}

} // namespace

void patchJitGenAmSendForDeopt() {
  setJitGenAmSend(reinterpret_cast<sendfunc>(jitgen_am_send_with_deopt));
}

void unpatchJitGenAmSendForDeopt() {
  setJitGenAmSend(reinterpret_cast<sendfunc>(jitgen_am_send));
}

PyType_Slot gen_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(jitgen_dealloc)},
    {Py_tp_traverse, reinterpret_cast<void*>(jitgen_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(jitgen_clear)},
    {Py_tp_finalize, reinterpret_cast<void*>(jitgen_finalize)},
    {Py_tp_iter, reinterpret_cast<void*>(PyObject_SelfIter)},
    {Py_tp_iternext, reinterpret_cast<void*>(jitgen_iternext)},
    {Py_tp_methods, jitgen_methods},
    {Py_tp_getset, jitgen_getsetlist},
    {Py_am_send, reinterpret_cast<void*>(jitgen_am_send)},
    // gi_weakreflist
    {0, nullptr},
};

constexpr size_t kGenObjectSize =
#if PY_VERSION_HEX >= 0x030E0000
    sizeof(PyGenObject)
#else
    // For 3.12 and 3.13 generator objects are variable-sized, so we use
    // offsetof(). This is inherited from genobject.c.
    offsetof(PyGenObject, gi_iframe) + offsetof(_PyInterpreterFrame, localsplus)
#endif
    ;

PyType_Spec JitGen_Spec = {
    .name = "builtins.generator",
    // We store our pointer to JIT data in an additional
    // variable slot at the end of the object.
    .basicsize = kGenObjectSize + sizeof(GenDataFooter*),
    .itemsize = sizeof(PyObject*),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = gen_slots,
};

static_assert(sizeof(PyGenObject) == sizeof(PyCoroObject));

PyType_Slot coro_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(jitgen_dealloc)},
    {Py_tp_traverse, reinterpret_cast<void*>(jitgen_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(jitgen_clear)},
    {Py_tp_finalize, reinterpret_cast<void*>(jitgen_finalize)},
    {Py_tp_methods, jitcoro_methods},
    {Py_tp_members, jitcoro_memberlist},
    {Py_tp_getset, jitcoro_getsetlist},
    {Py_am_await, reinterpret_cast<void*>(jitcoro_await)},
    {Py_am_send, reinterpret_cast<void*>(jitgen_am_send)},
    {Py_tp_repr, reinterpret_cast<void*>(jitcoro_repr)},
    {0, nullptr},
};

PyType_Spec JitCoro_Spec = {
    .name = "builtins.coroutine",
    // We store our pointer to JIT data in an additional variable slot at the
    // end of the object.
    .basicsize = kGenObjectSize + sizeof(GenDataFooter*),
    .itemsize = sizeof(PyObject*),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
        Ci_TPFLAGS_HAVE_AM_EXTRA | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = coro_slots,
};

void deopt_jit_gen_object_only(
    JitGenObject* gen,
    GenDataFooter* footer,
    ModuleState* state) {
  [[maybe_unused]] bool has_cached_footer = footer != nullptr;
  if (footer == nullptr) {
    footer = gen->genDataFooter();
  }

#if CINDER_FRAME_HAS_JIT_MARKER
  setFrameJITMarker(generatorFrame(gen), false);
#endif

  PyTypeObject* old_type = Py_TYPE(gen);

  if (state == nullptr) {
    state = cinderx::getModuleState();
  }
  PyTypeObject* type =
      Py_TYPE(gen) == state->gen_type ? &PyGen_Type : &PyCoro_Type;
  Py_DECREF(old_type);
  Py_SET_TYPE(reinterpret_cast<PyObject*>(gen), type);
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  auto frame = generatorFrame(gen);
  if (gen->gi_frame_state != FRAME_CLEARED) {
    jitFrameRemoveReifier(frame);
  } else if constexpr (PY_VERSION_HEX < 0x030E0000) {
    // Normally we'll clear the function via jitFrameClearExceptCode. But
    // a user can call clear on a reified frame object which transfers
    // ownership of the _PyInterpreterFrame to the PyFrameObject and marks
    // the generator frame as cleared. In that case we still need to decref
    // the function which is stored before the _PyInterpreterFrame in 3.12.
    if (!has_cached_footer) {
      Py_XDECREF(jitFrameGetFunction(frame));
    }
  }
#endif
  CodeRuntime* code_runtime = std::exchange(footer->code_runtime, nullptr);
  Py_DECREF(code_runtime->compilationData().get());
  // Can free the CinderX module, so nothing may use `state` after this.
  state->jit_gen_allocator->releaseKeepAlive(reinterpret_cast<PyObject*>(gen));
}

bool deopt_jit_gen(PyObject* obj) {
  JitGenObject* jit_gen = JitGenObject::cast(obj);
  if (jit_gen == nullptr) {
    return true;
  }
  if (jit_gen->gi_frame_state == FRAME_EXECUTING) {
    return false;
  }
  if (jit_gen->gi_exc_state.previous_item != nullptr) {
    JIT_DCHECK(
        FRAME_STATE_FINISHED(jit_gen->gi_frame_state),
        "JIT generator is executing with an unexpected frame state");
    // CPython links gi_exc_state into the thread's exception stack while a
    // generator is executing.  The JIT keeps that link until resumeEntry()
    // returns, so a non-null previous_item here means that teardown Decrefs are
    // still running even though gi_frame_state is already finished.  Deopting
    // would release the code we are executing, so refuse.  Normal generator
    // operations handle this state before trying to deopt; this remains
    // necessary for callers such as _deopt_gen() and global deopt.
    return false;
  }

  GenDataFooter* gen_footer = jit_gen->genDataFooter();
  if (gen_footer->yieldPoint) {
    // TODO: This "deopting" mechanism should be better shared with the
    // similar machinery for general JIT deopting. Among other things we're
    // missing deopt logging here. Although if we used the existing stuff
    // for this it might be misleading as the "cause" will not be an
    // executed instruction.
    const DeoptMetadata& deopt_meta =
        gen_footer->code_runtime->getDeoptMetadata(
            gen_footer->yieldPoint->deoptIdx());
    JIT_CHECK(
        deopt_meta.inline_depth() == 0,
        "inline functions not supported for generators");
    auto frame = generatorFrame(jit_gen);
    jitFramePopulateFrame(frame);
    reifyGeneratorFrame(
        frame, deopt_meta, deopt_meta.innermostFrame(), gen_footer);
    // Ownership of references has been transferred from JIT to interpreter.
    releaseRefs(deopt_meta, gen_footer);
  } else {
    JIT_CHECK(
        FRAME_STATE_FINISHED(jit_gen->gi_frame_state),
        "JIT generator has no yield point and is not running or completed");
  }

  deopt_jit_gen_object_only(jit_gen);

  return true;
}

namespace {

// A JIT generator that deopts during send(), throw() or close() becomes a
// PyGen_Type or PyCoro_Type object. A legacy profile function is passed the
// method descriptor bound to its receiver again after the call, and binding
// fails if the receiver is no longer an instance of the descriptor's type. So
// these descriptors are recreated for `object`; the methods check the receiver.
void acceptAnyReceiver(PyTypeObject* type) {
  for (PyMethodDef* def = type->tp_methods; def->ml_name != nullptr; ++def) {
    std::string_view name{def->ml_name};
    if (name != "send" && name != "throw" && name != "close") {
      continue;
    }
    BorrowedRef<> old_descr = PyDict_GetItemString(type->tp_dict, def->ml_name);
    JIT_CHECK(old_descr != nullptr, "Missing {} on {}", name, type->tp_name);
    // Keep the qualified name, e.g. "generator.send", for error messages.
    auto qualname =
        Ref<>::steal(PyObject_GetAttrString(old_descr, "__qualname__"));
    auto descr = Ref<>::steal(PyDescr_NewMethod(&PyBaseObject_Type, def));
    JIT_CHECK(
        qualname != nullptr && descr != nullptr,
        "Failed to recreate the {} method of {}",
        name,
        type->tp_name);
    Py_XSETREF(
        reinterpret_cast<PyDescrObject*>(descr.get())->d_qualname,
        qualname.release());
    JIT_CHECK(
        PyDict_SetItemString(type->tp_dict, def->ml_name, descr) == 0,
        "Failed to replace the {} method of {}",
        name,
        type->tp_name);
  }
  PyType_Modified(type);
}

} // namespace

// Cache/copy features of PyGen_Type so we don't need to reimplement them.
void init_jit_genobject_type() {
  using namespace std::literals;

  auto state = cinderx::getModuleState();
  JIT_THROW_IF(
      state == nullptr,
      "Cannot initialize JIT generator types, CinderX module state doesn't "
      "exist");

  // Copy base type functions.
  BorrowedRef<PyTypeObject> gen_type = state->gen_type;
  BorrowedRef<PyTypeObject> coro_type = state->coro_type;

  gen_type->tp_repr = PyGen_Type.tp_repr;

  // Fields that can't be set via PyType_Spec
  gen_type->tp_dictoffset = 0;
  gen_type->tp_weaklistoffset = offsetof(PyGenObject, gi_weakreflist);

  coro_type->tp_dictoffset = 0;
  coro_type->tp_weaklistoffset = offsetof(PyGenObject, gi_weakreflist);
  coro_type->tp_as_async = reinterpret_cast<PyAsyncMethods*>(&jitcoro_as_async);

  // Copy globally cached methods
  for (PyMethodDef* gen_methods = PyGen_Type.tp_methods;
       gen_methods->ml_name != nullptr;
       ++gen_methods) {
    if (gen_methods->ml_name == "throw"sv) {
      gen_throw_meth = reinterpret_cast<GenThrowMeth>(gen_methods->ml_meth);
    } else if (gen_methods->ml_name == "close"sv) {
      gen_close_meth = gen_methods->ml_meth;
    } else if (gen_methods->ml_name == "__sizeof__"sv) {
      gen___sizeof___meth = gen_methods->ml_meth;
    }
  }
  JIT_CHECK(
      gen_throw_meth != nullptr && gen_close_meth != nullptr &&
          gen___sizeof___meth != nullptr,
      "Could not find all needed methods in PyGen_Type");

  // Copy get/setters
  auto copy_getset = [](PyGetSetDef* src, PyGetSetDef* target) {
    int i;
    for (i = 0; src[i].name != nullptr; ++i) {
      JIT_CHECK(
          target[i].name != nullptr,
          "Missing getter/setter on JIT generator: {}",
          src[i].name);
      JIT_CHECK(
          std::string_view(target[i].name) == src[i].name,
          "Name mismatch: {} != {}",
          target[i].name,
          src[i].name);
      if (target[i].get == nullptr) {
        target[i].get = src[i].get;
      }
      if (target[i].set == nullptr) {
        target[i].set = src[i].set;
      }
      if (target[i].doc == nullptr) {
        target[i].doc = src[i].doc;
      }
    }
    if (target[i].name != nullptr && strcmp(target[i].name, "__class__") == 0) {
      // Allow extra class which overrides the type to be the CPython type
      // for the purpose of isinstance checks.
      i++;
    }
    JIT_CHECK(target[i].name == nullptr, "Extra name: {}", target[i].name);
  };
  copy_getset(PyGen_Type.tp_getset, gen_type->tp_getset);
  copy_getset(PyCoro_Type.tp_getset, coro_type->tp_getset);

  // Copy methods
  auto copy_methods = [](PyMethodDef* src, PyMethodDef* target) {
    int i;
    for (i = 0; src[i].ml_name != nullptr; ++i) {
      JIT_CHECK(
          target[i].ml_name != nullptr,
          "Missing method on JIT generator: {}",
          src[i].ml_name);
      JIT_CHECK(
          std::string_view(target[i].ml_name) == src[i].ml_name,
          "Name mismatch: {} != {}",
          target[i].ml_name,
          src[i].ml_name);
      if (target[i].ml_meth == nullptr) {
        target[i].ml_meth = src[i].ml_meth;
      }
      JIT_CHECK(
          target[i].ml_flags == src[i].ml_flags,
          "Flags mismatch for {}",
          target[i].ml_name);
      if (target[i].ml_doc == nullptr) {
        target[i].ml_doc = src[i].ml_doc;
      }
    }
    JIT_CHECK(
        target[i].ml_name == nullptr, "Extra name: {}", target[i].ml_name);
  };
  copy_methods(PyGen_Type.tp_methods, gen_type->tp_methods);
  copy_methods(PyCoro_Type.tp_methods, coro_type->tp_methods);

  acceptAnyReceiver(gen_type);
  acceptAnyReceiver(coro_type);

  if constexpr (kFreeThreadedBuild) {
    // In free-threaded builds, GC objects need to come from the mimalloc heaps
    // to make GC scans and refcounting work.  Plus, PyObjectAllocator isn't
    // thread-safe yet.
    state->jit_gen_allocator =
        std::make_unique<PyObjectAllocator>(PyObjectAllocatorConfig{});
  } else {
    auto const& config = getConfig();
    state->jit_gen_allocator =
        std::make_unique<PyObjectAllocator>(PyObjectAllocatorConfig{
            .entry_count = config.gen_free_list_entry_count,
            .entry_size = config.gen_free_list_entry_size});
  }
  // Freeing a JIT generator needs the module state.
  state->jit_gen_allocator->setKeepAlive(state->cinderx_module);

  // Override dealloc so our allocator can reclaim our objects.
  JIT_CHECK(
      PyGen_Type.tp_dealloc == original_gen_dealloc &&
          PyCoro_Type.tp_dealloc == original_coro_dealloc,
      "PyGen/Coro_Type already overridden");
  PyGen_Type.tp_dealloc = reinterpret_cast<destructor>(jitgen_dealloc);
  PyCoro_Type.tp_dealloc = reinterpret_cast<destructor>(jitgen_dealloc);

#ifdef ENABLE_GENERATOR_AWAITER
  JIT_CHECK(
      PyCoro_Type.tp_flags & Ci_TPFLAGS_HAVE_AM_EXTRA,
      "No AM_EXTRA on coro type");
  auto coro_ame =
      reinterpret_cast<Ci_AsyncMethodsWithExtra*>(PyCoro_Type.tp_as_async);
  jitcoro_as_async.ame_setawaiter = coro_ame->ame_setawaiter;
  if (state->coro_wrapper_type != nullptr) {
    state->coro_wrapper_type->tp_as_async =
        reinterpret_cast<PyAsyncMethods*>(&jitcorowrapper_as_async);
  }
#else
  if (state->coro_wrapper_type != nullptr) {
    state->coro_wrapper_type->tp_as_async = jitcorowrapper_async_methods;
  }
#endif
}

void shutdown_jit_genobject_type() {
  PyGen_Type.tp_dealloc = original_gen_dealloc;
  PyCoro_Type.tp_dealloc = original_coro_dealloc;
}

} // namespace cinderx::jit

PyObject* JitGen_yf(PyGenObject* gen) {
  auto jit_gen = cinderx::jit::JitGenObject::cast(gen);
  return jit_gen == nullptr ? _PyGen_yf(gen) : jit_gen->yieldFrom();
}
