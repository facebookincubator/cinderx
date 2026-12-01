// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/util.h"
#include "cinderx/Jit/code_runtime.h"
#include "cinderx/Jit/frame_header.h"

namespace cinderx::jit {

// JIT spill data is stored at negative offsets from the frame-base register
// selected by FrameBaseConfig. Regular functions use the native frame pointer.
// Generators use a heap data area that persists while suspended: x64 swaps its
// frame pointer to the GenDataFooter, while ARM64 uses x27 and keeps x29 on the
// native stack.
//
// While the content of spill data is arbitrary depending on the function, we
// also have a few items of data about the current generator we want to access
// quickly. We can do this via positive offsets from the frame-base register
// into the GenDataFooter struct defined below.
//
// Together the spill data and GenDataFooter make up the complete JIT-specific
// data needed for a generator. PyGenObject::gi_jit_data points above the _top_
// of the spill data (i.e. at the start of the footer). This allows us to
// easily set the selected frame-base register on generator resume.
//
// Both live in the generator object's own variable-length tail rather than in
// a separate heap block, so they are freed along with the generator.  The
// number of spill bytes is a property of the compiled code, not of any one
// generator, and is held by CodeRuntime::spillSize().
struct GenDataFooter {
  // Copy of the native frame record. On x64, stack walkers read it through the
  // frame pointer while it points to this footer.
  uint64_t linkAddress{};
  uint64_t returnAddress{};

  // Native stack frame pointer of the current creation or resume invocation.
  uint64_t originalFramePointer{};

  // Static data specific to the current yield point. Only non-null when we are
  // suspended.
  GenYieldPoint* yieldPoint{};

  // Entry-point to resume a JIT generator.
  GenResumeFunc resumeEntry{};

  // Associated generator object
  PyGenObject* gen{};

  // The runtime whose code this generator is executing. Its compiled data is
  // Py_INCREF'd when stored, Py_DECREF'd when the generator is deopted.
  CodeRuntime* code_runtime{nullptr};

#if CINDER_CAN_IDENTIFY_JIT_FRAMES
  // Frame header used for tracking the current frame.
  FrameHeader frame_header;
#endif
};

GenDataFooter** jitGenDataFooterPtr(PyGenObject* gen, PyCodeObject* gen_code);

GenDataFooter** jitGenDataFooterPtr(PyGenObject* gen);

GenDataFooter* jitGenDataFooter(PyGenObject* gen);

} // namespace cinderx::jit
