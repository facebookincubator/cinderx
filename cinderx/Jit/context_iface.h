// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/ref.h"

namespace cinderx::jit {

class alignas(16) CodeRuntime;
class NestedCompileData;

enum class JitEligibility { Ineligible, JitListEligible, Eligible };

class IJitContext {
 public:
  IJitContext() {}
  virtual ~IJitContext() = default;

  virtual CodeRuntime* lookupCodeRuntime(
      BorrowedRef<PyFunctionObject> func) = 0;

#ifndef ENABLE_CODE_OBJECT_GC
  virtual NestedCompileData* getOrCreateNestedCompileData(
      BorrowedRef<> module_name,
      BorrowedRef<PyCodeObject> code,
      JitEligibility eligibility) = 0;
#endif
};

} // namespace cinderx::jit
