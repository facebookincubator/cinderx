// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <gtest/gtest.h>

#include "cinderx/RuntimeTests/fixtures.h"

namespace cinderx {

using JITListTest = RuntimeTest;

TEST_F(JITListTest, PrecompileAllTraversesUnlistedIntermediateCode) {
  runCode(R"(
import cinderx.jit

def outer():
    def middle():
        def inner():
            return 42
        return inner
    return middle

cinderx.jit.append_jit_list(f"{__name__}:outer")
cinderx.jit.append_jit_list(f"{__name__}:outer.<locals>.middle.<locals>.inner")
assert cinderx.jit.precompile_all(workers=2)
assert cinderx.jit.is_jit_compiled(outer)
middle = outer()
assert not cinderx.jit.is_jit_compiled(middle)
inner = middle()
assert cinderx.jit.is_jit_compiled(inner)
assert inner() == 42
)");
}

} // namespace cinderx
