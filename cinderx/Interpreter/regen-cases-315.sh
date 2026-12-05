#!/usr/bin/env bash
# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

set -e

# Copied from cpython Makefile
# Point srcdir to the internal copy of cpython 3.15 so we can use the cases_generator
srcdir='../../../third-party/python/3.15/patched'

# Fail if an override in cinder-bytecodes.c would be silently dropped.
PYTHONPATH=$srcdir/Tools/cases_generator \
fbpython -- \
    check_cinder_bytecodes.py \
        $srcdir/Python/bytecodes.c \
        3.15/cinder-bytecodes.c

PYTHONPATH=$srcdir/Tools/cases_generator \
fbpython -- \
    $srcdir/Tools/cases_generator/tier1_generator.py \
        -o 3.15/Includes/generated_cases.c.h \
        $srcdir/Python/bytecodes.c \
        3.15/cinder-bytecodes.c

PYTHONPATH=$srcdir/Tools/cases_generator \
fbpython -- \
    $srcdir/Tools/cases_generator/target_generator.py \
        -o 3.15/cinderx_opcode_targets.h \
        $srcdir/Python/bytecodes.c \
        3.15/cinder-bytecodes.c

gen='generated'
# Correct interpreter/thread-state field offsets for runtime layout skew
# (no-op when layouts match); see cinderx/Common/runtime_offsets.h.
fbpython ../UpstreamBorrow/biased_offsets.py 3.15/Includes/generated_cases.c.h

sed -i "1i // @$gen" 3.15/Includes/generated_cases.c.h
