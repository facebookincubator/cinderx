#!/usr/bin/env bash
# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

set -e

root=$(sl root)
buck2 run fbcode//cinderx/PythonLib/opcodes:assign_opcode_numbers315 -- $root/fbcode/cinderx/PythonLib/opcodes/3_15/opcode.py

buck2 run :gen-opcodes-315 -- $root/fbcode/cinderx/Interpreter/3.15/cinder_opcode_ids.h
