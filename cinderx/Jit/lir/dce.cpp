// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/lir/dce.h"

#include "cinderx/Common/containers.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/lir/instruction.h"
#include "cinderx/Jit/lir/operand.h"

namespace cinderx::jit::lir {

// For the purposes of dead code elimination, we consider writes to physical
// registers as affecting memory.
static inline bool operandAffectsMemory(const Operand* operand) {
  return (
      operand->isReg() || operand->isStack() || operand->isMem() ||
      operand->isInd());
}

// This function determines whether an instruction should be part of the root
// live set - that is, whether it contains control flow or memory effects which
// mean that we should unconditionally keep this instruction.
static bool isUseful(const Instruction* instruction) {
  Opcode opcode = instruction->opcode();
  JIT_CHECK(
      instruction->output() != nullptr || isEssential(opcode),
      "Any instruction without an output must be marked as essential.");
  // kCompare produces a value consumed through explicit operands; it only
  // becomes a flag-setting kCmp in target selection, which runs after DCE.
  // Keep the writesFlags() classification (it is load-bearing for fusion
  // legality) but don't root on it, so bypassed compares die with their
  // inputs once unreferenced.
  // kLoadThreadState only clobbers flags when it falls back to calling the
  // thread state getter; an unused one can still be removed.
  return (
      isAnyBranch(opcode) || isTerminator(opcode) ||
      (writesFlags(opcode) && opcode != Opcode::kCompare &&
       opcode != Opcode::kLoadThreadState) ||
      isEssential(opcode) || operandAffectsMemory(instruction->output()));
}

void eliminateDeadCode(Function* function) {
  Worklist<Instruction*> worklist;
  UnorderedSet<Instruction*> live_set;
  auto mark_live = [&](Instruction* instruction) {
    if (live_set.insert(instruction).second) {
      worklist.push(instruction);
    }
  };
  for (auto& block : function->basicBlocks()) {
    for (auto& instruction : block->instructions()) {
      if (isUseful(instruction.get())) {
        mark_live(instruction.get());
      }
    }
  }
  auto add_linked_instruction_to_worklist = [&](Operand* operand) {
    if (operand == nullptr || !operand->isLinked()) {
      return;
    }
    Instruction* linked_instruction = operand->getLinkedInstr();
    mark_live(linked_instruction);
  };
  auto add_all_operand_registers_to_worklist = [&](Operand* operand) {
    if (operand->isInd()) {
      MemoryIndirect* indirect = operand->getMemoryIndirect();
      add_linked_instruction_to_worklist(indirect->getBaseRegOperand());
      add_linked_instruction_to_worklist(indirect->getIndexRegOperand());
    } else {
      add_linked_instruction_to_worklist(operand);
    };
  };
  // Compute the live set by adding all operands referenced by already live
  // elements.
  while (!worklist.empty()) {
    auto live_op = worklist.front();
    worklist.pop();
    live_op->foreachInputOperand(add_all_operand_registers_to_worklist);
    // We also need to ensure that any registers referenced by the output are
    // visited.
    if (live_op->output() != nullptr) {
      add_all_operand_registers_to_worklist(live_op->output());
    }
  }
  // Filter anything not in the live set out.
  for (auto& block : function->basicBlocks()) {
    for (auto instruction_iterator = block->instructions().begin();
         instruction_iterator != block->instructions().end();) {
      // The LIR APIs for removing instructions takes an iterator. We keep a
      // reference to the iterator before incrementing to ensure we can remove
      // instructions as needed and keep looping.
      auto iterator_to_remove = instruction_iterator;
      ++instruction_iterator;

      if (!live_set.contains(iterator_to_remove->get())) {
        block->removeInstr(iterator_to_remove);
      }
    }
  }
}

} // namespace cinderx::jit::lir
