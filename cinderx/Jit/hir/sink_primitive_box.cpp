// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/sink_primitive_box.h"

#include "cinderx/Jit/hir/analysis.h"
#include "cinderx/Jit/hir/hir.h"

#include <unordered_map>
#include <vector>

namespace cinderx::jit::hir {

namespace {

bool isSinkable(const Instr& instr) {
  // MemoryView::readRaw reads a LiveValue as a full 64-bit word and has no
  // record of its width, so a narrower primitive would re-box from unextended
  // bits.
  return instr.isPrimitiveBox() &&
      instr.as<PrimitiveBox>().type() <= (TCDouble | TCInt64 | TCUInt64);
}

// Instructions whose uses only count once something needs their output.  Phi
// and Assign forward whatever they are given, and a sinkable box disappears
// along with its frame state when nothing consumes what it produces.
bool hasConditionalUses(const Instr& instr) {
  return instr.isPhi() || instr.isAssign() || isSinkable(instr);
}

// What a not-yet-required Phi or Assign would carry once every unrequired box
// is sunk: the union of the primitive kinds reaching it, and whether any input
// will still be an object.
struct MergeInputs {
  Type primitive{TBottom};
  bool has_object{false};
};

bool isMerge(const Instr& instr) {
  return instr.isPhi() || instr.isAssign();
}

// Mark each Phi or Assign whose inputs would end up mixing unboxed and boxed
// values (or different primitive kinds) as requiring an object.  Returns true
// if anything was marked.
template <typename MarkFn>
bool keepMixedMergesBoxed(
    Function& func,
    const RegisterSet& required_objects,
    MarkFn&& markBoxed) {
  std::unordered_map<Register*, MergeInputs> merges;
  for (auto& block : func.cfg.blocks) {
    for (Instr& instr : block) {
      if (isMerge(instr) && !required_objects.contains(instr.output())) {
        merges.emplace(instr.output(), MergeInputs{});
      }
    }
  }
  if (merges.empty()) {
    return false;
  }

  // Propagate through chains (and loops) of merges until nothing changes.
  for (bool changed = true; changed;) {
    changed = false;
    for (auto& [output, state] : merges) {
      MergeInputs next = state;
      for (Register* operand : output->instr()->getOperands()) {
        const Instr& def = *operand->instr();
        if (required_objects.contains(operand)) {
          next.has_object = true;
        } else if (isSinkable(def)) {
          next.primitive |= def.as<PrimitiveBox>().type();
        } else if (auto it = merges.find(operand); it != merges.end()) {
          next.primitive |= it->second.primitive;
          next.has_object |= it->second.has_object;
        } else if (operand->type() <= TNullptr) {
          // An unset local.  Frame states already keep nullable merges boxed.
        } else if (operand->type().couldBe(TObject)) {
          next.has_object = true;
        } else {
          next.primitive |= operand->type();
        }
      }
      if (next.primitive != state.primitive ||
          next.has_object != state.has_object) {
        state = next;
        changed = true;
      }
    }
  }

  bool marked = false;
  for (auto& [output, state] : merges) {
    if (state.primitive == TBottom || !output->type().couldBe(TObject)) {
      continue;
    }
    bool single_kind = state.primitive <= TCInt64 ||
        state.primitive <= TCUInt64 || state.primitive <= TCDouble;
    if (state.has_object || !single_kind) {
      markBoxed(output);
      marked |= required_objects.contains(output);
    }
  }
  return marked;
}

// Collect the registers that must still hold a real PyObject after this pass.
//
// A box whose output is missing from this set is never consumed as a PyObject:
// it exists only so a deopt can hand the boxed value back to the interpreter,
// which the deopt machinery can do from the unboxed value instead.
RegisterSet collectBoxedUses(Function& func) {
  RegisterSet required_objects;
  std::vector<Register*> worklist;
  const RegUses direct_uses = collectDirectRegUses(func);

  auto markBoxed = [&](Register* reg) {
    if (reg != nullptr && reg->type().couldBe(TObject) &&
        required_objects.insert(reg).second) {
      worklist.push_back(reg);
    }
  };

  // Record what `instr` needs as an object, given that it survives the pass.
  auto markRequiredInputs = [&](const Instr& instr) {
    // UseType exists to tell GuardTypeRemoval that a type is relied upon; it
    // is a no-op assertion rather than a consumer of the value.
    if (!instr.isUseType()) {
      for (Register* operand : instr.getOperands()) {
        markBoxed(operand);
      }
    }
    const DeoptBase* deopt = instr.asDeoptBase();
    if (deopt == nullptr) {
      return;
    }
    // The guilty register is reported to the deopt machinery, so it has to
    // survive as a real object.
    markBoxed(deopt->guiltyReg());
    if (FrameState* frame = deopt->frameState()) {
      // Frame state is restore-only, except that no unboxed value can stand in
      // for the unset local a nullable register may be holding.
      frame->visitUses([&](Register* reg) {
        if (reg->type().couldBe(TNullptr)) {
          markBoxed(reg);
        }
        return true;
      });
    }
  };

  auto propagate = [&] {
    while (!worklist.empty()) {
      Register* reg = worklist.back();
      worklist.pop_back();
      if (auto it = direct_uses.find(reg); it != direct_uses.end()) {
        for (Instr* user : it->second) {
          if (user->isPhi() || user->isAssign()) {
            markBoxed(user->output());
          }
        }
      }
      const Instr& instr = *reg->instr();
      if (hasConditionalUses(instr)) {
        markRequiredInputs(instr);
      }
    }
  };

  for (const auto& block : func.cfg.blocks) {
    for (const Instr& instr : block) {
      if (!hasConditionalUses(instr)) {
        markRequiredInputs(instr);
      }
    }
  }
  propagate();

  // A Phi or Assign produces one register, so after sinking its inputs must
  // all be objects or all be the same primitive kind.  Keep boxed any merge
  // that would otherwise combine a sunk box with an object (or with a box of a
  // different primitive kind), then repeat until no such merge remains.
  while (keepMixedMergesBoxed(func, required_objects, markBoxed)) {
    propagate();
  }
  return required_objects;
}

} // namespace

bool SinkPrimitiveBox::run(Function& func) {
  RegisterSet required_objects = collectBoxedUses(func);

  // Map each box we can remove to the unboxed value it was built from.
  std::unordered_map<Register*, Register*> sink_map;
  std::vector<Instr*> dead_instrs;
  for (auto& block : func.cfg.blocks) {
    for (Instr& instr : block) {
      if (isSinkable(instr) && !required_objects.contains(instr.output())) {
        sink_map.emplace(instr.output(), instr.as<PrimitiveBox>().value());
        dead_instrs.push_back(&instr);
      }
    }
  }

  if (sink_map.empty()) {
    return false;
  }

  // Rewrite the boxes' remaining (frame-state only) uses to the unboxed value.
  // The deopt machinery records the unboxed value's kind and re-boxes it if a
  // deopt fires, so the box is no longer needed on the fast path.
  for (auto& block : func.cfg.blocks) {
    for (Instr& instr : block) {
      // A UseType assertion on a sunk box has nothing left to assert, and
      // rewriting it to a primitive-typed register would be inconsistent.
      if (instr.isUseType() && sink_map.contains(instr.getOperand(0))) {
        dead_instrs.push_back(&instr);
        continue;
      }
      instr.visitUses([&](Register*& reg) {
        auto it = sink_map.find(reg);
        if (it != sink_map.end()) {
          reg = it->second;
        }
        return true;
      });
    }
  }

  // The boxes (and their UseType assertions) now have no uses.
  for (Instr* instr : dead_instrs) {
    instr->unlink();
    delete instr;
  }

  // Rewriting inputs can change the type of a Phi or Assign that carried the
  // boxed value through SSA bookkeeping.
  reflowTypes(func);
  return true;
}

} // namespace cinderx::jit::hir
