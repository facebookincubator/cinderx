// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/insert_update_prev_instr.h"

#include "cinderx/Common/code.h"
#include "cinderx/Jit/hir/instr_effects.h"
#include "cinderx/UpstreamBorrow/borrowed.h" // @donotremove

#include <stack>
#include <vector>

namespace cinderx::jit::hir {

namespace {

class BytecodeIndexToLine {
 public:
  explicit BytecodeIndexToLine(PyCodeObject* co) {
    size_t num_indices = countIndices(co);
    index_to_line_.reserve(num_indices);
    PyCodeAddressRange range;
    Cix_PyCode_InitAddressRange(co, &range);
    size_t idx = 0;
    while (Cix_PyLineTable_NextAddressRange(&range)) {
      if (idx >= num_indices) {
        break;
      }
      JIT_DCHECK(
          range.ar_start % sizeof(_Py_CODEUNIT) == 0,
          "offsets should be a multiple of code-units");
      JIT_DCHECK(
          idx == range.ar_start / sizeof(_Py_CODEUNIT),
          "Index does not line up with range");
      for (; idx < range.ar_end / sizeof(_Py_CODEUNIT); idx++) {
        index_to_line_.emplace_back(range.ar_line);
      }
    }
  }

  int lineNoFor(BCIndex index) const {
    if (index.value() < 0) {
      return -1;
    }
    if (index.value() >= index_to_line_.size()) {
      // test.test_exceptions.PEP626Tests.test_missing_lineno_shows_as_none
      // specifically checks that things work when there isn't enough line
      // number information.
      return -1;
    } else {
      return index_to_line_[index.value()];
    }
  }

 private:
  std::vector<int> index_to_line_;
};

struct InlineStackState {
  BasicBlock* block;
  BeginInlinedFunction* parent;
};

// Whether the frame's current instruction may be read while `instr` runs.
// Besides arbitrary code, any allocation can read it: tracemalloc records it,
// and a collection can run finalizers. Every allocating instruction can raise,
// so treat all deopting instructions as readers, except checks and guards,
// which only deopt (and deopting restores the current instruction itself).
[[maybe_unused]] bool readsCurrentInstr(const Instr& instr) {
  if (hasArbitraryExecution(instr)) {
    return true;
  }
  if (instr.asDeoptBase() == nullptr) {
    return false;
  }
  switch (instr.opcode()) {
    case Opcode::kCast:
    case Opcode::kCheckErrOccurred:
    case Opcode::kCheckExc:
    case Opcode::kCheckField:
    case Opcode::kCheckFreevar:
    case Opcode::kCheckNeg:
    case Opcode::kCheckSequenceBounds:
    case Opcode::kCheckVar:
    case Opcode::kDeopt:
    case Opcode::kDeoptPatchpoint:
    case Opcode::kGuard:
    case Opcode::kGuardIs:
    case Opcode::kGuardType:
    case Opcode::kIsNegativeAndErrOccurred:
    case Opcode::kRaise:
    case Opcode::kRaiseStatic:
    case Opcode::kRaiseUnhandled:
      return false;
    default:
      return true;
  }
}

} // namespace

bool InsertUpdatePrevInstr::run(Function& func) {
  // We can have instructions w/ different code objects when we have
  // inlined functions so we maintain multiple BytecodeIndexToLine based upon
  // the code object
  std::unordered_map<PyCodeObject*, BytecodeIndexToLine> code_bc_idx_map;
  code_bc_idx_map.emplace(func.code, BytecodeIndexToLine(func.code));

  std::stack<InlineStackState> worklist;
  std::unordered_set<BasicBlock*> enqueued;
  std::unordered_map<BeginInlinedFunction*, BeginInlinedFunction*> parents;

  // If we don't have a valid line table to optimize with, update after every
  // bytecode.
  const bool update_every_bc = func.code->co_linetable == nullptr ||
      PyBytes_Size(func.code->co_linetable) == 0;

  worklist.push({func.cfg.entry_block, nullptr});
  [[maybe_unused]] bool inited_once = false;
  size_t new_instrs = 0;
  while (!worklist.empty()) {
    auto cur = worklist.top();
    auto block = cur.block;
    auto parent = cur.parent;
    worklist.pop();

    int prev_emitted_lno_or_bc = INT_MAX;
    Instr* last_emitted = nullptr;
    for (Instr& instr : *block) {
      auto update_one = [&]() {
        auto add_update_prev_instr = [&](int line_no) {
          if (last_emitted != nullptr) {
            last_emitted->unlink();
            static_cast<UpdatePrevInstr*>(last_emitted)->setLineNo(line_no);
            last_emitted->copyBytecodeOffset(instr);
            last_emitted->insertBefore(instr);
          } else {
            last_emitted = UpdatePrevInstr::create(line_no, parent);
            last_emitted->copyBytecodeOffset(instr);
            last_emitted->insertBefore(instr);
            new_instrs += 1;
          }
        };
        if (update_every_bc) {
          int cur_bc_offs = instr.bytecodeOffset().value();
          if (cur_bc_offs != prev_emitted_lno_or_bc) {
            add_update_prev_instr(-1);
            prev_emitted_lno_or_bc = cur_bc_offs;
          }
        } else {
          auto& cur_bc_idx_to_line = code_bc_idx_map.at(
              parent == nullptr ? func.code : parent->code());
          int cur_line_no =
              cur_bc_idx_to_line.lineNoFor(instr.bytecodeOffset());
          if (cur_line_no != prev_emitted_lno_or_bc) {
            add_update_prev_instr(cur_line_no);
            prev_emitted_lno_or_bc = cur_line_no;
          }
        }
      };

      // Inlined functions have a single entry point and a single exit, so we
      // will encounter the exit by following the successor blocks from the
      // entry.
      if (instr.isBeginInlinedFunction()) {
        // We need to ensure we have emitted a line number update to the outer
        // function before going to the inlined function, otherwise the runtime
        // will see the outer function has having an incomplete frame and skip
        // it in stack traces.
        update_one();

        auto begin = static_cast<BeginInlinedFunction*>(&instr);
        auto code = begin->code();
        code_bc_idx_map.try_emplace(code, code);
        parents[begin] = parent;
        parent = begin;
        last_emitted = nullptr;
        prev_emitted_lno_or_bc = INT_MAX;
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
        inited_once = false;
#endif
      } else if (instr.isEndInlinedFunction()) {
        parent =
            parents[static_cast<EndInlinedFunction&>(instr).matchingBegin()];
        last_emitted = nullptr;
        prev_emitted_lno_or_bc = INT_MAX;
      }

#ifdef ENABLE_LIGHTWEIGHT_FRAMES
      // The first LoadEvalBreaker is emitted for the RESUME instruction which
      // indicates when we should update the line number from the instruction
      // - 1 to the first instruction to indicate that the frame is now
      // complete.
      if (!inited_once && instr.isLoadEvalBreaker()) {
        auto target_code = parent == nullptr ? func.code : parent->code();
        auto& cur_bc_idx_to_line = code_bc_idx_map.at(target_code);
        int line_no = cur_bc_idx_to_line.lineNoFor(
            BCIndex(target_code->_co_firsttraceable));
        Instr* update_instr = UpdatePrevInstr::create(line_no, parent);
        update_instr->setBytecodeOffset(
            BCIndex(target_code->_co_firsttraceable));
        update_instr->insertBefore(instr);
        last_emitted = update_instr;
        new_instrs += 1;

        inited_once = true;
      }
#else
      if (readsCurrentInstr(instr)) {
        update_one();
        last_emitted = nullptr;
      }
#endif
    }

    // Add the successors to be processed
    auto term = block->getTerminator();
    for (std::size_t i = 0, n = term->numEdges(); i < n; ++i) {
      BasicBlock* succ = term->successor(i);
      if (enqueued.insert(succ).second) {
        worklist.push({succ, parent});
      }
    }
  }

  return new_instrs > 0;
}

} // namespace cinderx::jit::hir
