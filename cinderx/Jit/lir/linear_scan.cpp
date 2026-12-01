// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/lir/linear_scan.h"

#include "cinderx/Common/log.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/codegen/tls.h"
#include "cinderx/Jit/hir/instr_effects.h"
#include "cinderx/Jit/lir/printer.h"
#include "cinderx/module_state.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <span>
#include <utility>

using namespace cinderx::jit::codegen;

#define TRACE(...) JIT_LOGIF(getConfig().log.debug_regalloc, __VA_ARGS__)

namespace cinderx::jit::lir {

namespace {

struct LiveRangeCompare {
  // Support searching by LIRLocation.
  using is_transparent = void;

  bool operator()(const LiveRange& lhs, LIRLocation rhs) const {
    return lhs.start < rhs;
  }

  bool operator()(LIRLocation lhs, const LiveRange& rhs) const {
    return lhs < rhs.start;
  }
};

void markDisallowedRegisters(
    std::span<LIRLocation> locs,
    PhyRegisterSet reserved_regs) {
  auto disallowed_registers = DISALLOWED_REGISTERS | reserved_regs;
  while (!disallowed_registers.empty()) {
    auto reg = disallowed_registers.getFirst();
    disallowed_registers.removeFirst();

    locs[reg.loc] = START_LOCATION;
  }
}

void sortAndDeduplicate(std::vector<LIRLocation>& locations) {
  std::sort(locations.begin(), locations.end());
  locations.erase(
      std::unique(locations.begin(), locations.end()), locations.end());
}

// Check if an operand should be replaced with a new one by the register
// allocator.
bool shouldReplaceOperand(const Operand& operand) {
  // Linked operands are always replaced with new Operand instances.
  return operand.isVreg() || operand.isLinked();
}

} // namespace

LiveRange::LiveRange(LIRLocation s, LIRLocation e) : start{s}, end{e} {
  JIT_CHECK(s < e, "Invalid live range: {}:{}", s, e);
}

bool LiveRange::isInRange(const LIRLocation& loc) const {
  return loc >= start && loc < end;
}

bool LiveRange::intersectsWith(const LiveRange& range) const {
  const LiveRange* a = this;
  const LiveRange* b = &range;

  if (b->start < a->start) {
    std::swap<const LiveRange*>(a, b);
  }

  return b->start < a->end;
}

LiveInterval::LiveInterval(const Operand* operand, RegAllocVRegId vreg_id)
    : operand_{operand},
      allocated_loc_{PhyLocation::REG_INVALID, operand->sizeInBits()},
      vreg_id_{vreg_id} {}

void LiveInterval::addRange(LiveRange range) {
  constexpr int kInitRangeSize = 8;
  if (ranges_.empty()) {
    ranges_.reserve(kInitRangeSize);
    ranges_.push_back(std::move(range));
    return;
  }

  auto& start = range.start;
  auto& end = range.end;

  auto iter = std::lower_bound(
      ranges_.begin(), ranges_.end(), start, LiveRangeCompare());

  // Can't use INVALID_LOCATION here, use a different value.
  constexpr int kRemovedRange = std::numeric_limits<int>::min();

  auto cur_iter = iter;
  // check if can merge with *cur_iter
  while (cur_iter != ranges_.end() && end >= cur_iter->start) {
    end = std::max(end, cur_iter->end);
    cur_iter->start = kRemovedRange;
    ++cur_iter;
  }
  // Ranges are only ever marked kRemovedRange by the loop above, so the O(n)
  // compaction below is only needed when that loop merged something. Skipping
  // it otherwise avoids a full scan on every addRange call, which is quadratic
  // for intervals built up one range at a time (e.g. caller-save registers).
  const bool merged_forward = cur_iter != iter;

  // check if we can merge with iter - 1
  bool merged = false;
  if (iter != ranges_.begin()) {
    auto prev_iter = std::prev(iter);
    if (start <= prev_iter->end) {
      prev_iter->end = std::max(end, prev_iter->end);
      merged = true;
    }
  }

  if (!merged) {
    if (iter != ranges_.end() && iter->start == kRemovedRange) {
      *iter = std::move(range);
    } else {
      ranges_.insert(iter, std::move(range));
    }
  }

  if (merged_forward) {
    std::erase_if(ranges_, [](const LiveRange& range) {
      return range.start == kRemovedRange;
    });
  }
}

void LiveInterval::appendFixedRange(LIRLocation start, LIRLocation end) {
  constexpr int kInitRangeSize = 8;
  if (ranges_.empty()) {
    ranges_.reserve(kInitRangeSize);
    // A sentinel range at the very beginning of the function so that fixed
    // intervals join the active/inactive sets before any other intervals.
    ranges_.emplace_back(-1, 0);
  }
  ranges_.emplace_back(start, end);
}

void LiveInterval::sortAndMergeRanges() {
  if (ranges_.size() < 2) {
    return;
  }
  std::ranges::sort(ranges_, {}, &LiveRange::start);
  size_t w = 0;
  for (size_t r = 1; r < ranges_.size(); ++r) {
    // Half-open ranges merge when the next one starts at or before this one
    // ends (overlap or adjacency).
    if (ranges_[r].start <= ranges_[w].end) {
      ranges_[w].end = std::max(ranges_[w].end, ranges_[r].end);
    } else {
      ranges_[++w] = ranges_[r];
    }
  }
  // LiveRange has no default constructor, so truncate with erase, not resize.
  ranges_.erase(ranges_.begin() + (w + 1), ranges_.end());
}

void LiveInterval::setFrom(LIRLocation loc) {
  if (ranges_.empty()) {
    return;
  }

  // We need to care about only the first (earliest in time) range here.
  // This is because the function is only used for setting the from point
  // of a range when a def of a vreg is encountered. The range should be
  // most recently inserted when uses of the same vreg were encountered, and
  // due to the fact that the basic blocks and the instructions are iterated
  // in reverse order, it should be always the first element.
  // For the case of loop, the above may not be always true, but it will be
  // handled separately.
  auto iter = ranges_.begin();

  if (loc >= iter->end) {
    ranges_.erase(iter);
  } else {
    iter->start = std::max(loc, iter->start);
  }
}

LIRLocation LiveInterval::startLocation() const {
  JIT_CHECK(
      !ranges_.empty(), "Cannot get start location for an empty interval.");
  return ranges_.begin()->start;
}

LIRLocation LiveInterval::endLocation() const {
  JIT_CHECK(!ranges_.empty(), "Cannot get end location for an empty interval.");
  return ranges_.rbegin()->end;
}

bool LiveInterval::covers(LIRLocation loc) const {
  const size_t n = ranges_.size();
  if (n == 0) {
    return false;
  }

  // Fast path: resume from the last examined range.  Valid only when it starts
  // at or before loc; otherwise the hint is stale/ahead and we fall back to a
  // binary search.  Either way we land on the last range whose start <= loc.
  size_t i = range_hint_;
  if (i < n && ranges_[i].start <= loc) {
    while (i + 1 < n && ranges_[i + 1].start <= loc) {
      ++i;
    }
  } else {
    auto iter = std::upper_bound(
        ranges_.begin(), ranges_.end(), loc, LiveRangeCompare());
    if (iter == ranges_.begin()) {
      range_hint_ = 0;
      return false;
    }
    i = static_cast<size_t>((iter - ranges_.begin()) - 1);
  }
  range_hint_ =
      i < std::numeric_limits<uint32_t>::max() ? static_cast<uint32_t>(i) : 0;
  return ranges_[i].end > loc;
}

bool LiveInterval::isEmpty() const {
  return ranges_.empty();
}

LIRLocation LiveInterval::intersectWith(const LiveRange& range) const {
  if (ranges_.empty()) {
    return INVALID_LOCATION;
  }

  auto iter = std::lower_bound(
      ranges_.begin(), ranges_.end(), range.start, LiveRangeCompare());

  // iter is the first candidate that starts at or after range.start. The
  // intersection could be with the previous candidate, so check that first.
  if (iter != ranges_.begin() && std::prev(iter)->intersectsWith(range)) {
    return range.start;
  }

  if (iter != ranges_.end() && iter->intersectsWith(range)) {
    return iter->start;
  }

  return INVALID_LOCATION;
}

LIRLocation LiveInterval::intersectWith(const LiveInterval& interval) const {
  const auto* a = this;
  const auto* b = &interval;

  if (a->ranges_.size() > b->ranges_.size()) {
    std::swap(a, b);
  }

  for (auto& range : a->ranges_) {
    auto loc = b->intersectWith(range);
    if (loc != INVALID_LOCATION) {
      return loc;
    }
  }

  return INVALID_LOCATION;
}

std::unique_ptr<LiveInterval> LiveInterval::splitAt(LIRLocation loc) {
  JIT_CHECK(!isFixed(), "Trying to split fixed interval {} at {}", *this, loc);

  if (loc <= startLocation() || loc >= endLocation()) {
    return nullptr;
  }

  auto new_interval = std::make_unique<LiveInterval>(operand_, vreg_id_);
  new_interval->allocated_loc_ = allocated_loc_;

  auto iter =
      std::lower_bound(ranges_.begin(), ranges_.end(), loc, LiveRangeCompare());

  --iter;

  // if loc is within the range pointed by iter
  if (loc < iter->end) {
    // need to split the current range
    new_interval->ranges_.emplace_back(loc, iter->end);
    iter->end = loc;
  }

  ++iter;

  new_interval->ranges_.insert(
      new_interval->ranges_.end(), iter, ranges_.end());
  ranges_.erase(iter, ranges_.end());

  return new_interval;
}

void LiveInterval::allocateTo(PhyLocation loc) {
  JIT_CHECK(
      allocated_loc_.bitSize == loc.bitSize,
      "Trying to change size of live interval: {} -> {}, with location {} -> "
      "{}, for operand {}",
      allocated_loc_.bitSize,
      loc.bitSize,
      allocated_loc_,
      loc,
      *operand_);
  allocated_loc_ = loc;
}

void LiveInterval::fixTo(PhyLocation loc) {
  allocateTo(loc);
  fixed_ = true;
}

bool LiveInterval::isAllocated() const {
  return allocated_loc_ != PhyLocation::REG_INVALID;
}

bool LiveInterval::isRegisterAllocated() const {
  return isAllocated() && allocated_loc_.isRegister();
}

bool LiveInterval::isFixed() const {
  return fixed_;
}

const Operand* LiveInterval::operand() const {
  return operand_;
}

RegAllocVRegId LiveInterval::vregId() const {
  return vreg_id_;
}

const std::vector<LiveRange>& LiveInterval::ranges() const {
  return ranges_;
}

PhyLocation LiveInterval::allocatedLoc() const {
  return allocated_loc_;
}

RegallocBlockState::RegallocBlockState(
    const BasicBlock* bb,
    LIRLocation start,
    Instruction* first_instr)
    : bb{bb}, start{start}, first_instr{first_instr} {}

LinearScanAllocator::LinearScanAllocator(
    Function* func,
    int reserved_stack_space,
    FrameBaseConfig frame_base)
    : func_{func},
      reserved_regs_{frame_base.reservedRegs()},
      fixed_intervals_(NUM_REGS),
      fixed_phy_uses_(NUM_REGS),
      initial_max_stack_slot_{-reserved_stack_space},
      max_stack_slot_{initial_max_stack_slot_} {}

void LinearScanAllocator::run() {
  TRACE("Starting register allocation");

  func_->sortBasicBlocks();

  calculateLiveIntervals();
  linearScan();
  rewriteLIR();
  resolveEdges();
}

codegen::PhyRegisterSet LinearScanAllocator::getChangedRegs() const {
  return changed_regs_;
}

int LinearScanAllocator::getFrameSize() const {
  return -max_stack_slot_;
}

const LinearScanAllocator::IntervalList& LinearScanAllocator::intervalList()
    const {
  return allocated_;
}

void LinearScanAllocator::initializeVRegs() {
  JIT_CHECK(
      vreg_ids_.empty() && vreg_intervals_.empty(),
      "Virtual registers already initialized");

  const size_t capacity = func_->getNumInstrs();
  vreg_ids_.reserve(capacity);
  vreg_intervals_.reserve(capacity);
  vreg_phy_uses_.reserve(capacity);
  vreg_last_uses_.reserve(capacity);
  vreg_global_last_uses_.reserve(capacity);
  vreg_stack_slots_.reserve(capacity);

  const auto add_vreg = [&](const Operand* operand) {
    if (operand == nullptr || !operand->isVreg()) {
      return;
    }

    const Operand* def = operand->getDefine();
    if (vreg_ids_.contains(def)) {
      return;
    }

    JIT_CHECK(
        vreg_intervals_.size() < kInvalidRegAllocVRegId,
        "Too many virtual registers");
    const RegAllocVRegId id =
        static_cast<RegAllocVRegId>(vreg_intervals_.size());
    vreg_ids_.emplace(def, id);
    vreg_intervals_.emplace_back(def, id);
    vreg_phy_uses_.emplace_back();
    vreg_last_uses_.emplace_back();
    vreg_global_last_uses_.emplace_back(INVALID_LOCATION);
    vreg_stack_slots_.emplace_back(PhyLocation::REG_INVALID);
  };

  for (BasicBlock* block : func_->basicBlocks()) {
    for (const auto& instr : block->instructions()) {
      add_vreg(instr->output());
    }
  }
}

RegAllocVRegId LinearScanAllocator::getVRegId(const Operand* operand) const {
  return vreg_ids_.at(operand->getDefine());
}

LiveInterval& LinearScanAllocator::getInterval(const Operand* operand) {
  return vreg_intervals_.at(getVRegId(operand));
}

LiveInterval& LinearScanAllocator::getFixedInterval(
    PhyLocation reg,
    const Operand* fixed_operand) {
  JIT_CHECK(reg.isRegister(), "Invalid fixed register {}", reg);
  auto& interval = fixed_intervals_.at(reg.loc);
  if (!interval.has_value()) {
    interval.emplace(fixed_operand);
  }
  return *interval;
}

void LinearScanAllocator::calculateLiveIntervals() {
  initializeVRegs();
  const auto& basic_blocks = func_->basicBlocks();

  // This table maps loop headers to all their loop ends.  A loop end is the
  // last basic block of a loop starting at the loop header.  The mapped value
  // is a vector of the LIRLocations of all the associated loop ends.
  UnorderedMap<const BasicBlock*, std::vector<int>> loop_ends;
  UnorderedSet<RegAllocVRegId> seen_outputs;

  int total_instrs = 0;
  for (auto& bb : basic_blocks) {
    total_instrs += bb->getNumInstrs();
  }
  int total_ids = total_instrs * 2 + basic_blocks.size();

  UnorderedSet<const BasicBlock*> visited_blocks;
  for (auto iter = basic_blocks.rbegin(); iter != basic_blocks.rend(); ++iter) {
    BasicBlock* bb = *iter;

    // bb_start_id and bb_end_id do not point to any instructions.

    // Basic block M
    // x   <- bb_start_id
    // x + 1  instr1
    // x + 2
    // x + 3  instr2
    // x + 4
    // ...
    // x + 2N - 1  instrN
    // x + 2N
    // basic block M + 1
    // x + 2N + 1   <- bb_end_id of bb M, bb_start_id of block M + 1
    constexpr int kIdsPerInstr = 2;
    LIRLocation bb_end_id = total_ids;
    auto bb_instrs = bb->getNumInstrs() * kIdsPerInstr;
    total_ids -= bb_instrs;
    total_ids--;
    LIRLocation bb_start_id = total_ids;

    auto state_iter =
        regalloc_blocks_
            .emplace(
                std::piecewise_construct,
                std::forward_as_tuple(bb),
                std::forward_as_tuple(bb, bb_start_id, bb->getFirstInstr()))
            .first;

    auto& successors = bb->successors();

    UnorderedSet<RegAllocVRegId> live;

    for (size_t outgoing_slot = 0; outgoing_slot < successors.size();
         ++outgoing_slot) {
      BasicBlock* succ = successors[outgoing_slot];
      // Each successor's livein is live.
      auto live_iter = regalloc_blocks_.find(succ);
      if (live_iter != regalloc_blocks_.end()) {
        auto& livein = live_iter->second.livein;
        live.insert(livein.begin(), livein.end());
      }

      // Each successor's phi inputs are live.
      const size_t incoming_slot =
          bb->outgoingEdge(outgoing_slot).incomingSlot();
      succ->foreachPhiInstr([&](const Instruction* instr) {
        live.insert(getVRegId(instr->phiInput(incoming_slot)));
      });
    }

    for (RegAllocVRegId id : live) {
      vreg_intervals_.at(id).addRange({bb_start_id, bb_end_id});
    }

    LIRLocation instr_loc = bb_end_id - kIdsPerInstr;
    auto& instrs = bb->instructions();
    for (auto instr_iter = instrs.rbegin(); instr_iter != instrs.rend();
         ++instr_iter, instr_loc -= kIdsPerInstr) {
      auto instr = instr_iter->get();
      auto instr_opcode = instr->opcode();
      if (instr_opcode == Opcode::kPhi) {
        // ignore phi instructions
        continue;
      }

      JIT_DCHECK(
          instr_opcode != Opcode::kLoadPair,
          "load pair can only be generated after register allocation");
      // output
      auto output_opnd = instr->output();
      if (output_opnd->isVreg()) {
        RegAllocVRegId output_id = getVRegId(output_opnd);
        if constexpr (kDebug) {
          auto inserted = seen_outputs.insert(output_id).second;
          JIT_CHECK(
              inserted,
              "LIR not in SSA form, output {} defined twice",
              *output_opnd);
        }
        vreg_intervals_.at(output_id).setFrom(instr_loc + 1);
        live.erase(output_id);

        if (instr->getOutputPhyRegUse()) {
          vreg_phy_uses_.at(output_id).push_back(instr_loc + 1);
        }
      }

      auto register_input = [&](const Operand* operand, bool reguse) {
        const Operand* def = operand->getDefine();
        RegAllocVRegId id = getVRegId(def);

        bool live_across = operand->instr()->inputsLiveAcross();
        int range_end = live_across ? instr_loc + kIdsPerInstr : instr_loc + 1;
        vreg_intervals_.at(id).addRange({bb_start_id, range_end});

        if (live.insert(id).second && operand->isLinked()) {
          vreg_last_uses_.at(id).emplace_back(operand, instr_loc);
        }
        if (reguse) {
          vreg_phy_uses_.at(id).push_back(instr_loc);
          if (live_across) {
            vreg_phy_uses_.at(id).push_back(instr_loc + 1);
          }
        }
      };

      auto visit_indirect = [&](const Operand* operand) {
        auto indirect = operand->getMemoryIndirect();
        auto base = indirect->getBaseRegOperand();
        if (base->isVreg()) {
          register_input(base, true);
        }

        auto index = indirect->getIndexRegOperand();
        if (index != nullptr && index->isVreg()) {
          register_input(index, true);
        }
      };

      // if output is a memory indirect, the base and index registers
      // should be considered as inputs.
      if (output_opnd->isInd()) {
        visit_indirect(output_opnd);
      }

      // Inputs are iterated in reverse so that when two operands reference
      // the same vreg, lastUse lands on the last operand by index. After
      // call rewriting splits operands into separate Move instructions, the
      // last operand becomes the chronologically last Move, which is the
      // correct one to carry lastUse for spill-deletion decisions.
      size_t num_inputs = instr->getNumInputs();
      for (size_t i = 0; i < num_inputs; ++i) {
        size_t idx = num_inputs - i - 1;
        const Operand* opnd = instr->getInput(idx);
        if (!opnd->isVreg() && !opnd->isInd()) {
          continue;
        }

        if (opnd->isInd()) {
          visit_indirect(opnd);
          continue;
        }

        register_input(opnd, instr->getInputPhyRegUse(idx));
      }

      if (instr_opcode == Opcode::kCall ||
          instr_opcode == Opcode::kCVarArgCall) {
        reserveRegistersForCall(*instr, instr_loc);
      }
      // kLoadThreadState needs caller-save reservation when the TLS offset is
      // unavailable, forcing a function call fallback.  When the TLS offset IS
      // known translateLoadThreadState may use the return register (rax/x0) as
      // an implicit scratch when the output is a stack slot, so we must always
      // reserve it.
      if (instr_opcode == Opcode::kLoadThreadState) {
        if (!codegen::canLoadThreadStateFromTls()) {
          reserveRegisters(instr_loc, CALLER_SAVE_REGS);
        } else {
          // TLS path still uses rax/x0 as scratch for stack outputs.
          reserveRegisters(instr_loc, PhyRegisterSet(RETURN_REGS[0]));
        }
      }

#if defined(CINDER_X86_64)
      if ((instr_opcode == Opcode::kMul) &&
          (instr->getInput(0)->dataType() == Operand::k8bit)) {
        // see rewriteByteMultiply
        reserveRegisters(instr_loc, PhyRegisterSet(RAX));
      } else if (
          instr_opcode == Opcode::kDiv || instr_opcode == Opcode::kDivUn) {
        PhyRegisterSet reserved(RAX);

        if (instr->getInput(1)->dataType() != Operand::k8bit) {
          reserved = reserved | RDX;
        }

        reserveRegisters(instr_loc, reserved);
      }
#endif

      if (isAnyYield(instr_opcode)) {
        reserveRegisters(instr_loc, INIT_REGISTERS);
      }

      // The deopt trampoline only spills the general-purpose registers, and
      // MemoryView::readRaw indexes that array with a live value's PhyLocation
      // (see Jit/deopt.h).  A live value left in a vector register would be
      // read from past the end of it, so force those into memory here.
      if (isDeoptExit(instr->opcode())) {
        reserveRegisters(instr_loc, ALL_VECD_REGISTERS);
      }

      if (instr_opcode == Opcode::kBind) {
        auto& interval = getInterval(instr->output());
        interval.allocateTo(instr->getInput(0)->getPhyRegister());
      }
    }
    // From the original paper:
    /*
       Phi functions are not processed during this iteration of operations,
       instead they are iterated separately. Because the live range of a phi
       function starts at the beginning of the block, it is not necessary to
       shorten the range for its output operand. The operand is only removed
       from the set of live registers. The input operands of the phi function
       are not handled here, because this is done independently when the
       different predecessors are processed. Thus, neither an input operand nor
       the output operand of a phi function is live at the beginning of the phi
       function's block.
    */
    bb->foreachPhiInstr(
        [&](const Instruction* phi) { live.erase(getVRegId(phi->output())); });

    auto loop_iter = loop_ends.find(bb);
    if (loop_iter != loop_ends.end()) {
      for (auto& loop_end_id : loop_iter->second) {
        for (RegAllocVRegId id : live) {
          LiveRange loop_range(bb_start_id, loop_end_id);
          vreg_intervals_.at(id).addRange(loop_range);
          // if the last use is in a loop, it is not a real last use
          auto& uses = vreg_last_uses_.at(id);
          std::erase_if(uses, [&](const auto& use) {
            return loop_range.isInRange(use.second);
          });
        }
      }
    }

    state_iter->second.livein = std::move(live);

    // record a loop end
    if (visited_blocks.insert(bb).second) {
      for (auto& succ : bb->successors()) {
        loop_ends[succ].push_back(bb_start_id + bb_instrs + 1);
      }
    }
  }

  for (auto& uses : vreg_phy_uses_) {
    sortAndDeduplicate(uses);
  }
  for (size_t reg = 0; reg < fixed_intervals_.size(); ++reg) {
    if (fixed_intervals_[reg].has_value()) {
      fixed_intervals_[reg]->sortAndMergeRanges();
      sortAndDeduplicate(fixed_phy_uses_[reg]);
    }
  }
}

void LinearScanAllocator::reserveRegistersForCall(
    const Instruction& instr,
    LIRLocation instr_loc) {
  if constexpr (kFreeThreadedBuild) {
    const hir::Instr* origin = instr.origin();
    if (origin != nullptr && hir::hasArbitraryExecution(*origin)) {
      // Free-threaded GC must be able to read every live value for active JIT
      // frames, so arbitrary-execution calls cannot keep values in registers
      // that the callee may clobber.
      reserveRegisters(instr_loc, INIT_REGISTERS);
      return;
    }
  }

  reserveRegisters(instr_loc, CALLER_SAVE_REGS);
}

void LinearScanAllocator::reserveRegisters(
    LIRLocation instr_loc,
    PhyRegisterSet phy_regs) {
  static const UnorderedStablePointerMap<PhyLocation, Operand> vregs = []() {
    UnorderedStablePointerMap<PhyLocation, Operand> result;
    PhyRegisterSet phy_regs = ALL_REGISTERS;
    while (!phy_regs.empty()) {
      PhyLocation phy_reg = phy_regs.getFirst();
      phy_regs.removeFirst();

      auto& inserted_operand = result.emplace(phy_reg, nullptr).first->second;
      inserted_operand.setPhyRegister(phy_reg);
      inserted_operand.setDataType(
          phy_reg.isFpRegister() ? DataType::kDouble : DataType::k64bit);
    }
    return result;
  }();

  while (!phy_regs.empty()) {
    PhyLocation reg = phy_regs.getFirst();
    phy_regs.removeFirst();

    const Operand* vreg = &(vregs.at(reg));
    LiveInterval& interval = getFixedInterval(reg, vreg);

    // Ranges are appended out of order here; they are finalized with
    // sortAndMergeRanges() at the end of calculateLiveIntervals().
    interval.appendFixedRange(instr_loc, instr_loc + 1);
    interval.fixTo(reg);

    fixed_phy_uses_.at(reg.loc).push_back(instr_loc);
  }
}

void LinearScanAllocator::linearScan() {
  auto queue_interval = [&](const LiveInterval& interval) {
    if (interval.isEmpty()) {
      return;
    }
    auto new_interval = std::make_unique<LiveInterval>(interval);

    if (interval.vregId() != kInvalidRegAllocVRegId) {
      vreg_global_last_uses_.at(interval.vregId()) =
          new_interval->endLocation();
    }

    // All the LiveInterval objects will end up in allocated_, so putting them
    // to allocated_ now even if they are currently not allocated.  All the
    // intervals are guaranteed to be allocated at the end of this function.
    TRACE("Queuing interval {} for allocation", *new_interval);
    allocated_.emplace_back(std::move(new_interval));
  };

  for (const LiveInterval& interval : vreg_intervals_) {
    queue_interval(interval);
  }
  for (const auto& interval : fixed_intervals_) {
    if (interval.has_value()) {
      queue_interval(*interval);
    }
  }

  UnorderedSet<LiveInterval*> active;
  UnorderedSet<LiveInterval*> inactive;

  struct LiveIntervalPtrEndLess {
    bool operator()(const LiveInterval* lhs, const LiveInterval* rhs) const {
      const auto& lhs_end = lhs->endLocation();
      const auto& rhs_end = rhs->endLocation();

      if (lhs_end == rhs_end) {
        return lhs->operand() < rhs->operand();
      }
      return lhs_end < rhs_end;
    }
  };

  OrderedSet<LiveInterval*, LiveIntervalPtrEndLess> stack_intervals;

  UnhandledQueue unhandled;
  for (auto& interval : allocated_) {
    unhandled.push(interval.get());
  }

  while (!unhandled.empty()) {
    auto current = unhandled.top();
    unhandled.pop();

    auto position = current->startLocation();

    // Return no longer needed stack slots to the allocator.
    for (LiveInterval* interval : stack_intervals) {
      RegAllocVRegId id = interval->vregId();
      if (vreg_global_last_uses_.at(id) < position) {
        freeStackSlot(interval);
      }
    }
    stack_intervals.clear();

    // Process active intervals, updating to inactive.
    for (auto iter = active.begin(); iter != active.end();) {
      auto interval = *iter;
      if (interval->endLocation() <= position) {
        iter = active.erase(iter);
      } else if (!interval->covers(position)) {
        inactive.insert(interval);
        iter = active.erase(iter);
      } else {
        ++iter;
      }
    }

    // Process inactive intervals, updating to active.
    for (auto iter = inactive.begin(); iter != inactive.end();) {
      auto interval = *iter;
      if (interval->endLocation() <= position) {
        iter = inactive.erase(iter);
      } else if (interval->covers(position)) {
        active.insert(interval);
        iter = inactive.erase(iter);
      } else {
        ++iter;
      }
    }

    if (!tryAllocateFreeReg(current, active, inactive, unhandled)) {
      allocateBlockedReg(current, active, inactive, unhandled);
    }

    if (current->isRegisterAllocated()) {
      // Fixed intervals are pure reservations that block allocation (e.g.
      // call-clobbered regs, FP exclusion at deopt exits, yields) — they
      // never hold values, so they must not mark registers as modified for
      // prologue/epilogue save/restore.
      if (!current->isFixed()) {
        changed_regs_.set(current->allocatedLoc());
      }
      active.insert(current);
    } else {
      stack_intervals.emplace(current);
    }
  }

  std::sort(
      allocated_.begin(),
      allocated_.end(),
      [](const auto& lhs, const auto& rhs) {
        return LiveIntervalPtrGreater{}(rhs.get(), lhs.get());
      });
}

bool LinearScanAllocator::tryAllocateFreeReg(
    LiveInterval* current,
    UnorderedSet<LiveInterval*>& active,
    UnorderedSet<LiveInterval*>& inactive,
    UnhandledQueue& unhandled) {
  if (current->isFixed()) {
    return true;
  }

  // XXX: Feel that we may not need to calculate freeUntilPos every time. Will
  // think about optimizations in the future.
  std::array<LIRLocation, NUM_REGS> freeUntilPos{};
  freeUntilPos.fill(MAX_LOCATION);

  bool is_fp = current->operand()->isFp();

  for (auto& interval : active) {
    if (interval->operand()->isFp() != is_fp) {
      continue;
    }

    freeUntilPos[interval->allocatedLoc().loc] = START_LOCATION;
  }

  for (auto& interval : inactive) {
    if (interval->operand()->isFp() != is_fp) {
      continue;
    }

    auto intersect = interval->intersectWith(*current);
    if (intersect != INVALID_LOCATION) {
      freeUntilPos[interval->allocatedLoc().loc] =
          std::min(freeUntilPos[interval->allocatedLoc().loc], intersect);
    }
  }

  markDisallowedRegisters(freeUntilPos, reserved_regs_);

  PhyLocation reg;
  LIRLocation regFreeUntil = START_LOCATION;

  // for preallocated intervals, try to honor the preallocated register.
  // the preallocated register is a soft constraint to the register
  // allocator. It will be satisfied with the best effort.
  if (current->isRegisterAllocated()) {
    PhyLocation allocated = current->allocatedLoc();
    JIT_CHECK(
        is_fp == allocated.isFpRegister(),
        "Operand is allocated to register {} of incorrect type",
        allocated);
    if (freeUntilPos[allocated.loc] != START_LOCATION) {
      reg = allocated;
      regFreeUntil = freeUntilPos[allocated.loc];
    }
  }

  // if not preallocated interval or cannot honor the preallocated register
  if (regFreeUntil == START_LOCATION) {
    auto start = std::next(freeUntilPos.begin(), is_fp ? VECD_REG_BASE : 0);
    auto end = std::prev(freeUntilPos.end(), is_fp ? 0 : NUM_VECD_REGS);

    auto max_iter = std::max_element(start, end);
    if (*max_iter == START_LOCATION) {
      return false;
    }
    regFreeUntil = *max_iter;
    size_t bit_size = current->operand()->sizeInBits();
    reg = PhyLocation(std::distance(freeUntilPos.begin(), max_iter), bit_size);
  }

  TRACE("Allocating free location {} to interval {}", reg, *current);
  current->allocateTo(reg);
  if (current->endLocation() > regFreeUntil) {
    splitAndSave(current, regFreeUntil, unhandled);
  }

  return true;
}

void LinearScanAllocator::allocateBlockedReg(
    LiveInterval* current,
    UnorderedSet<LiveInterval*>& active,
    UnorderedSet<LiveInterval*>& inactive,
    UnhandledQueue& unhandled) {
  std::vector<LIRLocation> nextUsePos(NUM_REGS, MAX_LOCATION);

  UnorderedMap<PhyLocation, LiveInterval*> reg_active_interval;
  UnorderedMap<PhyLocation, std::vector<LiveInterval*>> reg_inactive_intervals;

  bool is_fp = current->operand()->isFp();

  auto current_start = current->startLocation();
  for (auto& interval : active) {
    if (interval->operand()->isFp() != is_fp) {
      continue;
    }
    auto allocated_loc = interval->allocatedLoc().loc;
    nextUsePos[allocated_loc] = getUseAtOrAfter(interval, current_start);
    reg_active_interval.emplace(allocated_loc, interval);
  }
  for (auto& interval : inactive) {
    if (interval->operand()->isFp() != is_fp) {
      continue;
    }
    auto intersect = interval->intersectWith(*current);
    auto allocated_loc = interval->allocatedLoc().loc;
    if (intersect != INVALID_LOCATION) {
      nextUsePos[allocated_loc] = std::min(
          nextUsePos[allocated_loc], getUseAtOrAfter(interval, current_start));
    }

    reg_inactive_intervals[allocated_loc].push_back(interval);
  }

  markDisallowedRegisters(nextUsePos, reserved_regs_);

  auto start = std::next(nextUsePos.begin(), is_fp ? VECD_REG_BASE : 0);
  auto end = std::prev(nextUsePos.end(), is_fp ? 0 : VECD_REG_BASE);

  auto reg_iter = std::max_element(start, end);
  PhyLocation reg(
      std::distance(nextUsePos.begin(), reg_iter),
      current->operand()->sizeInBits());
  auto& reg_use = *reg_iter;

  auto first_current_use = getUseAtOrAfter(current, current_start);
  if (first_current_use >= reg_use) {
    auto stack_slot = getStackSlot(current);
    TRACE(
        "Allocating blocked location {} to interval {}", stack_slot, *current);
    current->allocateTo(stack_slot);

    // First_current_use can be MAX_LOCATION when the operand is in a loop and
    // there are no more uses after current_start.
    if (first_current_use < current->endLocation()) {
      splitAndSave(current, first_current_use, unhandled);
    }
  } else {
    TRACE("Allocating blocked location {} to interval {}", reg, *current);
    current->allocateTo(reg);

    auto act_iter = reg_active_interval.find(reg);
    JIT_CHECK(
        act_iter != reg_active_interval.end(),
        "Must have one active interval allocated to reg. Otherwise, this "
        "function wouldn't have been called.");
    auto act_interval = act_iter->second;

    if (current_start == act_interval->startLocation()) {
      active.erase(act_interval);
      unhandled.push(act_interval);
    } else {
      splitAndSave(act_interval, current_start, unhandled);
    }

    auto inact_iter = reg_inactive_intervals.find(reg);
    if (inact_iter != reg_inactive_intervals.end()) {
      for (auto& inact_interval : inact_iter->second) {
        // do not split fixed intervals here. if current and the fixed interval
        // overlap, it will be handled later.
        if (!inact_interval->isFixed()) {
          // since by definition current_start is in the lifetime hole of
          // inactive intervals, splitting at current_start is effectively
          // splitting at the end of the lifetime hole.
          splitAndSave(inact_interval, current_start, unhandled);
        } else {
          // check if current intersects with a fixed interval
          auto intersect = current->intersectWith(*inact_interval);
          if (intersect != INVALID_LOCATION) {
            splitAndSave(current, intersect, unhandled);
          }
        }
      }
    }
  }
}

LIRLocation LinearScanAllocator::getUseAtOrAfter(
    const LiveInterval* interval,
    LIRLocation loc) const {
  const std::vector<LIRLocation>& uses =
      interval->vregId() == kInvalidRegAllocVRegId
      ? fixed_phy_uses_.at(interval->allocatedLoc().loc)
      : vreg_phy_uses_.at(interval->vregId());
  auto iter = std::lower_bound(uses.begin(), uses.end(), loc);
  if (iter == uses.end()) {
    return MAX_LOCATION;
  }

  return *iter;
}

void LinearScanAllocator::splitAndSave(
    LiveInterval* interval,
    LIRLocation loc,
    UnhandledQueue& queue) {
  JIT_CHECK(
      interval->startLocation() < loc,
      "Invalid split point {} for interval {}",
      loc,
      *interval);
  auto new_interval = interval->splitAt(loc);
  JIT_CHECK(
      new_interval != nullptr,
      "Split point {} is not inside interval {}",
      loc,
      *interval);
  JIT_CHECK(
      new_interval->startLocation() < new_interval->endLocation(),
      "Invalid interval {}",
      *new_interval);

  TRACE("Split new interval {}", *new_interval);
  queue.push(new_interval.get());
  allocated_.emplace_back(std::move(new_interval));
}

PhyLocation LinearScanAllocator::getStackSlot(const LiveInterval* interval) {
  RegAllocVRegId id = interval->vregId();
  JIT_CHECK(id != kInvalidRegAllocVRegId, "Fixed interval cannot be spilled");
  PhyLocation& slot = vreg_stack_slots_.at(id);
  if (slot != PhyLocation::REG_INVALID) {
    return slot;
  }

  slot = newStackSlot(interval->operand());
  return slot;
}

PhyLocation LinearScanAllocator::newStackSlot(const Operand* operand) {
  PhyLocation slot;
  if (free_stack_slots_.empty()) {
    // Intentionally align all new stack slots to 8-bytes, regardless of the
    // operand's size.  Uses more stack space but avoids alignment issues.
    max_stack_slot_ -= kPointerSize;
    slot = PhyLocation{max_stack_slot_, operand->sizeInBits()};
    TRACE("Allocating new stack slot {} for operand {}", slot, *operand);
  } else {
    slot = free_stack_slots_.back();
    // Update slot to the correct size.
    slot.bitSize = operand->sizeInBits();
    free_stack_slots_.pop_back();
    TRACE("Reusing stack slot {} for operand {}", slot, *operand);
  }
  JIT_CHECK(
      slot.isMemory(),
      "Incorrectly allocated {} for stack-allocated operand {}",
      slot,
      *operand);
  return slot;
}

void LinearScanAllocator::freeStackSlot(const LiveInterval* interval) {
  RegAllocVRegId id = interval->vregId();
  const Operand* operand = interval->operand();
  PhyLocation& slot = vreg_stack_slots_.at(id);
  JIT_CHECK(
      slot != PhyLocation::REG_INVALID,
      "Operand {} doesn't seem to have been allocated a stack slot",
      *operand);

  JIT_CHECK(
      slot.isMemory(),
      "Have mapped a stack-allocated operand {} to register {}",
      *operand,
      slot);

  free_stack_slots_.push_back(slot);
  slot = PhyLocation::REG_INVALID;
}

void LinearScanAllocator::rewriteLIR() {
  IntervalMapping mapping;

  auto allocated_iter = allocated_.begin();

  UnorderedSet<const lir::Operand*> last_use_vregs;
  for (const auto& uses : vreg_last_uses_) {
    for (const auto& pair : uses) {
      last_use_vregs.emplace(pair.first);
    }
  }

  // Update mappings for before the entry block.
  while (allocated_iter != allocated_.end() &&
         (*allocated_iter)->startLocation() <= START_LOCATION) {
    auto& interval = *allocated_iter;
    if (interval->vregId() == kInvalidRegAllocVRegId) {
      ++allocated_iter;
      continue;
    }
    auto [_, inserted] = mapping.emplace(interval->vregId(), interval.get());
    JIT_CHECK(
        inserted,
        "Created duplicate mapping for operand {} in the entry block",
        *interval->operand());
    ++allocated_iter;
  }

  LIRLocation instr_loc = -1;
  for (BasicBlock* bb : func_->basicBlocks()) {
    ++instr_loc;
    TRACE("{} - Start basic block {}", instr_loc, bb->id());

    // Remove mappings that end at the last basic block.
    // Inter-basic block resolution will be done later separately.
    for (auto map_iter = mapping.begin(); map_iter != mapping.end();) {
      auto [id, interval] = *map_iter;
      JIT_CHECK(
          id == interval->vregId(),
          "Mapping is not consistent for {}",
          *interval);

      if (interval->endLocation() <= instr_loc) {
        TRACE(
            "Removing interval {} for operand {}",
            *interval,
            *interval->operand());
        map_iter = mapping.erase(map_iter);
      } else {
        ++map_iter;
      }
    }

    // handle the basic block id before instructions start
    while (allocated_iter != allocated_.end() &&
           (*allocated_iter)->startLocation() <= instr_loc) {
      auto& interval = *allocated_iter;
      rewriteLIRUpdateMapping(mapping, interval.get(), nullptr);
      ++allocated_iter;
    }

    auto& instrs = bb->instructions();
    bool process_input = false;
    for (auto instr_iter = instrs.begin(); instr_iter != instrs.end();) {
      ++instr_loc;
      process_input = !process_input;

      auto instr = instr_iter->get();
      TRACE("{} - {} - {}", instr_loc, process_input ? "in" : "out", *instr);

      CopyGraphWithOperand copies;
      // check for new allocated intervals and update register mappings
      while (allocated_iter != allocated_.end() &&
             (*allocated_iter)->startLocation() <= instr_loc) {
        auto& interval = *allocated_iter;
        rewriteLIRUpdateMapping(mapping, interval.get(), &copies);
        ++allocated_iter;
      }

      rewriteLIREmitCopies(bb, instr_iter, copies);

      if (process_input) {
        // phi node inputs have to be handled by its predecessor
        if (!instr->isPhi() && !instr->inputsLiveAcross()) {
          rewriteInstrInputs(instr, mapping, &last_use_vregs);

          if (instr->output()->isInd()) {
            rewriteInstrOutput(instr, mapping, &last_use_vregs);
          }
        }
      } else {
        // Output-position split copies execute before the instruction too.
        // Live-across inputs must use the mapping after those copies.
        if (instr->inputsLiveAcross()) {
          rewriteInstrInputs(instr, mapping, &last_use_vregs);
        }
        rewriteInstrOutput(instr, mapping, &last_use_vregs);

        if (instr->isNop()) {
          instr_iter = instrs.erase(instr_iter);
          continue;
        }

        TRACE("After rewrite: {}", *instr);
        ++instr_iter;
      }
    }

    // handle successors' phi nodes
    const auto& successors = bb->successors();
    for (size_t outgoing_slot = 0; outgoing_slot < successors.size();
         ++outgoing_slot) {
      BasicBlock* succ = successors[outgoing_slot];
      const size_t incoming_slot =
          bb->outgoingEdge(outgoing_slot).incomingSlot();
      succ->foreachPhiInstr([&](Instruction* phi) {
        auto replacement = rewriteInstrInput(
            phi,
            phi->phiInput(incoming_slot),
            mapping,
            nullptr /* last_use_vregs */);
        if (replacement != nullptr) {
          phi->setPhiInput(incoming_slot, std::move(replacement));
        }
      });
    }

    // record vreg-to-physical-location mapping at the end of each basic block,
    // which is needed for resolve edges.
    bb_vreg_end_mapping_.emplace(bb, mapping);
  }
}

void LinearScanAllocator::rewriteInstrOutput(
    Instruction* instr,
    const IntervalMapping& mapping,
    const UnorderedSet<const Operand*>* last_use_vregs) {
  auto output = instr->output();
  if (output->isInd()) {
    rewriteInstrOneIndirectOperand(
        output->getMemoryIndirect(), mapping, last_use_vregs);
    return;
  }

  if (!output->isVreg()) {
    return;
  }

  auto interval_iter = mapping.find(getVRegId(output));
  if (interval_iter != mapping.end()) {
    const LiveInterval* interval = interval_iter->second;
    output->setPhyRegOrStackSlot(interval->allocatedLoc());
    // Spilling the destination of a register copy turns it into a store.
    if (output->isStack() && instr->isMove()) {
      instr->setOpcode(Opcode::kStore);
    }
    return;
  }

  // if we cannot find an allocated interval for an output, it means that
  // the output is not used in the program, and therefore the instruction
  // can be removed.
  // Avoid removing call instructions that may have side effects.
  // TODO: Fix HIR generator to avoid generating unused output/variables.
  // Need a separate pass in HIR to handle the dead code more gracefully.
  if (instr->opcode() == Opcode::kCall ||
      instr->opcode() == Opcode::kCVarArgCall ||
      instr->opcode() == Opcode::kLoadThreadState) {
    output->setNone();
  } else {
    instr->setOpcode(Opcode::kNop);
  }
}

void LinearScanAllocator::rewriteInstrInputs(
    Instruction* instr,
    const IntervalMapping& mapping,
    const UnorderedSet<const Operand*>* last_use_vregs) {
  for (size_t i = 0; i < instr->getNumInputs(); i++) {
    rewriteInstrOneInput(instr, i, mapping, last_use_vregs);
  }
}

void LinearScanAllocator::rewriteInstrOneInput(
    Instruction* instr,
    size_t i,
    const IntervalMapping& mapping,
    const UnorderedSet<const Operand*>* last_use_vregs) {
  auto input = instr->getInput(i);

  auto replacement = rewriteInstrInput(instr, input, mapping, last_use_vregs);
  if (replacement != nullptr) {
    bool spilled = replacement->isStack();
    instr->setInput(i, std::move(replacement));

    // Spilling the source of a register copy turns it into a load.
    if (spilled && instr->isMove()) {
      instr->setOpcode(Opcode::kLoad);
    }
  }
}

std::unique_ptr<Operand> LinearScanAllocator::rewriteInstrInput(
    Instruction* instr,
    Operand* input,
    const IntervalMapping& mapping,
    const UnorderedSet<const Operand*>* last_use_vregs) {
  if (input->isInd()) {
    rewriteInstrOneIndirectOperand(
        input->getMemoryIndirect(), mapping, last_use_vregs);
    return nullptr;
  }

  if (!shouldReplaceOperand(*input) || input->isNone()) {
    return nullptr;
  }

  auto iter = mapping.find(getVRegId(input));
  if (iter == mapping.end()) {
    JIT_CHECK(
        !input->isVreg(),
        "Can't find allocation for operand {}, for instruction {}",
        *input,
        *instr);
    return nullptr;
  }

  auto phyreg = iter->second->allocatedLoc();
  auto new_input = std::make_unique<Operand>();
  new_input->setDataType(input->dataType());
  new_input->setPhyRegOrStackSlot(phyreg);

  if (last_use_vregs != nullptr && last_use_vregs->count(input)) {
    new_input->setLastUse();
  }

  return new_input;
}

void LinearScanAllocator::rewriteInstrOneIndirectOperand(
    MemoryIndirect* indirect,
    const IntervalMapping& mapping,
    const UnorderedSet<const Operand*>* last_use_vregs) {
  auto base = indirect->getBaseRegOperand();
  JIT_CHECK(base != nullptr, "MemoryIndirect has null base operand");
  PhyLocation base_phy_reg = shouldReplaceOperand(*base)
      ? mapping.at(getVRegId(base))->allocatedLoc()
      : PhyLocation(base->getPhyRegister());

  bool base_last_use = last_use_vregs != nullptr && base->isLinked() &&
      last_use_vregs->count(base);

  auto index = indirect->getIndexRegOperand();
  PhyLocation index_phy_reg = PhyLocation::REG_INVALID;
  bool index_last_use = false;
  if (index != nullptr) {
    index_phy_reg = shouldReplaceOperand(*index)
        ? mapping.at(getVRegId(index))->allocatedLoc()
        : PhyLocation(index->getPhyRegister());

    index_last_use = last_use_vregs != nullptr && index->isLinked() &&
        last_use_vregs->count(index);
  }
  indirect->setMemoryIndirect(
      base_phy_reg,
      index_phy_reg,
      indirect->getMultiplier(),
      indirect->getOffset(),
      indirect->dataType());

  if (base_last_use) {
    indirect->getBaseRegOperand()->setLastUse();
  }

  if (index_last_use) {
    indirect->getIndexRegOperand()->setLastUse();
  }
}

void LinearScanAllocator::rewriteLIRUpdateMapping(
    IntervalMapping& mapping,
    LiveInterval* interval,
    CopyGraphWithOperand* copies) {
  if (interval->vregId() == kInvalidRegAllocVRegId) {
    return;
  }
  auto operand = interval->operand();
  auto [mapping_iter, inserted] = mapping.emplace(interval->vregId(), interval);
  if (inserted) {
    TRACE("Adding interval {} for operand {}", *interval, *operand);
    return;
  }

  if (copies != nullptr) {
    auto from = mapping_iter->second->allocatedLoc();
    auto to = interval->allocatedLoc();
    if (from != to) {
      auto data_type = operand->dataType();
      TRACE("Adding copy {} -> {} with data type {}", from, to, data_type);
      copies->addEdge(from.loc, to.loc, data_type);
    }
  }

  TRACE("Updating interval {} for operand {}", *interval, *operand);
  mapping_iter->second = interval;
}

void LinearScanAllocator::resolveEdges() {
  // collect intervals that are live at beginning of a basic block
  UnorderedMap<BasicBlock*, std::vector<LiveInterval*>> bb_interval_map;
  auto& blocks = func_->basicBlocks();

  for (auto& interval : allocated_) {
    if (interval->vregId() == kInvalidRegAllocVRegId) {
      continue;
    }
    auto start = interval->startLocation();
    auto end = interval->endLocation();

    // find the first basic block starting after the interval start
    auto iter = std::lower_bound(
        blocks.begin(),
        blocks.end(),
        start,
        [this](const auto& block, const auto start) -> bool {
          BasicBlock* bb = block;
          auto block_start = regalloc_blocks_.at(bb).start;
          return block_start < start;
        });

    for (; iter != blocks.end(); ++iter) {
      BasicBlock* block = *iter;
      auto block_start = regalloc_blocks_.at(block).start;
      // if the block starts after the interval, no need to check further.
      if (block_start >= end) {
        break;
      }

      // still need to call covers() due to liveness holes
      if (interval->covers(block_start)) {
        bb_interval_map[block].push_back(interval.get());
      }
    }
  }

  for (size_t block_index = 0; block_index < blocks.size(); block_index++) {
    auto basic_block = blocks.at(block_index);
    auto& successors = basic_block->successors();
    if (successors.empty()) {
      continue;
    }

    auto next_block_index = block_index + 1;
    auto next_basic_block = next_block_index == blocks.size()
        ? nullptr
        : blocks.at(next_block_index);

    auto& instrs = basic_block->instructions();
    bool empty = instrs.empty();
    auto last_instr_iter = empty ? instrs.end() : std::prev(instrs.end());
    auto last_instr = empty ? nullptr : last_instr_iter->get();

    std::optional<Opcode> last_instr_opcode = last_instr != nullptr
        ? std::make_optional(last_instr->opcode())
        : std::nullopt;

    // Yield blocks (ending with BranchToYieldExit) have two successors:
    // the exit epilogue and the resume block. The resume successor is a
    // "phantom" edge for liveness propagation only — register state is
    // restored from spills by ResumeGenYield, not carried across the edge.
    // Treat yield blocks as unconditional for edge resolution purposes.
    bool is_yield_with_resume =
        last_instr_opcode == Opcode::kBranchToYieldExit &&
        successors.size() == 2;

    // for unconditional branch (or yield block with phantom resume edge)
    if (successors.size() == 1 || is_yield_with_resume) {
      auto succ = successors.front();
      auto copies = resolveEdgesGenCopies(
          basic_block,
          succ,
          basic_block->outgoingEdge(0).incomingSlot(),
          bb_interval_map[succ]);

      bool is_cfg_branch = last_instr_opcode == Opcode::kBranch &&
          last_instr->getNumInputs() == 0;
      // CFG-only branches and exit pseudo-terminators are removed after edge
      // resolution; postalloc inserts a real branch when one is needed.
      bool is_pseudo_terminator = is_cfg_branch ||
          last_instr_opcode == Opcode::kReturn ||
          last_instr_opcode == Opcode::kBranchToYieldExit;

      // Label-targeted branches are inserted by postalloc, so they should
      // not exist yet. Indirect branches (MemoryIndirect operand) and
      // direct-address branches (Imm operand) are created in the generator
      // and are expected here.
      JIT_CHECK(
          last_instr_opcode != Opcode::kBranch || is_cfg_branch ||
              (last_instr->getNumInputs() > 0 &&
               (last_instr->getInput(0)->isInd() ||
                last_instr->getInput(0)->isImm() ||
                last_instr->getInput(0)->isReg())),
          "Unconditional branch to label should not have been generated yet: "
          "{}",
          *last_instr);

      rewriteLIREmitCopies(
          basic_block, basic_block->instructions().end(), *copies);

      if (is_pseudo_terminator) {
        basic_block->removeInstr(last_instr_iter);
      }

      // Remove the phantom resume successor now that regalloc is done.
      // It was only needed for liveness propagation during regalloc.
      if (is_yield_with_resume) {
        basic_block->popSuccessor();
      }

      continue;
    }

    // for conditional branch
    // generate new trampoline basic blocks
    auto true_bb = successors.front();
    auto false_bb = successors.back();

    auto true_bb_copies = resolveEdgesGenCopies(
        basic_block,
        true_bb,
        basic_block->outgoingEdge(0).incomingSlot(),
        bb_interval_map[true_bb]);
    auto false_bb_copies = resolveEdgesGenCopies(
        basic_block,
        false_bb,
        basic_block->outgoingEdge(successors.size() - 1).incomingSlot(),
        bb_interval_map[false_bb]);

    resolveEdgesInsertBasicBlocks(
        basic_block,
        next_basic_block,
        true_bb,
        false_bb,
        std::move(true_bb_copies),
        std::move(false_bb_copies));

    while (blocks.at(block_index) != next_basic_block) {
      block_index++;
    }
    block_index--;
  }
}

std::unique_ptr<LinearScanAllocator::CopyGraphWithOperand>
LinearScanAllocator::resolveEdgesGenCopies(
    const BasicBlock* basicblock,
    const BasicBlock* successor,
    size_t incoming_slot,
    std::vector<LiveInterval*>& intervals) {
  auto copies = std::make_unique<CopyGraphWithOperand>();
  auto& end_mapping = bb_vreg_end_mapping_[basicblock];
  auto& succ_regalloc_block = regalloc_blocks_.at(successor);
  for (auto interval : intervals) {
    // Check if the interval starts from the beginning of the successor
    // there are two cases where interval_starts_from_beginning can be true:
    //
    // 1. The interval associates with a vreg defined by a phi instruction.
    //
    // 2. The basic block has no phi instruction, and the vreg is defined by the
    //    first instruction.
    bool interval_starts_from_beginning =
        interval->startLocation() == succ_regalloc_block.start;

    // Phi will be set if case 1.
    const Instruction* phi = nullptr;
    if (interval_starts_from_beginning) {
      // In future optimizations, we can consider a way of looking up a phi by
      // vreg instead of linear scan.
      successor->foreachPhiInstr([&](const Instruction* instr) {
        if (instr->output()->getPhyRegOrStackSlot() ==
            interval->allocatedLoc()) {
          phi = instr;
        }
      });
    }

    PhyLocation from = 0;
    PhyLocation to = 0;
    DataType data_type;

    if (phi != nullptr) {
      auto operand = phi->phiInput(incoming_slot);
      from = operand->getPhyRegOrStackSlot();
      to = phi->output()->getPhyRegOrStackSlot();
      data_type = operand->dataType();
    } else if (interval_starts_from_beginning) {
      // If not Phi, we need to check the original first instruction.  Please
      // note here, we cannot get the original first instruction with
      // successor->getFirstInstr(), because the successor block may already
      // been rewritten, and the first instruction may not be the original
      // first instruction any more.
      auto succ_first_instr = succ_regalloc_block.first_instr;

      // Even though LIR is in SSA, when the successor is a loop head, the
      // first instruction could be a define of the same vreg.  In that case,
      // we don't need to generate move instructions.
      if (succ_first_instr->output() == interval->operand()) {
        continue;
      }

      auto from_iter = end_mapping.find(interval->vregId());
      if (from_iter == end_mapping.end()) {
        continue;
      }
      const LiveInterval* from_interval = from_iter->second;
      from = from_interval->allocatedLoc();
      to = interval->allocatedLoc();
      data_type = from_interval->operand()->dataType();
    } else {
      const LiveInterval* from_interval = end_mapping.at(interval->vregId());
      from = from_interval->allocatedLoc();
      to = interval->allocatedLoc();
      data_type = from_interval->operand()->dataType();
    }

    if (from != to) {
      TRACE(
          "Adding copy {} -> {} with data type {} for block edge {} -> {}",
          from,
          to,
          data_type,
          basicblock->id(),
          successor->id());
      copies->addEdge(from.loc, to.loc, data_type);
    }
  }

  return copies;
}

void LinearScanAllocator::rewriteLIREmitCopies(
    BasicBlock* block,
    instr_iter_t instr_iter,
    CopyGraphWithOperand& copies) {
  for (auto op : copies.process()) {
    PhyLocation from = op.from;
    PhyLocation to = op.to;
    [[maybe_unused]] auto orig_opnd_size = op.type;

    // All push and pop operations have to be 8-bytes in size as that's the size
    // of all stack slots.
    switch (op.kind) {
      case CopyGraph::Op::Kind::kCopy: {
        if (to == CopyGraph::kTempLoc) {
          auto instr = block->allocateInstrBefore(instr_iter, Opcode::kPush);
          instr->allocatePhyRegOrStackInput(from)->setDataType(
              DataType::k64bit);
        } else if (from == CopyGraph::kTempLoc) {
          auto instr = block->allocateInstrBefore(instr_iter, Opcode::kPop);
          instr->output()->setPhyRegOrStackSlot(to);
          instr->output()->setDataType(DataType::k64bit);
        } else if (to.isRegister() || from.isRegister()) {
#if defined(CINDER_AARCH64)
          // ARM64: always use 64-bit moves for edge-resolution copies
          // involving GP registers.  During a register swap (cycle in the
          // copy graph), two different virtual registers share the same
          // physical register.  If one vreg is k32bit and the other is
          // kObject/k64bit, using the k32bit width truncates the 64-bit
          // value, zeroing the upper 32 bits.  A 64-bit move is always safe
          // because ARM64 W-register operations zero-extend into X, so the
          // upper half is already zero for true 32-bit values.
          // FP registers must keep kDouble — using k64bit would route
          // through getGp() instead of getVecD() and abort.
          auto copy_dt = (from.isFpRegister() || to.isFpRegister())
              ? orig_opnd_size
              : DataType::k64bit;
#else
          auto copy_dt = orig_opnd_size;
#endif
          Opcode opcode;
          if (from.isRegister() && to.isRegister()) {
            opcode = Opcode::kMove;
          } else if (from.isRegister()) {
            opcode = Opcode::kStore;
          } else {
            opcode = Opcode::kLoad;
          }
          auto instr = block->allocateInstrBefore(instr_iter, opcode);
          instr->allocatePhyRegOrStackInput(from)->setDataType(copy_dt);
          instr->output()->setPhyRegOrStackSlot(to);
          instr->output()->setDataType(copy_dt);
        } else {
#if defined(CINDER_AARCH64)
          // ARM64: avoid push+pop for stack-to-stack copies. Use scratch x13
          // (excluded from register allocation via DISALLOWED_REGISTERS) to
          // mediate the copy directly, saving 2 instructions and 16 bytes of
          // temporary stack space per copy.
          auto load = block->allocateInstrBefore(instr_iter, Opcode::kLoad);
          load->allocatePhyRegOrStackInput(from)->setDataType(DataType::k64bit);
          load->output()->setPhyRegister(arch::reg_scratch_1_loc);
          load->output()->setDataType(DataType::k64bit);

          auto store = block->allocateInstrBefore(instr_iter, Opcode::kStore);
          store->allocatePhyRegOrStackInput(arch::reg_scratch_1_loc)
              ->setDataType(DataType::k64bit);
          store->output()->setPhyRegOrStackSlot(to);
          store->output()->setDataType(DataType::k64bit);
#else
          auto push = block->allocateInstrBefore(instr_iter, Opcode::kPush);
          push->allocatePhyRegOrStackInput(from)->setDataType(DataType::k64bit);

          auto pop = block->allocateInstrBefore(instr_iter, Opcode::kPop);
          pop->output()->setPhyRegOrStackSlot(to);
          pop->output()->setDataType(DataType::k64bit);
#endif
        }
        break;
      }
      case CopyGraph::Op::Kind::kExchange: {
        JIT_CHECK(
            from.isRegister() && to.isRegister(),
            "Can only exchange registers, got {} and {}",
            from,
            to);
        auto instr = block->allocateInstrBefore(instr_iter, Opcode::kExchange);
        // Either exchanged value may be wider than orig_opnd_size.
        // FP operands keep their register-class tag.
        auto xchg_dt = (from.isFpRegister() || to.isFpRegister())
            ? orig_opnd_size
            : DataType::k64bit;
        instr->allocatePhyRegisterInput(from)->setDataType(xchg_dt);
        instr->output()->setPhyRegOrStackSlot(to);
        instr->output()->setDataType(xchg_dt);
        break;
      }
    }
  }
}

// In the future, we should move basic block ordering to a separate pass.
void LinearScanAllocator::resolveEdgesInsertBasicBlocks(
    BasicBlock* basic_block,
    BasicBlock* next_basic_block,
    BasicBlock* true_bb,
    BasicBlock* false_bb,
    std::unique_ptr<CopyGraphWithOperand> true_copies,
    std::unique_ptr<CopyGraphWithOperand> false_copies) {
  // convert {true_need_copy, false_need_copy, next_true, next_false}
  // => {bb1_is_true_bb, gen_new_bb1, gen_new_bb2}
  static constexpr std::array<std::tuple<bool, bool, bool>, 16> truth_table{
      {{0, 1, 0},
       {0, 0, 0},
       {1, 0, 0},
       {0, 0, 0},
       {0, 1, 0},
       {0, 1, 0},
       {0, 1, 0},
       {0, 1, 0},
       {1, 1, 0},
       {1, 1, 0},
       {1, 1, 0},
       {1, 1, 0},
       {1, 1, 1},
       {1, 1, 1},
       {0, 1, 1},
       {1, 1, 1}}};

  bool next_true = next_basic_block == true_bb;
  bool next_false = next_basic_block == false_bb;
  bool true_need_copy = !true_copies->isEmpty();
  bool false_need_copy = !false_copies->isEmpty();

  size_t index = (true_need_copy << 3) | (false_need_copy << 2) |
      (next_true << 1) | next_false;
  const auto& result = truth_table[index];
  bool bb1_true = std::get<0>(result);
  BasicBlock* bb1 = bb1_true ? true_bb : false_bb;
  BasicBlock* bb2 = bb1_true ? false_bb : true_bb;
  bool gen_new_bb1 = std::get<1>(result);
  bool gen_new_bb2 = std::get<2>(result);

  BasicBlock* new_bb1 = nullptr;
  BasicBlock* new_bb2 = nullptr;
  const size_t true_incoming_slot = basic_block->outgoingEdge(0).incomingSlot();
  const size_t false_incoming_slot =
      basic_block->outgoingEdge(basic_block->successors().size() - 1)
          .incomingSlot();

  if (gen_new_bb2) {
    new_bb2 = basic_block->insertBasicBlockBetween(
        bb2, bb1_true ? false_incoming_slot : true_incoming_slot);
  }

  if (gen_new_bb1) {
    new_bb1 = basic_block->insertBasicBlockBetween(
        bb1, bb1_true ? true_incoming_slot : false_incoming_slot);
  }

  // emit copies if necessary
  auto emit_copies = [&](BasicBlock* new_bb, CopyGraphWithOperand& copies) {
    if (!new_bb) {
      return;
    }

    rewriteLIREmitCopies(new_bb, new_bb->instructions().end(), copies);
  };

  emit_copies(new_bb1, *(bb1_true ? true_copies : false_copies));
  emit_copies(new_bb2, *(bb1_true ? false_copies : true_copies));
}

std::ostream& operator<<(std::ostream& out, const LiveRange& rhs) {
  out << "[" << rhs.start << ", " << rhs.end << ")";
  return out;
}

std::ostream& operator<<(std::ostream& out, const LiveInterval& rhs) {
  auto loc = rhs.allocatedLoc();
  if (loc != PhyLocation::REG_INVALID) {
    out << "->";
    if (loc.isRegister()) {
      out << "R" << static_cast<int>(loc.loc);
    } else {
      out << "[RBP - " << -loc.loc << "]";
    }
    out << ": ";
  }

  auto sep = "";
  for (auto& range : rhs.ranges()) {
    out << sep << range;
    sep = ", ";
  }
  return out;
}

} // namespace cinderx::jit::lir
