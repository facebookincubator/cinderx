// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Common/util.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/hir/function.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/lir/function.h"
#include "cinderx/Jit/lir/linear_scan.h"
#include "cinderx/Jit/lir/operand.h"
#include "cinderx/Jit/lir/postalloc.h"
#include "cinderx/Jit/lir/printer.h"
#include "cinderx/Jit/lir/spill_alloc.h"
#include "cinderx/RuntimeTests/lir_query.h"

#include <fmt/ostream.h>

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <map>
#include <optional>
#include <vector>

using namespace cinderx::jit;

namespace cinderx::jit::lir {
class LinearScanAllocatorTest : public ::testing::Test {
 public:
  static BasicBlock* buildCriticalEdgePhiLIR(Function& function) {
    BasicBlock* entry = function.allocateBasicBlock();
    BasicBlock* fallthrough = function.allocateBasicBlock();
    BasicBlock* phi_block = function.allocateBasicBlock();
    BasicBlock* epilogue = function.allocateBasicBlock();
    entry->addSuccessor(fallthrough);
    IncomingEdge entry_edge = entry->addSuccessor(phi_block);
    IncomingEdge fallthrough_edge = fallthrough->addSuccessor(phi_block);
    phi_block->addSuccessor(epilogue);

    Instruction* entry_value =
        entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{10});
    Instruction* condition =
        entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{1});
    entry->allocateInstr(
        Opcode::kCondBranch,
        nullptr,
        VReg{condition},
        Lbl{fallthrough},
        Lbl{phi_block});
    Instruction* fallthrough_value =
        fallthrough->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{20});
    Instruction* phi =
        phi_block->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
    phi->addPhiInput(fallthrough_edge, fallthrough_value);
    phi->addPhiInput(entry_edge, entry_value);
    phi_block->allocateInstr(Opcode::kReturn, nullptr, VReg{phi});
    return phi_block;
  }

  static bool LiveIntervalPtrLess(
      const LiveInterval* lhs,
      const LiveInterval* rhs) {
    if (lhs->operand() == rhs->operand()) {
      return lhs->startLocation() < rhs->startLocation();
    }
    return lhs->operand() < rhs->operand();
  }

  void runAllocator(Function* func) {
    LinearScanAllocator allocator{func};
    allocator.run();
  }

  codegen::PhyRegisterSet fixedRegisterIntervals(
      const std::vector<std::optional<LiveInterval>>& intervals) {
    codegen::PhyRegisterSet result;
    for (const auto& interval : intervals) {
      if (interval.has_value() && interval->isFixed() &&
          interval->isRegisterAllocated()) {
        result.set(interval->allocatedLoc());
      }
    }
    return result;
  }
};

TEST_F(LinearScanAllocatorTest, ExchangePreservesBothValueWidths) {
  struct ExchangeCase {
    int first_reg;
    DataType first_type;
    DataType second_type;
    bool is_fp;
  };
  const ExchangeCase cases[] = {
      {0, DataType::k32bit, DataType::kObject, false},
      {0, DataType::kObject, DataType::k32bit, false},
      {codegen::VECD_REG_BASE, DataType::kDouble, DataType::kDouble, true},
  };

  for (const ExchangeCase& test_case : cases) {
    SCOPED_TRACE(
        ::testing::Message()
        << test_case.first_type << " <-> " << test_case.second_type);
    Function func;
    BasicBlock* block = func.allocateBasicBlock();
    LinearScanAllocator allocator{&func};
    LinearScanAllocator::CopyGraphWithOperand copies;
    copies.addEdge(
        test_case.first_reg, test_case.first_reg + 1, test_case.first_type);
    copies.addEdge(
        test_case.first_reg + 1, test_case.first_reg, test_case.second_type);
    allocator.rewriteLIREmitCopies(block, block->instructions().end(), copies);

    ASSERT_EQ(block->getNumInstrs(), 1);
    Instruction* exchange = block->getFirstInstr();
    ASSERT_EQ(exchange->opcode(), Opcode::kExchange);
    size_t required_bits =
        std::max(bitSize(test_case.first_type), bitSize(test_case.second_type));
    EXPECT_GE(exchange->getInput(0)->sizeInBits(), required_bits);
    EXPECT_GE(exchange->output()->sizeInBits(), required_bits);
    EXPECT_EQ(exchange->getInput(0)->isFp(), test_case.is_fp);
    EXPECT_EQ(exchange->output()->isFp(), test_case.is_fp);
  }
}

TEST_F(LinearScanAllocatorTest, IntervalIntersectWithRange) {
  Operand operand;

  LiveInterval i1{&operand};
  i1.addRange(LiveRange{10, 30});
  i1.addRange(LiveRange{40, 60});

  EXPECT_EQ(i1.intersectWith(LiveRange{0, 10}), INVALID_LOCATION);
  EXPECT_EQ(i1.intersectWith(LiveRange{10, 11}), 10);
  EXPECT_EQ(i1.intersectWith(LiveRange{20, 50}), 20);
  EXPECT_EQ(i1.intersectWith(LiveRange{35, 45}), 40);
  EXPECT_EQ(i1.intersectWith(LiveRange{40, 50}), 40);
  EXPECT_EQ(i1.intersectWith(LiveRange{50, 70}), 50);
  EXPECT_EQ(i1.intersectWith(LiveRange{60, 65}), INVALID_LOCATION);
}

TEST_F(LinearScanAllocatorTest, IntervalIntersectWithInterval) {
  Operand operand1;
  Operand operand2;

  LiveInterval i1{&operand1};
  LiveInterval i2{&operand2};

  EXPECT_EQ(i1.intersectWith(i2), INVALID_LOCATION);
  EXPECT_EQ(i2.intersectWith(i1), INVALID_LOCATION);

  i1.addRange(LiveRange{20, 50});
  i2.addRange(LiveRange{10, 30});
  i2.addRange(LiveRange{40, 60});
  EXPECT_EQ(i1.intersectWith(i2), 20);
  EXPECT_EQ(i2.intersectWith(i1), 20);

  // Make sure the results are unchanged if i1 has more ranges than i2.
  i1.addRange(LiveRange{100, 200});
  i1.addRange(LiveRange{300, 400});
  EXPECT_EQ(i1.intersectWith(i2), 20);
  EXPECT_EQ(i2.intersectWith(i1), 20);
}

TEST_F(LinearScanAllocatorTest, RegAllocationNoSpill) {
  Function lir_func;
  BasicBlock* entry = lir_func.allocateBasicBlock();
  BasicBlock* branch = lir_func.allocateBasicBlock();
  BasicBlock* left = lir_func.allocateBasicBlock();
  BasicBlock* right = lir_func.allocateBasicBlock();
  BasicBlock* join = lir_func.allocateBasicBlock();
  BasicBlock* epilogue = lir_func.allocateBasicBlock();
  entry->addSuccessor(branch);
  branch->addSuccessor(left);
  branch->addSuccessor(right);
  IncomingEdge left_edge = left->addSuccessor(join);
  IncomingEdge right_edge = right->addSuccessor(join);
  join->addSuccessor(epilogue);

  Instruction* initial =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{0});
  entry->allocateInstr(Opcode::kBranch, nullptr, Lbl{branch});
  Instruction* condition = branch->allocateInstr(
      Opcode::kAdd, nullptr, OutVReg{}, VReg{initial}, Imm{8});
  branch->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{condition}, Lbl{left}, Lbl{right});
  Instruction* left_value = left->allocateInstr(
      Opcode::kAdd, nullptr, OutVReg{}, VReg{initial}, Imm{8});
  left->allocateInstr(Opcode::kBranch, nullptr, Lbl{join});
  Instruction* right_value = right->allocateInstr(
      Opcode::kAdd, nullptr, OutVReg{}, VReg{initial}, Imm{16});
  right->allocateInstr(Opcode::kBranch, nullptr, Lbl{join});
  Instruction* phi = join->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  phi->addPhiInput(left_edge, left_value);
  phi->addPhiInput(right_edge, right_value);
  join->allocateInstr(Opcode::kReturn, nullptr, VReg{phi});

  struct ExpectedInterval {
    const char* name;
    const Operand* operand;
    std::initializer_list<LiveRange> ranges;
    std::initializer_list<LIRLocation> uses;
    int32_t register_index;
  };
  const ExpectedInterval expected_intervals[] = {
      {"initial", initial->output(), {{2, 12}, {15, 17}}, {2, 6, 11, 16}, 0},
      {"condition", condition->output(), {{7, 9}}, {7, 8}, 1},
      {"left_value", left_value->output(), {{12, 15}}, {12}, 0},
      {"right_value", right_value->output(), {{17, 20}}, {17}, 0},
      {"phi", phi->output(), {{20, 24}}, {}, 0},
  };

  LinearScanAllocator lsallocator(&lir_func);
  lsallocator.calculateLiveIntervals();
  ASSERT_EQ(lsallocator.vreg_intervals_.size(), std::size(expected_intervals));
  for (const ExpectedInterval& expected : expected_intervals) {
    SCOPED_TRACE(expected.name);
    const LiveInterval& interval = lsallocator.getInterval(expected.operand);
    const auto& ranges = interval.ranges();
    ASSERT_EQ(ranges.size(), expected.ranges.size());
    size_t range_index = 0;
    for (const LiveRange& range : expected.ranges) {
      EXPECT_EQ(ranges[range_index].start, range.start);
      EXPECT_EQ(ranges[range_index].end, range.end);
      ++range_index;
    }

    const auto& uses = lsallocator.vreg_phy_uses_.at(interval.vregId());
    ASSERT_EQ(uses.size(), expected.uses.size());
    size_t use_index = 0;
    for (LIRLocation use : expected.uses) {
      EXPECT_EQ(uses[use_index++], use);
    }
  }

  lsallocator.linearScan();

  EXPECT_EQ(lsallocator.getFrameSize(), 0);
  const auto& allocations = lsallocator.intervalList();
  ASSERT_EQ(allocations.size(), std::size(expected_intervals));
  for (const ExpectedInterval& expected : expected_intervals) {
    SCOPED_TRACE(expected.name);
    auto allocated = std::find_if(
        allocations.begin(), allocations.end(), [&](const auto& interval) {
          return interval->operand() == expected.operand;
        });
    ASSERT_NE(allocated, allocations.end());
    EXPECT_TRUE((*allocated)->isRegisterAllocated());
    EXPECT_EQ((*allocated)->allocatedLoc().loc, expected.register_index);
  }
}

#if defined(CINDER_AARCH64)
TEST_F(LinearScanAllocatorTest, GeneratorFrameBaseIsReservedUnderPressure) {
  for (bool is_generator : {false, true}) {
    SCOPED_TRACE(is_generator);
    Function function;
    BasicBlock* entry = function.allocateBasicBlock();
    BasicBlock* epilogue = function.allocateBasicBlock();
    entry->addSuccessor(epilogue);
    std::vector<Instruction*> values;
    const int num_values = codegen::NUM_GP_REGS + 8;
    for (int i = 0; i < num_values; i++) {
      values.push_back(entry->allocateInstr(
          Opcode::kMove,
          nullptr,
          OutVReg{DataType::k64bit},
          Imm{static_cast<uint64_t>(i)}));
    }
    Instruction* sum = values.front();
    for (int i = 1; i < num_values; i++) {
      sum = entry->allocateInstr(
          Opcode::kAdd,
          nullptr,
          OutVReg{DataType::k64bit},
          VReg{sum},
          VReg{values[i]});
    }
    entry->allocateInstr(Opcode::kReturn, nullptr, VReg{sum});

    const auto config =
        codegen::FrameBaseConfig::getConfig(is_generator ? CO_GENERATOR : 0);
    LinearScanAllocator allocator{&function, 0, config};
    allocator.run();
    EXPECT_GT(allocator.getFrameSize(), 0);
    EXPECT_EQ(allocator.getChangedRegs().has(codegen::X27), !is_generator);
    for (const auto& interval : allocator.intervalList()) {
      if (is_generator && interval->isRegisterAllocated()) {
        EXPECT_NE(interval->allocatedLoc().loc, codegen::X27.loc);
      }
    }
  }
}
#endif

TEST_F(LinearScanAllocatorTest, RegAllocation) {
  Function lir_func;
  BasicBlock* entry = lir_func.allocateBasicBlock();
  BasicBlock* left = lir_func.allocateBasicBlock();
  BasicBlock* right = lir_func.allocateBasicBlock();
  BasicBlock* join = lir_func.allocateBasicBlock();
  BasicBlock* epilogue = lir_func.allocateBasicBlock();
  entry->addSuccessor(left);
  entry->addSuccessor(right);
  IncomingEdge left_edge = left->addSuccessor(join);
  IncomingEdge right_edge = right->addSuccessor(join);
  join->addSuccessor(epilogue);

  UnorderedMap<const Operand*, int> opnd_id_map;
  auto record = [&opnd_id_map](int id, Instruction* instruction) {
    opnd_id_map.emplace(instruction->output(), id);
    return instruction;
  };
  auto add = [&record](int id, BasicBlock* block, Instruction* lhs, auto rhs) {
    return record(
        id,
        block->allocateInstr(Opcode::kAdd, nullptr, OutVReg{}, VReg{lhs}, rhs));
  };
  auto call = [&record](int id, BasicBlock* block, auto... arguments) {
    return record(
        id,
        block->allocateInstr(
            Opcode::kCall, nullptr, OutVReg{}, Imm{1024}, arguments...));
  };
  Instruction* initial = record(
      1, entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{0}));
  Instruction* condition = add(2, entry, initial, Imm{0});
  Instruction* entry_value = add(3, entry, initial, Imm{8});
  entry->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{condition}, Lbl{left}, Lbl{right});

  Instruction* left_call = call(6, left, VReg{condition}, VReg{entry_value});
  left->allocateInstr(Opcode::kBranch, nullptr, Lbl{join});

  Instruction* sum = add(9, right, condition, VReg{entry_value});
  Instruction* add_10 = add(10, right, sum, Imm{1});
  Instruction* add_11 = add(11, right, add_10, Imm{1});
  Instruction* add_12 = add(12, right, add_11, Imm{1});
  Instruction* add_13 = add(13, right, add_12, Imm{1});
  Instruction* add_14 = add(14, right, add_13, Imm{1});
  Instruction* add_15 = add(15, right, add_14, Imm{1});
  Instruction* add_16 = add(16, right, add_15, Imm{1});
  Instruction* add_17 = add(17, right, add_16, Imm{1});
  Instruction* large_call = call(
      18,
      right,
      VReg{entry_value},
      VReg{condition},
      VReg{sum},
      VReg{add_12},
      VReg{add_13},
      VReg{add_14},
      VReg{add_15},
      VReg{add_16},
      VReg{add_17});
  Instruction* add_19 = add(19, right, condition, VReg{sum});
  Instruction* add_20 = add(20, right, add_10, VReg{add_11});
  Instruction* add_21 = add(21, right, add_20, VReg{add_13});
  Instruction* add_22 = add(22, right, add_21, VReg{add_15});
  Instruction* right_call =
      call(23, right, VReg{add_19}, VReg{large_call}, VReg{add_22});
  right->allocateInstr(Opcode::kBranch, nullptr, Lbl{join});

  Instruction* phi =
      record(26, join->allocateInstr(Opcode::kPhi, nullptr, OutVReg{}));
  phi->addPhiInput(right_edge, right_call);
  phi->addPhiInput(left_edge, left_call);
  join->allocateInstr(Opcode::kReturn, nullptr, VReg{phi});

  LinearScanAllocator lsallocator(&lir_func);
  lir_func.sortBasicBlocks();
  lsallocator.calculateLiveIntervals();
  lsallocator.linearScan();
  ASSERT_FALSE(lsallocator.intervalList().empty());

  ASSERT_GT(lsallocator.getFrameSize(), 0)
      << "Incorrect results - no registers have been spilled.";

  std::vector<LiveInterval*> intervals;
  UnorderedMap<int, std::vector<LiveInterval*>> loc_interval_map;
  UnorderedMap<const Operand*, std::vector<LiveInterval*>> vreg_location_map;
  for (auto& alloc : lsallocator.intervalList()) {
    if (!opnd_id_map.contains(alloc->operand())) {
      continue;
    }
    loc_interval_map[alloc->allocatedLoc().loc].push_back(alloc.get());
    vreg_location_map[alloc->operand()].push_back(alloc.get());
  }

  // check if the intervals allocated to the same location do not overlop
  for (auto& pair : loc_interval_map) {
    auto& loc_intervals = pair.second;
    for (size_t i = 0; i < loc_intervals.size() - 1; i++) {
      for (size_t j = i + 1; j < loc_intervals.size(); j++) {
        auto ival1 = loc_intervals[i];
        auto ival2 = loc_intervals[j];
        auto intersection = ival1->intersectWith(*ival2);

        ASSERT_EQ(intersection, -1) << fmt::format(
            "Location {} has conflicting intervals: {} intersects with {}",
            pair.first,
            *ival1,
            *ival2);
      }
    }
  }

  // check if the same virtual register does not allocate to multiple locations
  // at the same time
  for (auto& pair : vreg_location_map) {
    auto& vreg_intervals = pair.second;
    for (size_t i = 0; i < vreg_intervals.size() - 1; i++) {
      for (size_t j = i + 1; j < vreg_intervals.size(); j++) {
        auto ival1 = vreg_intervals[i];
        auto ival2 = vreg_intervals[j];
        auto intersection = ival1->intersectWith(*ival2);

        ASSERT_EQ(intersection, -1) << fmt::format(
            "Vreg {} has conflicting intervals: {} intersects with {}",
            opnd_id_map.at(pair.first),
            *ival1,
            *ival2);
      }
    }
  }
}

TEST_F(
    LinearScanAllocatorTest,
    LastUsesDistinguishInstructionsAndRepeatedInputs) {
  Function function;
  BasicBlock* block = function.allocateBasicBlock();
  Instruction* value =
      block->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{42});
  Instruction* first = block->allocateInstr(
      Opcode::kCall, nullptr, Imm{0}, VReg{value}, VReg{value});
  Instruction* last = block->allocateInstr(
      Opcode::kCall, nullptr, Imm{0}, VReg{value}, VReg{value});

  LinearScanAllocator allocator(&function);
  allocator.run();
  LastUses last_uses{allocator.takeLastUses()};

  EXPECT_FALSE(last_uses.contains({first->id(), 1}));
  EXPECT_FALSE(last_uses.contains({first->id(), 2}));
  EXPECT_FALSE(last_uses.contains({last->id(), 1}));
  EXPECT_TRUE(last_uses.contains({last->id(), 2}));
  EXPECT_TRUE(allocator.takeLastUses().empty());
}

TEST_F(LinearScanAllocatorTest, LastUsesPreserveSeparateBranchEndpoints) {
  Function function;
  auto* entry = function.allocateBasicBlock();
  auto* left = function.allocateBasicBlock();
  auto* right = function.allocateBasicBlock();
  auto* exit = function.allocateBasicBlock();
  auto* value =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{42});
  auto* condition =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{1});
  auto* earlier =
      entry->allocateInstr(Opcode::kCall, nullptr, Imm{0}, VReg{value});
  entry->allocateInstr(Opcode::kCondBranch, nullptr, VReg{condition});
  entry->addSuccessor(left);
  entry->addSuccessor(right);
  auto* left_use =
      left->allocateInstr(Opcode::kCall, nullptr, Imm{0}, VReg{value});
  left->allocateInstr(Opcode::kReturn, nullptr);
  left->addSuccessor(exit);
  auto* right_use =
      right->allocateInstr(Opcode::kCall, nullptr, Imm{0}, VReg{value});
  right->allocateInstr(Opcode::kReturn, nullptr);
  right->addSuccessor(exit);
  LinearScanAllocator allocator(&function);
  allocator.run();
  LastUses last_uses{allocator.takeLastUses()};
  EXPECT_FALSE(last_uses.contains({earlier->id(), 1}));
  EXPECT_TRUE(last_uses.contains({left_use->id(), 1}));
  EXPECT_TRUE(last_uses.contains({right_use->id(), 1}));
}

TEST_F(LinearScanAllocatorTest, RewriteSpilledMoveInputAsLoad) {
  auto function = std::make_unique<Function>();
  BasicBlock* block = function->allocateBasicBlock();
  Instruction* source =
      block->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{0});
  Instruction* move = block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::arch::reg_general_return_loc},
      VReg{source});

  LinearScanAllocator allocator{function.get()};
  allocator.initializeVRegs();
  const RegAllocVRegId source_id = allocator.getVRegId(source->output());

  LiveInterval interval{source->output(), source_id};
  interval.allocateTo(PhyLocation{-kPointerSize});
  LinearScanAllocator::IntervalMapping mapping{{source_id, &interval}};

  allocator.rewriteInstrOneInput(move, 0, mapping);

  EXPECT_TRUE(move->isLoad());
  EXPECT_TRUE(move->getInput(0)->isStack());
}

TEST_F(LinearScanAllocatorTest, RewriteSelectAfterOutputSplitCopies) {
  for (bool condition_value : {false, true}) {
    SCOPED_TRACE(condition_value);
    const size_t selected_arm = condition_value ? 1 : 2;
    Function function;
    BasicBlock* block = function.allocateBasicBlock();
    Instruction* check = block->allocateInstr(
        Opcode::kMove, nullptr, OutVReg{DataType::kObject}, Imm{111});
    Instruction* kwargs = block->allocateInstr(
        Opcode::kMove, nullptr, OutVReg{DataType::kObject}, Imm{222});
    Instruction* condition = block->allocateInstr(
        Opcode::kMove, nullptr, OutVReg{DataType::k8bit}, Imm{condition_value});
    Instruction* select = block->allocateInstr(
        Opcode::kSelect, nullptr, OutVReg{DataType::kObject}, VReg{condition});
    for (size_t arm = 1; arm <= 2; ++arm) {
      if (arm == selected_arm) {
        select->allocateLinkedInput(kwargs);
      } else {
        select->allocateImmediateInput(333);
      }
    }
    Instruction* sum = block->allocateInstr(
        Opcode::kAdd, nullptr, OutVReg{}, VReg{select}, VReg{check});
    block->allocateInstr(Opcode::kReturn, nullptr, VReg{sum});

    LinearScanAllocator allocator{&function};
    allocator.calculateLiveIntervals();
    const auto allocate = [&](Instruction* instruction,
                              PhyLocation before,
                              std::optional<PhyLocation> after = std::nullopt) {
      auto interval = std::make_unique<LiveInterval>(
          allocator.getInterval(instruction->output()));
      interval->allocateTo(before);
      if (after.has_value()) {
        // Select reads at 7 and defines its output at 8. Its inputs remain live
        // across the output, but may move between those two locations.
        auto tail = interval->splitAt(8);
        ASSERT_NE(tail, nullptr);
        tail->allocateTo(*after);
        allocator.allocated_.push_back(std::move(tail));
      }
      allocator.allocated_.push_back(std::move(interval));
    };
    allocate(check, PhyLocation{0}, PhyLocation{1});
    allocate(kwargs, PhyLocation{1}, PhyLocation{-kPointerSize});
    allocate(condition, PhyLocation{2, 8});
    allocate(select, PhyLocation{0});
    allocate(sum, PhyLocation{0});
    std::sort(
        allocator.allocated_.begin(),
        allocator.allocated_.end(),
        [](const auto& lhs, const auto& rhs) {
          return lhs->startLocation() < rhs->startLocation();
        });

    allocator.rewriteLIR();

    // The split copies spill kwargs and overwrite register 1 with check before
    // Select executes. Its selected arm must read the spill, not register 1.
    const Operand* selected = select->getInput(selected_arm);
    EXPECT_TRUE(selected->isStack()) << lirFuncString(function);
    if (selected->isStack()) {
      EXPECT_EQ(selected->getStackSlot(), -kPointerSize);
    }
    EXPECT_EQ(sum->getInput(1)->getPhyRegister(), 1);
  }
}

TEST_F(LinearScanAllocatorTest, FullRunHandlesCriticalEdgePhiSlots) {
  Function function;
  BasicBlock* phi_block = buildCriticalEdgePhiLIR(function);
  Instruction* phi = phi_block->getFirstInstr();

  LinearScanAllocator allocator{&function};
  allocator.run();

  ASSERT_EQ(phi->numPhiInputs(), 2);
  for (size_t slot = 0; slot < phi->numPhiInputs(); ++slot) {
    const Operand* value = phi->phiInput(slot);
    EXPECT_FALSE(value->isLinked());
    EXPECT_TRUE(value->isReg() || value->isStack());
    EXPECT_EQ(value->instr(), phi);
  }
}

TEST_F(LinearScanAllocatorTest, FullRunHandlesDuplicateEdgePhiSlots) {
  Function function;
  BasicBlock* source = function.allocateBasicBlock();
  BasicBlock* phi_block = function.allocateBasicBlock();
  BasicBlock* epilogue = function.allocateBasicBlock();
  IncomingEdge first_edge = source->addSuccessor(phi_block);
  IncomingEdge second_edge = source->addSuccessor(phi_block);
  phi_block->addSuccessor(epilogue);

  Instruction* first_value =
      source->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{10});
  Instruction* second_value =
      source->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{20});
  source->allocateInstr(
      Opcode::kCondBranch,
      nullptr,
      VReg{first_value},
      Lbl{phi_block},
      Lbl{phi_block});
  Instruction* phi = phi_block->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  phi->addPhiInput(first_edge, first_value);
  phi->addPhiInput(second_edge, second_value);
  phi_block->allocateInstr(Opcode::kReturn, nullptr, VReg{phi});

  LinearScanAllocator allocator{&function};
  allocator.run();

  ASSERT_EQ(source->successors().size(), 2);
  EXPECT_NE(source->successors()[0], source->successors()[1]);
  size_t trampoline_count = 0;
  for (BasicBlock* successor : source->successors()) {
    if (successor == phi_block) {
      continue;
    }
    ++trampoline_count;
    EXPECT_EQ(successor->successors(), (std::vector<BasicBlock*>{phi_block}));
    EXPECT_GT(successor->getNumInstrs(), 0) << lirFuncString(function);
  }
  EXPECT_GT(trampoline_count, 0);

  ASSERT_EQ(phi->numPhiInputs(), 2);
  for (size_t slot = 0; slot < phi->numPhiInputs(); ++slot) {
    const Operand* value = phi->phiInput(slot);
    EXPECT_FALSE(value->isLinked());
    EXPECT_TRUE(value->isReg() || value->isStack());
    EXPECT_EQ(value->instr(), phi);
  }
}

TEST_F(LinearScanAllocatorTest, FullRunHandlesLoopPhiSlots) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* loop = function.allocateBasicBlock();
  BasicBlock* exit = function.allocateBasicBlock();
  BasicBlock* epilogue = function.allocateBasicBlock();
  IncomingEdge entry_edge = entry->addSuccessor(loop);
  IncomingEdge loop_edge = loop->addSuccessor(loop);
  loop->addSuccessor(exit);
  exit->addSuccessor(epilogue);

  Instruction* initial =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{0});
  Instruction* phi = loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* next =
      loop->allocateInstr(Opcode::kAdd, nullptr, OutVReg{}, VReg{phi}, Imm{1});
  loop->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{next}, Lbl{loop}, Lbl{exit});
  phi->addPhiInput(loop_edge, next);
  phi->addPhiInput(entry_edge, initial);
  exit->allocateInstr(Opcode::kReturn, nullptr, VReg{phi});

  LinearScanAllocator allocator{&function};
  allocator.run();

  ASSERT_EQ(phi->numPhiInputs(), 2);
  for (size_t slot = 0; slot < phi->numPhiInputs(); ++slot) {
    const Operand* value = phi->phiInput(slot);
    EXPECT_FALSE(value->isLinked());
    EXPECT_TRUE(value->isReg() || value->isStack());
    EXPECT_EQ(value->instr(), phi);
  }
}

TEST_F(LinearScanAllocatorTest, SpillAllocatorCopiesReturnAcrossFrameBaseLoad) {
  Function function;
  BasicBlock* block = function.allocateBasicBlock();
  Instruction* value =
      block->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{42});
  Instruction* restore = block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{codegen::arch::reg_frame_pointer_loc},
      Ind{codegen::arch::reg_frame_pointer_loc, 2 * kPointerSize});
  Instruction* result = block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::arch::reg_general_return_loc},
      VReg{value});
  block->allocateInstr(Opcode::kEpilogueEnd, nullptr);

  SpillAllocator{&function}.run();

  auto iter = std::find_if(
      block->instructions().begin(),
      block->instructions().end(),
      [restore](const auto& instruction) {
        return instruction.get() == restore;
      });
  ASSERT_NE(iter, block->instructions().begin());
  const Instruction* load = std::prev(iter)->get();
  const Instruction* store = std::next(iter)->get();
  ASSERT_TRUE(load->isLoad()) << lirFuncString(function);
  ASSERT_TRUE(store->isStore()) << lirFuncString(function);
  EXPECT_EQ(
      load->getInput(0)->getStackSlot(), result->getInput(0)->getStackSlot());
  EXPECT_EQ(
      store->output()->getStackSlot(), result->getInput(0)->getStackSlot());
  EXPECT_EQ(
      load->output()->getPhyRegister(), codegen::arch::reg_general_return_loc);
  EXPECT_EQ(
      store->getInput(0)->getPhyRegister(),
      codegen::arch::reg_general_return_loc);
}

TEST_F(LinearScanAllocatorTest, SpillAllocatorPreservesCyclicPhiValues) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* loop = function.allocateBasicBlock();
  BasicBlock* exit = function.allocateBasicBlock();
  const IncomingEdge initial = entry->addSuccessor(loop);
  const IncomingEdge backedge = loop->addSuccessor(loop);
  loop->addSuccessor(exit);
  Instruction* first =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{111});
  Instruction* second =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{222});
  Instruction* a = loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* b = loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  a->addPhiInput(initial, first);
  b->addPhiInput(initial, second);
  a->addPhiInput(backedge, b);
  b->addPhiInput(backedge, a);
  loop->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{first}, Lbl{loop}, Lbl{exit});
  Instruction* result_a =
      exit->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, VReg{a});
  Instruction* result_b =
      exit->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, VReg{b});

  SpillAllocator{&function}.run();

  std::map<int, uint64_t> slots;
  std::map<int, uint64_t> registers;
  std::vector<uint64_t> stack;
  auto execute_copies = [&](const BasicBlock* block) {
    for (const auto& instr : block->instructions()) {
      const Operand* out = instr->output();
      if (instr->isMove()) {
        registers[out->getPhyRegister().loc] =
            instr->getInput(0)->getConstant();
      } else if (instr->isLoad()) {
        registers[out->getPhyRegister().loc] =
            slots.at(instr->getInput(0)->getStackSlot().loc);
      } else if (instr->isStore()) {
        const Operand* in = instr->getInput(0);
        slots[out->getStackSlot().loc] = in->isImm()
            ? in->getConstant()
            : registers.at(in->getPhyRegister().loc);
      } else if (instr->isPush()) {
        stack.push_back(slots.at(instr->getInput(0)->getStackSlot().loc));
      } else if (instr->isPop()) {
        ASSERT_FALSE(stack.empty());
        slots[out->getStackSlot().loc] = stack.back();
        stack.pop_back();
      }
    }
  };
  execute_copies(entry);
  execute_copies(loop);
  EXPECT_EQ(slots.at(result_a->getInput(0)->getStackSlot().loc), 222);
  EXPECT_EQ(slots.at(result_b->getInput(0)->getStackSlot().loc), 111);
  EXPECT_TRUE(stack.empty());
}

TEST_F(LinearScanAllocatorTest, SpillAllocatorPreservesMixedPhiSources) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* loop = function.allocateBasicBlock();
  BasicBlock* exit = function.allocateBasicBlock();
  const IncomingEdge initial = entry->addSuccessor(loop);
  const IncomingEdge backedge = loop->addSuccessor(loop);
  loop->addSuccessor(exit);
  Instruction* first =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{111});
  const PhyLocation scratch0 = codegen::arch::reg_scratch_0_loc;
#if defined(CINDER_AARCH64)
  const PhyLocation scratch1 = codegen::arch::reg_scratch_1_loc;
#else
  const PhyLocation scratch1 = codegen::arch::reg_general_auxilary_return_loc;
#endif
  entry->allocateInstr(Opcode::kMove, nullptr, OutPhyReg{scratch0}, Imm{222});
  entry->allocateInstr(Opcode::kMove, nullptr, OutPhyReg{scratch1}, Imm{333});
  Instruction* a = loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* physical0 =
      loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* physical1 =
      loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* immediate =
      loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* previous = loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  auto add_physical = [](Instruction* phi, IncomingEdge edge, PhyLocation reg) {
    auto operand = std::make_unique<Operand>();
    operand->setPhyRegister(reg);
    operand->setDataType(DataType::k64bit);
    phi->addPhiInput(edge, std::move(operand));
  };
  auto add_immediate = [](Instruction* phi, IncomingEdge edge, uint64_t value) {
    auto operand = std::make_unique<Operand>();
    operand->setConstant(value);
    phi->addPhiInput(edge, std::move(operand));
  };
  a->addPhiInput(initial, first);
  add_physical(physical0, initial, scratch0);
  add_physical(physical1, initial, scratch1);
  add_immediate(immediate, initial, 444);
  previous->addPhiInput(initial, first);
  a->addPhiInput(backedge, physical0);
  add_physical(physical0, backedge, scratch0);
  add_physical(physical1, backedge, scratch1);
  add_immediate(immediate, backedge, 777);
  previous->addPhiInput(backedge, immediate);
  loop->allocateInstr(Opcode::kMove, nullptr, OutPhyReg{scratch0}, Imm{555});
  loop->allocateInstr(Opcode::kMove, nullptr, OutPhyReg{scratch1}, Imm{666});
  loop->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{first}, Lbl{loop}, Lbl{exit});
  std::vector<Instruction*> results;
  for (Instruction* phi : {a, physical0, physical1, immediate, previous}) {
    results.push_back(
        exit->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, VReg{phi}));
  }

  SpillAllocator{&function}.run();

  std::map<int, uint64_t> slots;
  std::map<int, uint64_t> registers;
  std::vector<uint64_t> stack;
  auto execute_copies = [&](const BasicBlock* block) {
    for (const auto& instr : block->instructions()) {
      const Operand* out = instr->output();
      const Operand* in = instr->getNumInputs() ? instr->getInput(0) : nullptr;
      if (instr->isMove()) {
        registers[out->getPhyRegister().loc] = in->getConstant();
      } else if (instr->isLoad()) {
        registers[out->getPhyRegister().loc] = slots.at(in->getStackSlot().loc);
      } else if (instr->isStore()) {
        slots[out->getStackSlot().loc] = in->isImm()
            ? in->getConstant()
            : registers.at(in->getPhyRegister().loc);
      } else if (instr->isPush()) {
        stack.push_back(
            in->isStack() ? slots.at(in->getStackSlot().loc)
                          : registers.at(in->getPhyRegister().loc));
      } else if (instr->isPop()) {
        ASSERT_FALSE(stack.empty());
        slots[out->getStackSlot().loc] = stack.back();
        stack.pop_back();
      }
    }
  };
  auto check_values = [&](std::initializer_list<uint64_t> expected) {
    size_t index = 0;
    for (uint64_t value : expected) {
      SCOPED_TRACE(index);
      EXPECT_EQ(
          slots.at(results[index++]->getInput(0)->getStackSlot().loc), value);
    }
    EXPECT_TRUE(stack.empty());
  };
  execute_copies(entry);
  check_values({111, 222, 333, 444, 111});
  execute_copies(loop);
  check_values({222, 555, 666, 777, 444});
}

namespace {

struct SpillCopyState {
  std::map<int, uint64_t> slots;
  std::map<int, uint64_t> registers;
  std::vector<uint64_t> stack;

  void execute(const BasicBlock* block) {
    for (const auto& instr : block->instructions()) {
      const Operand* out = instr->output();
      const Operand* in = instr->getNumInputs() ? instr->getInput(0) : nullptr;
      if (instr->isMove()) {
        registers[out->getPhyRegister().loc] = in->getConstant();
      } else if (instr->isLoad()) {
        registers[out->getPhyRegister().loc] = slots.at(in->getStackSlot().loc);
      } else if (instr->isStore()) {
        slots[out->getStackSlot().loc] = in->isImm()
            ? in->getConstant()
            : registers.at(in->getPhyRegister().loc);
      } else if (instr->isPush()) {
        stack.push_back(
            in->isStack() ? slots.at(in->getStackSlot().loc)
                          : registers.at(in->getPhyRegister().loc));
      } else if (instr->isPop()) {
        ASSERT_FALSE(stack.empty());
        slots[out->getStackSlot().loc] = stack.back();
        stack.pop_back();
      } else {
        ASSERT_TRUE(instr->isCondBranch());
      }
    }
  }
};

} // namespace

TEST_F(
    LinearScanAllocatorTest,
    SpillAllocatorPreservesCrossSuccessorPhysicalSource) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* first = function.allocateBasicBlock();
  BasicBlock* second = function.allocateBasicBlock();
  const IncomingEdge first_edge = entry->addSuccessor(first);
  const IncomingEdge second_edge = entry->addSuccessor(second);
  Instruction* condition =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{0});
  Instruction* value =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{111});
  const PhyLocation scratch = codegen::arch::reg_scratch_0_loc;
  entry->allocateInstr(Opcode::kMove, nullptr, OutPhyReg{scratch}, Imm{222});
  entry->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{condition}, Lbl{first}, Lbl{second});
  Instruction* a = first->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  Instruction* b = second->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  a->addPhiInput(first_edge, value);
  auto physical = std::make_unique<Operand>();
  physical->setPhyRegister(scratch);
  physical->setDataType(DataType::k64bit);
  b->addPhiInput(second_edge, std::move(physical));
  Instruction* result_a =
      first->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, VReg{a});
  Instruction* result_b =
      second->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, VReg{b});

  SpillAllocator{&function}.run();

  SpillCopyState state;
  state.execute(entry);
  EXPECT_EQ(state.slots.at(result_a->getInput(0)->getStackSlot().loc), 111);
  EXPECT_EQ(state.slots.at(result_b->getInput(0)->getStackSlot().loc), 222);
  EXPECT_TRUE(state.stack.empty());
}

TEST_F(
    LinearScanAllocatorTest,
    SpillAllocatorPreservesCrossSuccessorSlotSource) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* loop = function.allocateBasicBlock();
  BasicBlock* exit = function.allocateBasicBlock();
  const IncomingEdge initial = entry->addSuccessor(loop);
  const IncomingEdge backedge = loop->addSuccessor(loop);
  const IncomingEdge exiting = loop->addSuccessor(exit);
  Instruction* condition =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{0});
  Instruction* value =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{111});
  Instruction* a = loop->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  a->addPhiInput(initial, value);
  Instruction* next =
      loop->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{222});
  a->addPhiInput(backedge, next);
  loop->allocateInstr(
      Opcode::kCondBranch, nullptr, VReg{condition}, Lbl{loop}, Lbl{exit});
  Instruction* b = exit->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  b->addPhiInput(exiting, a);
  Instruction* result =
      exit->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, VReg{b});

  SpillAllocator{&function}.run();

  SpillCopyState state;
  state.execute(entry);
  state.execute(loop);
  EXPECT_EQ(state.slots.at(result->getInput(0)->getStackSlot().loc), 111);
  EXPECT_TRUE(state.stack.empty());
}

TEST_F(
    LinearScanAllocatorTest,
    SpillAllocatorRejectsConflictingSuccessorPhiInputs) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* successor = function.allocateBasicBlock();
  const IncomingEdge first_edge = entry->addSuccessor(successor);
  const IncomingEdge second_edge = entry->addSuccessor(successor);
  Instruction* first =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{111});
  Instruction* second =
      entry->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{222});
  entry->allocateInstr(
      Opcode::kCondBranch,
      nullptr,
      VReg{first},
      Lbl{successor},
      Lbl{successor});
  Instruction* phi = successor->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  phi->addPhiInput(first_edge, first);
  phi->addPhiInput(second_edge, second);

  EXPECT_THROW((SpillAllocator{&function}.run()), std::runtime_error);
}

TEST_F(LinearScanAllocatorTest, SpillAllocatorHandlesCriticalEdgePhiSlots) {
  Function function;
  BasicBlock* phi_block = buildCriticalEdgePhiLIR(function);

  ASSERT_EQ(phi_block->numPredecessors(), 2);
  const std::vector<BasicBlock*> predecessors = phi_block->predecessors();

  SpillAllocator allocator{&function};
  allocator.run();

  for (BasicBlock* block : function.basicBlocks()) {
    for (auto& instruction : block->instructions()) {
      EXPECT_FALSE(instruction->isPhi());
    }
  }

  auto last_stack_store = [](const BasicBlock* block) {
    for (auto it = block->instructions().rbegin();
         it != block->instructions().rend();
         ++it) {
      const Instruction* instruction = it->get();
      if (instruction->isStore() && instruction->output()->isStack()) {
        return instruction;
      }
    }
    return static_cast<const Instruction*>(nullptr);
  };
  const Instruction* first_copy = last_stack_store(predecessors[0]);
  const Instruction* second_copy = last_stack_store(predecessors[1]);
  ASSERT_NE(first_copy, nullptr);
  ASSERT_NE(second_copy, nullptr);
  EXPECT_EQ(
      first_copy->output()->getStackSlot(),
      second_copy->output()->getStackSlot());
}

TEST_F(
    LinearScanAllocatorTest,
    ArbitraryExecutionCallReservesAllRegistersInFreeThreadedBuild) {
  hir::Function hir_func;
  hir::Register* dst = hir_func.env.allocateRegister();
  std::unique_ptr<hir::Instr> origin(
      hir::CallInd::create(0, dst, "call_ind", hir::TObject));

  auto lir_func = std::make_unique<Function>();
  BasicBlock* block = lir_func->allocateBasicBlock();
  block->allocateInstr(Opcode::kCall, origin.get(), OutVReg());
  BasicBlock* epilogue = lir_func->allocateBasicBlock();
  block->addSuccessor(epilogue);

  LinearScanAllocator allocator(lir_func.get());
  lir_func->sortBasicBlocks();
  allocator.calculateLiveIntervals();

  codegen::PhyRegisterSet expected = codegen::CALLER_SAVE_REGS;
  if constexpr (kFreeThreadedBuild) {
    expected = codegen::INIT_REGISTERS;
  }
  EXPECT_EQ(fixedRegisterIntervals(allocator.fixed_intervals_), expected);
}

TEST_F(LinearScanAllocatorTest, DeoptExitReservesVectorRegisters) {
  auto lir_func = std::make_unique<Function>();
  BasicBlock* block = lir_func->allocateBasicBlock();
  block->allocateInstr(Opcode::kGuard, nullptr);
  BasicBlock* epilogue = lir_func->allocateBasicBlock();
  block->addSuccessor(epilogue);

  LinearScanAllocator allocator(lir_func.get());
  lir_func->sortBasicBlocks();
  allocator.calculateLiveIntervals();

  // The deopt trampoline only spills general-purpose registers, so no live
  // value may be in a vector register at a deopt exit.
  EXPECT_EQ(
      fixedRegisterIntervals(allocator.fixed_intervals_),
      codegen::ALL_VECD_REGISTERS);
}

TEST_F(LinearScanAllocatorTest, DeoptExitReservationsNotInChangedRegs) {
  auto lir_func = std::make_unique<Function>();
  BasicBlock* block = lir_func->allocateBasicBlock();
  block->allocateInstr(Opcode::kGuard, nullptr);
  block->allocateInstr(Opcode::kReturn, nullptr);
  BasicBlock* epilogue = lir_func->allocateBasicBlock();
  block->addSuccessor(epilogue);

  LinearScanAllocator allocator(lir_func.get());
  allocator.run();

  // Fixed-interval reservations (e.g. the all-vector reservation at deopt
  // exits) never hold values, so they must not mark registers as modified
  // for prologue/epilogue save/restore.
  EXPECT_TRUE((allocator.getChangedRegs() & codegen::CALLEE_SAVE_REGS).empty());
}

TEST_F(LinearScanAllocatorTest, InoutRegTest) {
  // OptimizeMoveSequence should not set reg operands that are also output
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  auto a = bb->allocateInstr(Opcode::kMove, nullptr, lir::OutVReg(), Imm(0));
  auto b = bb->allocateInstr(Opcode::kMove, nullptr, lir::OutVReg(), Imm(0));

  auto add = bb->allocateInstr(
      Opcode::kAdd, nullptr, lir::OutVReg(), lir::VReg(a), lir::VReg(b));

  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      lir::OutPhyReg{codegen::arch::reg_general_return_loc},
      lir::VReg(add));
  bb->allocateInstr(Opcode::kReturn, nullptr);

  auto epilogue = lirfunc->allocateBasicBlock();
  bb->addSuccessor(epilogue);

  runAllocator(lirfunc.get());

  ASSERT_TRUE(
      add->output()->getPhyRegister() == add->getInput(0)->getPhyRegister() ||
      add->output()->getPhyRegister() == add->getInput(1)->getPhyRegister());
}

TEST_F(LinearScanAllocatorTest, CallWithSideEffectTest) {
  // RewriteLIR should not remove function calls
  // since they may have side effects
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  auto a = bb->allocateInstr(Opcode::kCall, nullptr, lir::OutVReg());

  auto b = bb->allocateInstr(Opcode::kMove, nullptr, lir::OutVReg(), Imm(0));

  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      lir::OutPhyReg{codegen::arch::reg_general_return_loc},
      lir::VReg(b));
  bb->allocateInstr(Opcode::kReturn, nullptr);

  auto epilogue = lirfunc->allocateBasicBlock();
  bb->addSuccessor(epilogue);
  ASSERT_EQ(a->opcode(), Opcode::kCall);
  ASSERT_EQ(a->output()->type(), lir::Operand::kVreg);
  runAllocator(lirfunc.get());
  ASSERT_EQ(a->opcode(), Opcode::kCall);
  ASSERT_EQ(a->output()->type(), lir::Operand::kNone);
}

} // namespace cinderx::jit::lir
