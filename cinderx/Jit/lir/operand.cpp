// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/lir/operand.h"

#include "cinderx/Jit/lir/arch.h"
#include "cinderx/Jit/lir/function.h"
#include "cinderx/Jit/lir/instruction.h"

#include <bit>
#include <utility>

namespace cinderx::jit::lir {

MemoryIndirect::MemoryIndirect() = default;

void MemoryIndirect::setMemoryIndirect(
    Function* function,
    Instruction* base,
    int32_t offset,
    DataType dt) {
  setMemoryIndirect(function, base, nullptr /* index */, 0, offset, dt);
}

void MemoryIndirect::setMemoryIndirect(
    Function* function,
    PhyLocation base,
    int32_t offset,
    DataType dt) {
  setMemoryIndirect(function, base, PhyLocation::REG_INVALID, 0, offset, dt);
}

void MemoryIndirect::setMemoryIndirect(
    Function* function,
    PhyLocation base,
    PhyLocation index_reg,
    uint8_t multiplier,
    DataType dt) {
  setMemoryIndirect(function, base, index_reg, multiplier, 0, dt);
}

void MemoryIndirect::setMemoryIndirect(
    Function* function,
    std::variant<Instruction*, PhyLocation> base,
    std::variant<Instruction*, PhyLocation> index,
    uint8_t multiplier,
    int32_t offset,
    DataType dt) {
  setBaseIndex(function, base_reg_, base);
  setBaseIndex(function, index_reg_, index);
  multiplier_ = multiplier;
  offset_ = offset;
  data_type_ = dt;
}

Operand* MemoryIndirect::getBaseRegOperand() const {
  return base_reg_;
}

Operand* MemoryIndirect::getIndexRegOperand() const {
  return index_reg_;
}

Operand* MemoryIndirect::releaseBaseRegOperand() {
  return std::exchange(base_reg_, nullptr);
}

Operand* MemoryIndirect::releaseIndexRegOperand() {
  return std::exchange(index_reg_, nullptr);
}

uint8_t MemoryIndirect::getMultiplier() const {
  return multiplier_;
}

int32_t MemoryIndirect::getOffset() const {
  return offset_;
}

DataType MemoryIndirect::dataType() const {
  return data_type_;
}

void MemoryIndirect::setDataType(DataType dt) {
  data_type_ = dt;
}

void MemoryIndirect::setBaseIndex(
    Function* function,
    Operand*& base_index_opnd,
    Instruction* base_index) {
  if (base_index != nullptr) {
    base_index_opnd = function->allocateOperand(base_index, Operand::kLinked);
  } else {
    base_index_opnd = nullptr;
  }
}
void MemoryIndirect::setBaseIndex(
    Function* function,
    Operand*& base_index_opnd,
    PhyLocation base_index) {
  if (base_index != PhyLocation::REG_INVALID) {
    base_index_opnd = function->allocateOperand();
    base_index_opnd->setPhyRegister(base_index);
  } else {
    base_index_opnd = nullptr;
  }
}

void MemoryIndirect::setBaseIndex(
    Function* function,
    Operand*& base_index_opnd,
    std::variant<Instruction*, PhyLocation> base_index) {
  if (Instruction** instrp = std::get_if<Instruction*>(&base_index)) {
    setBaseIndex(function, base_index_opnd, *instrp);
  } else {
    setBaseIndex(function, base_index_opnd, std::get<PhyLocation>(base_index));
  }
}

// Only copies simple fields (type and data type) from operand.
// The value_ field is not copied.
Operand::Operand(Operand* operand)
    : type_{operand->type_}, data_type_{operand->dataType()} {}

Operand::Operand(DataType data_type, Operand::Type type, uint64_t data)
    : type_{type}, data_type_{data_type} {
  value_ = data;
}

Operand::Operand(Operand::Type type, double data)
    : type_{type}, data_type_{kDouble} {
  value_ = std::bit_cast<uint64_t>(data);
}

Operand::Operand(Instruction* def_instr, LinkedTag) {
  if (def_instr != nullptr) {
    value_ = def_instr;
  }
}

size_t Operand::sizeInBits() const {
  return bitSize(dataType());
}

size_t Operand::sizeInBytes() const {
  return sizeInBits() / 8;
}

bool Operand::isFp() const {
  return dataType() == kDouble;
}

bool Operand::isVecD() const {
  return isReg() && getPhyRegister().isFpRegister();
}

uint64_t Operand::getConstant() const {
  if (const Operand* def = linkedDef()) {
    return def->getConstant();
  }
  return std::get<uint64_t>(value_);
}

void Operand::setConstant(uint64_t n, DataType data_type) {
  type_ = kImm;
  value_ = n;
  data_type_ = data_type;
}

double Operand::getFPConstant() const {
  if (const Operand* def = linkedDef()) {
    return def->getFPConstant();
  }
  uint64_t value = std::get<uint64_t>(value_);
  return std::bit_cast<double>(value);
}

void Operand::setFPConstant(double n) {
  type_ = kImm;
  data_type_ = kDouble;
  value_ = std::bit_cast<uint64_t>(n);
}

PhyLocation Operand::getPhyRegister() const {
  if (const Operand* def = linkedDef()) {
    return def->getPhyRegister();
  }
  JIT_CHECK(
      type_ == kReg,
      "Trying to treat operand [type={},val={:#x}] as a physical register",
      type_,
      rawValue());
  return std::get<PhyLocation>(value_);
}

void Operand::setPhyRegister(PhyLocation reg) {
  type_ = kReg;
  value_ = reg;
}

PhyLocation Operand::getStackSlot() const {
  if (const Operand* def = linkedDef()) {
    return def->getStackSlot();
  }
  JIT_CHECK(
      type_ == kStack,
      "Trying to treat operand [type={},val={:#x}] as a stack slot",
      type_,
      rawValue());
  return std::get<PhyLocation>(value_);
}

void Operand::setStackSlot(PhyLocation slot) {
  type_ = kStack;
  value_ = slot;
}

PhyLocation Operand::getPhyRegOrStackSlot() const {
  if (const Operand* def = linkedDef()) {
    return def->getPhyRegOrStackSlot();
  }
  switch (type_) {
    case kReg:
      return getPhyRegister();
    case kStack:
      return getStackSlot();
    default:
      JIT_ABORT(
          "Trying to treat operand [type={},val={:#x} as a physical register "
          "or a stack slot",
          type_,
          rawValue());
  }
}

void Operand::setPhyRegOrStackSlot(PhyLocation loc) {
  if (loc.loc < 0) {
    setStackSlot(loc);
  } else {
    setPhyRegister(loc);
  }
}

void* Operand::getMemoryAddress() const {
  if (const Operand* def = linkedDef()) {
    return def->getMemoryAddress();
  }
  JIT_CHECK(
      type_ == kMem,
      "Trying to treat operand [type={},val={:#x}] as a memory address",
      type_,
      rawValue());
  return std::get<void*>(value_);
}

void Operand::setMemoryAddress(void* addr) {
  type_ = kMem;
  value_ = addr;
}

MemoryIndirect* Operand::getMemoryIndirect() const {
  if (const Operand* def = linkedDef()) {
    return def->getMemoryIndirect();
  }
  JIT_CHECK(
      type_ == kInd,
      "Trying to treat operand [type={},val={:#x}] as a memory indirect",
      type_,
      rawValue());
  return std::get<std::unique_ptr<MemoryIndirect>>(value_).get();
}

BasicBlock* Operand::getBasicBlock() const {
  if (const Operand* def = linkedDef()) {
    return def->getBasicBlock();
  }
  JIT_CHECK(
      type_ == kLabel,
      "Trying to treat operand [type={},val={:#x}] as a basic block address",
      type_,
      rawValue());
  return std::get<BasicBlock*>(value_);
}

void Operand::setBasicBlock(BasicBlock* block) {
  type_ = kLabel;
  data_type_ = kObject;
  value_ = block;
}

asmjit::Label Operand::getAsmLabel() const {
  if (const Operand* def = linkedDef()) {
    return def->getAsmLabel();
  }
  JIT_CHECK(
      type_ == kLabel,
      "Trying to treat operand [type={}] as an asmjit label",
      type_);
  return std::get<asmjit::Label>(value_);
}

void Operand::setAsmLabel(const asmjit::Label& label) {
  type_ = kLabel;
  data_type_ = kObject;
  value_ = label;
}

bool Operand::hasAsmLabel() const {
  if (const Operand* def = linkedDef()) {
    return def->hasAsmLabel();
  }
  return type_ == kLabel && std::holds_alternative<asmjit::Label>(value_);
}

uint64_t Operand::getConstantOrAddress() const {
  if (const Operand* def = linkedDef()) {
    return def->getConstantOrAddress();
  }
  if (const uint64_t* v = std::get_if<uint64_t>(&value_)) {
    return *v;
  }
  return reinterpret_cast<uint64_t>(getMemoryAddress());
}

const Operand* Operand::getDefine() const {
  if (const Operand* def = linkedDef()) {
    return def;
  }
  return this;
}

Operand* Operand::getDefine() {
  if (Operand* def = linkedDef()) {
    return def;
  }
  return this;
}

DataType Operand::dataType() const {
  if (const Operand* def = linkedDef()) {
    return def->dataType();
  }
  if (isInd()) {
    return getMemoryIndirect()->dataType();
  }
  return data_type_;
}

void Operand::setDataType(DataType data_type) {
  if (Operand* def = linkedDef()) {
    def->setDataType(data_type);
    return;
  }
  if (isInd()) {
    getMemoryIndirect()->setDataType(data_type);
    return;
  }

  data_type_ = data_type;
  if (PhyLocation* loc_ptr = std::get_if<PhyLocation>(&value_)) {
    loc_ptr->bitSize = bitSize(data_type);
  }
}

Operand::Type Operand::type() const {
  if (const Operand* def = linkedDef()) {
    return def->type();
  }
  return type_;
}

void Operand::setNone() {
  type_ = kNone;
}

uint32_t Operand::getVirtualRegister() const {
  if (const Operand* def = linkedDef()) {
    return def->getVirtualRegister();
  }
  return static_cast<uint32_t>(std::get<uint64_t>(value_));
}

void Operand::setVirtualRegister(uint32_t id) {
  type_ = kVreg;
  value_ = static_cast<uint64_t>(id);
}

bool Operand::isLinked() const {
  return std::holds_alternative<Instruction*>(value_);
}

Operand* Operand::getLinkedOperand() {
  return std::get<Instruction*>(value_)->output();
}

const Operand* Operand::getLinkedOperand() const {
  return std::get<Instruction*>(value_)->output();
}

Instruction* Operand::getLinkedInstr() {
  return std::get<Instruction*>(value_);
}

const Instruction* Operand::getLinkedInstr() const {
  return std::get<Instruction*>(value_);
}

void Operand::setLinkedInstr(Instruction* def) {
  value_ = def;
}

Operand* Operand::linkedDef() {
  if (Instruction** def = std::get_if<Instruction*>(&value_)) {
    return (*def)->output();
  }
  return nullptr;
}

const Operand* Operand::linkedDef() const {
  if (Instruction* const* def = std::get_if<Instruction*>(&value_)) {
    return (*def)->output();
  }
  return nullptr;
}

uint64_t Operand::rawValue() const {
  if (const uint64_t* ptr = std::get_if<uint64_t>(&value_)) {
    return *ptr;
  } else if (void* const* void_ptr = std::get_if<void*>(&value_)) {
    return reinterpret_cast<uint64_t>(*void_ptr);
  } else if (BasicBlock* const* bb_ptr = std::get_if<BasicBlock*>(&value_)) {
    return reinterpret_cast<uint64_t>(*bb_ptr);
  } else if (
      const std::unique_ptr<MemoryIndirect>* mem_ptr =
          std::get_if<std::unique_ptr<MemoryIndirect>>(&value_)) {
    return reinterpret_cast<uint64_t>(mem_ptr->get());
  } else if (const PhyLocation* phy_ptr = std::get_if<PhyLocation>(&value_)) {
    return static_cast<uint64_t>(phy_ptr->loc);
  } else if (Instruction* const* def = std::get_if<Instruction*>(&value_)) {
    return reinterpret_cast<uint64_t>(*def);
  }

  JIT_ABORT("Unknown operand value type, has index {}", value_.index());
}

} // namespace cinderx::jit::lir
