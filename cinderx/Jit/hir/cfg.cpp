// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/cfg.h"

#include <ranges>

namespace cinderx::jit::hir {

namespace {

void postorder_traverse(
    BasicBlock* block,
    std::vector<BasicBlock*>* traversal,
    std::unordered_set<BasicBlock*>* visited) {
  JIT_CHECK(block != nullptr, "visiting null block!");
  if (!visited->emplace(block).second) {
    return;
  }

  Instr* instr = block->getTerminator();
  JIT_CHECK(instr != nullptr, "Block {} has no terminator", block->id);
  JIT_CHECK(
      instr->isTerminator(),
      "Block {} has invalid terminator {}",
      block->id,
      instr->opname());

  for (const Edge& edge : instr->edges() | std::views::reverse) {
    postorder_traverse(edge.to(), traversal, visited);
  }

  traversal->emplace_back(block);
}

} // namespace

CFG::~CFG() {
  while (!blocks.isEmpty()) {
    BasicBlock* block = &(blocks.extractFront());
    // This is the one situation where it's not a bug to delete a reachable
    // block, since we're deleting everything. Clear block's incoming edges so
    // its destructor doesn't complain.
    for (auto it = block->inEdges().begin(); it != block->inEdges().end();) {
      auto edge = *it;
      ++it;
      const_cast<Edge*>(edge)->setTo(nullptr);
    }
    delete block;
  }
}

BasicBlock* CFG::allocateBlock() {
  auto block = allocateUnlinkedBlock();
  blocks.pushBack(*block);
  return block;
}

BasicBlock* CFG::allocateUnlinkedBlock() {
  int id = next_block_id_;
  auto block = new BasicBlock(id);
  next_block_id_++;
  return block;
}

void CFG::insertBlock(BasicBlock* block) {
  blocks.pushBack(*block);
}

void CFG::removeBlock(BasicBlock* block) {
  blocks.remove(*block);
}

BasicBlock* CFG::splitAfter(Instr& target) {
  auto block = target.block();
  auto tail = allocateBlock();
  for (auto it = std::next(block->iterator_to(target)); it != block->end();) {
    auto& instr = *it;
    ++it;
    instr.unlink();
    tail->append(&instr);
  }

  for (auto edge : tail->outEdges()) {
    edge->to()->fixupPhis(block, tail);
  }
  return tail;
}

void CFG::splitCriticalEdges() {
  std::vector<Edge*> critical_edges;

  // Separately enumerate and process the critical edges to avoid mutating the
  // CFG while iterating it.
  for (auto& block : blocks) {
    auto term = block.getTerminator();
    JIT_DCHECK(term != nullptr, "Invalid block");
    auto num_edges = term->numEdges();
    if (num_edges < 2) {
      continue;
    }
    for (std::size_t i = 0; i < num_edges; ++i) {
      auto edge = term->edge(i);
      if (edge->to()->inEdges().size() > 1) {
        critical_edges.emplace_back(edge);
      }
    }
  }

  for (auto edge : critical_edges) {
    auto from = edge->from();
    auto to = edge->to();
    auto split_bb = allocateBlock();
    auto term = edge->from()->getTerminator();
    split_bb->appendWithOff<Branch>(term->bytecodeOffset(), to);
    edge->setTo(split_bb);
    to->fixupPhis(from, split_bb);
  }
}

std::vector<BasicBlock*> CFG::getRPOTraversal() const {
  return getRPOTraversal(entry_block);
}

std::vector<BasicBlock*> CFG::getRPOTraversal(BasicBlock* start) {
  auto traversal = getPostOrderTraversal(start);
  std::reverse(traversal.begin(), traversal.end());
  return traversal;
}

std::vector<BasicBlock*> CFG::getPostOrderTraversal() const {
  return getPostOrderTraversal(entry_block);
}

std::vector<BasicBlock*> CFG::getPostOrderTraversal(BasicBlock* start) {
  std::vector<BasicBlock*> traversal;
  if (start == nullptr) {
    return traversal;
  }
  std::unordered_set<BasicBlock*> visited;
  postorder_traverse(start, &traversal, &visited);
  return traversal;
}

const BasicBlock* CFG::getBlockById(int id) const {
  for (auto& block : blocks) {
    if (block.id == id) {
      return &block;
    }
  }
  return nullptr;
}

size_t CFG::numBlocks() const {
  return blocks.size();
}

size_t CFG::numInstrs() const {
  size_t result = 0;
  for (const auto& block : blocks) {
    result += block.size();
  }
  return result;
}

} // namespace cinderx::jit::hir
