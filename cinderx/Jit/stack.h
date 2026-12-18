// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/log.h"

#include <initializer_list>
#include <utility>
#include <vector>

namespace cinderx::jit {

template <class T>
class Stack {
 public:
  Stack() = default;
  explicit Stack(std::initializer_list<T> l) : stack_(l) {}

  T pop() {
    JIT_THROW_IF(stack_.empty(), "Can't pop from empty stack");
    T result = std::move(stack_.back());
    stack_.pop_back();
    return result;
  }

  void discard(std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      pop();
    }
  }

  const T& top(std::size_t idx = 0) const {
    checkDepth(idx + 1);
    return at(size() - idx - 1);
  }

  void topPut(std::size_t idx, const T& value) {
    checkDepth(idx + 1);
    atPut(size() - idx - 1, value);
  }

  void push(const T& value) {
    stack_.push_back(value);
  }

  bool isEmpty() const {
    return stack_.empty();
  }

  void clear() {
    stack_.clear();
  }

  T& at(std::size_t idx) {
    checkIndex(idx);
    return stack_[idx];
  }

  const T& at(std::size_t idx) const {
    checkIndex(idx);
    return stack_[idx];
  }

  void atPut(std::size_t idx, const T& value) {
    checkIndex(idx);
    stack_[idx] = value;
  }

  const T& peek(size_t idx) const {
    checkDepth(idx);
    return at(size() - idx);
  }

  std::size_t size() const {
    return stack_.size();
  }

  bool operator==(const Stack& other) const = default;

  auto begin() {
    return stack_.begin();
  }

  auto end() {
    return stack_.end();
  }

  auto begin() const {
    return stack_.begin();
  }

  auto end() const {
    return stack_.end();
  }

 private:
  // Depths and indices can come from bytecode operands, so fail the compile
  // instead of reading out of bounds.
  void checkDepth(std::size_t depth) const {
    JIT_THROW_IF(
        depth == 0 || depth > stack_.size(),
        "Stack depth {} out of range for stack of size {}",
        depth,
        stack_.size());
  }

  void checkIndex(std::size_t idx) const {
    JIT_THROW_IF(
        idx >= stack_.size(),
        "Stack index {} out of range for stack of size {}",
        idx,
        stack_.size());
  }

  std::vector<T> stack_;
};

} // namespace cinderx::jit
