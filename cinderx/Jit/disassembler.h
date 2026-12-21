// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <ostream>

namespace cinderx::jit {

class Symbolizer;

struct Disassembler {
  Disassembler(Symbolizer* symbolizer, const char* buf, size_t size);

  // Disassemble a single instruction. Returns false at the end or on error.
  bool disassembleOne(std::ostream& os);

  // Disassemble the entire buffer.
  void disassembleAll(std::ostream& os);

  // Get the address the disassembler is currently pointing at.
  const char* cursor() const;

  void setPrintAddr(bool print);
  void setPrintInstBytes(bool print);

#ifdef ENABLE_DISASSEMBLER
 private:
  const char* const buf_;
  size_t start_{0};
  size_t const size_;
  Symbolizer* symbolizer_;
  size_t addr_len_{16};
  bool print_addr_{true};
  bool print_instr_bytes_{true};

  size_t disassemblerHandle();
  bool disassemble(std::ostream& os, size_t handle);
#endif
};

} // namespace cinderx::jit
