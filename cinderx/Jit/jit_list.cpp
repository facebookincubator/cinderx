// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/jit_list.h"

#include "cinderx/Common/log.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/threaded_compile.h"

#include <charconv>
#include <fstream>
#include <stdexcept>
#include <string>

namespace cinderx::jit {

std::unique_ptr<JITList> JITList::create() {
  JIT_DCHECK(
      !ThreadedCompileContext::compileRunning(), "unexpected multithreading");
  auto qualnames = Ref<>::steal(PyDict_New());
  if (qualnames == nullptr) {
    return nullptr;
  }
  auto name_file_line_no = Ref<>::steal(PyDict_New());
  if (name_file_line_no == nullptr) {
    return nullptr;
  }

  return std::unique_ptr<JITList>(
      new JITList(std::move(qualnames), std::move(name_file_line_no)));
}

void JITList::parseFile(const char* filename) {
  std::ifstream fstream(filename);
  if (!fstream) {
    throw std::runtime_error{
        fmt::format("Unable to open JIT list file {}", filename)};
  }

  int lineno = 1;
  for (std::string line; getline(fstream, line);) {
    if (!parseLine(line)) {
      throw std::runtime_error{fmt::format(
          "Error while parsing line {} in JIT list file {}", lineno, filename)};
    }
    lineno++;
  }
}

bool JITList::parseLine(std::string_view line) {
  // Leading and trailing whitespace is ignored.
  auto is_whitespace = [](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
        c == '\f';
  };
  while (!line.empty() && is_whitespace(line.front())) {
    line.remove_prefix(1);
  }
  while (!line.empty() && is_whitespace(line.back())) {
    line.remove_suffix(1);
  }

  if (line.empty() || line.starts_with('#')) {
    return true;
  }
  auto atpos = line.find('@');
  if (atpos == std::string_view::npos) {
    auto cln_pos = line.find(':');
    if (cln_pos == std::string_view::npos) {
      return false;
    }
    std::string_view mod = line.substr(0, cln_pos);
    std::string_view qualname = line.substr(cln_pos + 1);
    return addEntryFunc(mod, qualname);
  }

  std::string_view name = line.substr(0, atpos);
  std::string_view loc_str = line.substr(atpos + 1);
  auto cln_pos = loc_str.rfind(':');
  if (cln_pos == std::string_view::npos) {
    return false;
  }
  std::string_view file = loc_str.substr(0, cln_pos);
  std::string_view file_line = loc_str.substr(cln_pos + 1);
  return addEntryCode(name, file, file_line);
}

bool JITList::addEntryFunc(BorrowedRef<> module_name, BorrowedRef<> qualname) {
  JIT_DCHECK(
      !ThreadedCompileContext::compileRunning(), "unexpected multithreading");
  auto qualname_set = Ref<>::create(PyDict_GetItem(qualnames_, module_name));
  if (qualname_set == nullptr) {
    qualname_set = Ref<>::steal(PySet_New(nullptr));
    if (qualname_set == nullptr) {
      return false;
    }
    if (PyDict_SetItem(qualnames_, module_name, qualname_set) < 0) {
      return false;
    }
  }
  return PySet_Add(qualname_set, qualname) == 0;
}

bool JITList::addEntryFunc(
    std::string_view module_name,
    std::string_view qualname) {
  JIT_DCHECK(
      !ThreadedCompileContext::compileRunning(), "unexpected multithreading");
  Ref<> mn_obj = stringAsUnicode(module_name);
  if (mn_obj == nullptr) {
    return false;
  }
  Ref<> qn_obj = stringAsUnicode(qualname);
  if (qn_obj == nullptr) {
    return false;
  }
  return addEntryFunc(mn_obj, qn_obj);
}

bool JITList::addEntryCode(
    BorrowedRef<> name,
    BorrowedRef<> file,
    BorrowedRef<> line_no) {
  JIT_DCHECK(
      !ThreadedCompileContext::compileRunning(), "unexpected multithreading");
  auto file_set = Ref<>::create(PyDict_GetItem(name_file_line_no_, name));
  if (file_set == nullptr) {
    file_set = Ref<>::steal(PyDict_New());
    if (file_set == nullptr) {
      return false;
    }
    if (PyDict_SetItem(name_file_line_no_, name, file_set) < 0) {
      return false;
    }
  }
  auto line_set = Ref<>::create(PyDict_GetItem(file_set, file));
  if (line_set == nullptr) {
    line_set = Ref<>::steal(PySet_New(nullptr));
    if (line_set == nullptr) {
      return false;
    }
    if (PyDict_SetItem(file_set, file, line_set) < 0) {
      return false;
    }
  }
  return PySet_Add(line_set, line_no) == 0;
}

bool JITList::addEntryCode(
    std::string_view name,
    std::string_view file,
    std::string_view line_no_str) {
  JIT_DCHECK(
      !ThreadedCompileContext::compileRunning(), "unexpected multithreading");
  Ref<> name_obj = stringAsUnicode(name);
  if (name_obj == nullptr) {
    return false;
  }
  Ref<> file_obj = stringAsUnicode(file);
  if (file_obj == nullptr) {
    return false;
  }
  Ref<> basename_obj = pathBasename(file_obj);
  if (basename_obj == nullptr) {
    return false;
  }

  long line_no = 0;
  auto result =
      std::from_chars(&line_no_str.front(), (&line_no_str.back()) + 1, line_no);
  if (result.ec != std::errc{}) {
    return false;
  }

  auto line_no_obj = Ref<>::steal(PyLong_FromLong(line_no));
  if (line_no_obj == nullptr) {
    return false;
  }
  return addEntryCode(name_obj, basename_obj, line_no_obj);
}

int JITList::lookupFunc(BorrowedRef<PyFunctionObject> func) const {
  BorrowedRef<PyCodeObject> code =
      reinterpret_cast<PyCodeObject*>(func->func_code);
  if (lookupCode(code) == 1) {
    return 1;
  }
  return lookupName(
      ftAtomicLoadPtrAcquire(func->func_module),
      ftAtomicLoadPtrAcquire(func->func_qualname));
}

int JITList::lookupCode(BorrowedRef<PyCodeObject> code) const {
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(),
      "JIT list read requires shared-data access");

  auto name =
      Ref<>::create(code->co_qualname ? code->co_qualname : code->co_name);
  Ref<> file = pathBasename(code->co_filename);
  if (file == nullptr) {
    return 0;
  }

  BorrowedRef<> file_set = PyDict_GetItemWithError(name_file_line_no_, name);
  if (file_set == nullptr) {
    return 0;
  }
  BorrowedRef<> line_set = PyDict_GetItemWithError(file_set, file);
  if (line_set == nullptr) {
    return 0;
  }

  if (!getConfig().jit_list.match_line_numbers) {
    return 1;
  }

  Ref<> line_no = Ref<>::steal(PyLong_FromLong(code->co_firstlineno));
  return PySet_Contains(line_set, line_no);
}

int JITList::lookupName(BorrowedRef<> module_name, BorrowedRef<> qualname)
    const {
  if (module_name == nullptr) {
    return 0;
  }

  // Check for an exact module:qualname match.
  BorrowedRef<> name_set = PyDict_GetItemWithError(qualnames_, module_name);
  return name_set != nullptr ? PySet_Contains(name_set, qualname) : 0;
}

Ref<> JITList::getList() const {
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(),
      "JIT list read requires shared-data access");
  return Ref<>::steal(
      PyTuple_Pack(2, qualnames_.get(), name_file_line_no_.get()));
}

std::unique_ptr<WildcardJITList> WildcardJITList::create() {
  JIT_DCHECK(
      !ThreadedCompileContext::compileRunning(), "unexpected multithreading");
  auto qualnames = Ref<>::steal(PyDict_New());
  if (qualnames == nullptr) {
    return nullptr;
  }

  Ref<> wildcard = stringAsUnicode("*");
  if (wildcard == nullptr) {
    return nullptr;
  }

  return std::unique_ptr<WildcardJITList>(
      new WildcardJITList(std::move(wildcard), std::move(qualnames)));
}

Ref<> JITList::pathBasename(BorrowedRef<> path) const {
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(),
      "JIT list read requires shared-data access");
  Py_ssize_t len = PyUnicode_GetLength(path);
  if (len < 0) {
    return nullptr;
  }
  // Find the last path separator, treating both '/' and '\\' (Windows) as
  // separators. The basename is everything after it.
  Py_ssize_t slash = PyUnicode_FindChar(path, '/', 0, len, -1);
  if (slash == -2) {
    return nullptr;
  }
  Py_ssize_t backslash = PyUnicode_FindChar(path, '\\', 0, len, -1);
  if (backslash == -2) {
    return nullptr;
  }
  Py_ssize_t sep = slash > backslash ? slash : backslash;
  return Ref<>::steal(PyUnicode_Substring(path, sep + 1, len));
}

bool WildcardJITList::addEntryFunc(
    std::string_view module_name,
    std::string_view qualname) {
  // *:* is invalid.
  return (module_name != "*" || qualname != "*") &&
      JITList::addEntryFunc(module_name, qualname);
}

int WildcardJITList::lookupName(
    BorrowedRef<> module_name,
    BorrowedRef<> qualname) const {
  // Check for an exact match
  if (int st = JITList::lookupName(module_name, qualname); st != 0) {
    return st;
  }

  // Check if all functions in the module are enabled
  if (int st = JITList::lookupName(module_name, wildcard_); st != 0) {
    return st;
  }

  // Check if the qualname is unconditionally enabled
  if (int st = JITList::lookupName(wildcard_, qualname); st != 0) {
    return st;
  }

  // Check if we've wildcarded the instance method
  Py_ssize_t len = PyUnicode_GetLength(qualname);
  Py_ssize_t idx = PyUnicode_FindChar(qualname, '.', 0, len, -1);
  if (idx == -1) {
    // Not an instance method
    return 0;
  } else if (idx == -2) {
    // Error ocurred
    return -1;
  }

  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(),
      "JIT list read requires shared-data access");
  auto func_name = Ref<>::steal(PyUnicode_Substring(qualname, idx + 1, len));
  if (func_name == nullptr) {
    return -1;
  }
  auto query = Ref<>::steal(PyUnicode_FromFormat("*.%U", func_name.get()));
  if (query == nullptr) {
    return -1;
  }

  // Check if the instance method is unconditionally enabled
  if (int st = JITList::lookupName(wildcard_, query); st != 0) {
    return st;
  }

  // Check if the instance method is enabled in the module
  if (int st = JITList::lookupName(module_name, query); st != 0) {
    return st;
  }

  return 0;
}

} // namespace cinderx::jit
