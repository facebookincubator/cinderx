// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/jit_flag_processor.h"

#include "cinderx/Common/log.h"

#include <fmt/format.h>

#include <memory>
#include <sstream>
#include <string>

namespace cinderx::jit {

constexpr std::string_view indent1 = "         ";
constexpr std::string_view indent2 = "             ";
constexpr size_t line_length = 80 - indent1.size();

// Parse a nonnegative integer option value into `value`.  An empty value means
// 1 (see the `-X foo` convention in the callers below).  Returns false for
// anything else that is not a nonnegative integer.
bool parseNonNegativeSizeT(const std::string& flag_value, size_t& value) {
  if (flag_value.empty()) {
    value = 1;
    return true;
  }
  size_t first = flag_value.find_first_not_of(" \t\n\v\f\r");
  if (first != std::string::npos && flag_value[first] == '-') {
    return false;
  }
  size_t pos = 0;
  try {
    value = std::stoull(flag_value, &pos);
  } catch (const std::exception&) {
    return false;
  }
  // stoull() stops at the first unparseable character; anything other than
  // trailing whitespace after the digits makes the value invalid.
  return flag_value.find_first_not_of(" \t\n\v\f\r", pos) == std::string::npos;
}

bool FlagProcessor::hasOptions() {
  return options_.size() > 0;
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    const std::function<void()>& callback,
    const std::string& flag_description) {
  return addOption(
      cmdline_flag,
      environment_variable,
      [=](const std::string&) { callback(); },
      flag_description);
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    const std::function<void(size_t)>& callback,
    const std::string& flag_description) {
  assert(!cmdline_flag.empty());
  assert(!flag_description.empty());

  std::function<void(const std::string&)> size_t_callback =
      [=](const std::string& flag_value) {
        // The callback only gets called for empty X-options, not empty
        // environment variables. This makes `-X foo` equivalent to `-X foo=1`,
        // but `PYTHONFOO=` is not equivalent to `PYTHONFOO=1`.
        size_t value;
        if (!parseNonNegativeSizeT(flag_value, value)) {
          JIT_LOG(
              "Invalid unsigned long value for {}/{}: {}",
              cmdline_flag,
              environment_variable,
              flag_value);
          return;
        }
        // Callback might raise an exception, that gets passed to the caller.
        callback(value);
      };

  return addOption(
      cmdline_flag, environment_variable, size_t_callback, flag_description);
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    const std::function<void(const std::string&)>& callback,
    const std::string& flag_description) {
  assert(!cmdline_flag.empty());
  assert(!flag_description.empty());

  auto option = std::make_unique<Option>(
      cmdline_flag, environment_variable, callback, flag_description);
  Option& optref = *option;

  options_.push_back(std::move(option));

  return optref;
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    std::string& variable_to_bind_to,
    const std::string& flag_description) {
  std::function<void(const std::string&)> setter =
      [&variable_to_bind_to](const std::string& flag_value) {
        variable_to_bind_to = flag_value;
      };
  return addOption(
      cmdline_flag, environment_variable, setter, flag_description);
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    bool& variable_to_bind_to,
    const std::string& flag_description) {
  std::function<void(size_t)> setter =
      [&variable_to_bind_to](size_t flag_value) {
        variable_to_bind_to = static_cast<bool>(flag_value);
      };
  return addOption(
      cmdline_flag, environment_variable, setter, flag_description);
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    int& variable_to_bind_to,
    const std::string& flag_description) {
  std::function<void(size_t)> setter =
      [&variable_to_bind_to](size_t flag_value) {
        variable_to_bind_to = static_cast<int>(flag_value);
      };
  return addOption(
      cmdline_flag, environment_variable, setter, flag_description);
}

Option& FlagProcessor::addOption(
    const std::string& cmdline_flag,
    const std::string& environment_variable,
    size_t& variable_to_bind_to,
    const std::string& flag_description) {
  std::function<void(const std::string&)> setter =
      [=, &variable_to_bind_to](const std::string& flag_value) {
        // The callback only gets called for empty X-options, not empty
        // environment variables. This makes `-X foo` equivalent to `-X
        // foo=1`, but `PYTHONFOO=` is not equivalent to `PYTHONFOO=1`.
        size_t value;
        if (!parseNonNegativeSizeT(flag_value, value)) {
          JIT_LOG(
              "Invalid unsigned long value for {}/{}: {}",
              cmdline_flag,
              environment_variable,
              flag_value);
          return;
        }
        variable_to_bind_to = value;
      };
  return addOption(
      cmdline_flag, environment_variable, setter, flag_description);
}

bool FlagProcessor::canHandle(std::string_view option_name) {
  for (auto const& option : options_) {
    if (option->cmdline_flag == option_name) {
      return true;
    }
  }
  return false;
}

bool FlagProcessor::hasHandled(std::string_view option_name) {
  for (auto const& option : options_) {
    if (option->cmdline_flag == option_name) {
      return option->handled;
    }
  }
  return false;
}

void FlagProcessor::setFlags(PyObject* cmdline_args) {
  if (cmdline_args == nullptr) {
    return;
  }
  for (auto& option : options_) {
    option->handled = false;

    // Check if option is specified in the command line arguments.
    std::string found;
    if (handleCliFlag(*option, cmdline_args)) {
      found = option->cmdline_flag;
    }
    if (PyErr_Occurred()) {
      return;
    }

    // Otherwise check to see if it can be found via an environment variable.
    if (found.empty() && handleEnvVar(*option)) {
      found = option->environment_variable;
    }
    if (PyErr_Occurred()) {
      return;
    }

    if (!found.empty()) {
      option->handled = true;

      // Log everything but skip the debug option itself.
      if (option->cmdline_flag != "cinderx-jit-debug") {
        // Use overridden debug message if it's been defined.
        std::string_view msg = option->debug_message.empty()
            ? option->flag_description
            : option->debug_message;
        JIT_DLOG("{} has been specified - {}", found, msg);
      }
    }
  }

  // Check for unrecognized "-X cinderx-jit..." options.
  PyObject* key;
  PyObject* value;
  for (Py_ssize_t pos = 0; PyDict_Next(cmdline_args, &pos, &key, &value);) {
    if (!PyUnicode_Check(key)) {
      continue;
    }
    const char* raw_option = PyUnicode_AsUTF8(key);
    if (raw_option == nullptr) {
      // On POSIX, CPython can preserve undecodable argv bytes as surrogates.
      if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) {
        return;
      }
      PyErr_Clear();
      continue;
    }
    std::string_view option = raw_option;
    if (option.starts_with("cinderx-jit") && !canHandle(option)) {
      JIT_LOG("Warning: JIT cannot handle X-option {}", option);
    }
  }
}

bool FlagProcessor::handleCliFlag(
    const Option& option,
    BorrowedRef<> cmdline_args) {
  const char* flag = option.cmdline_flag.c_str();
  auto key = Ref<>::steal(PyUnicode_FromString(flag));
  if (key == nullptr) {
    return false;
  }

  // Check if option is specified in the command line arguments.
  BorrowedRef<> resolves_to = PyDict_GetItemWithError(cmdline_args, key);

  // If it wasn't found, try the old school "-X jit-..." scheme.
  if (resolves_to == nullptr && !PyErr_Occurred()) {
    constexpr std::string_view prefix = "cinderx-";
    std::string_view flag_view = flag;
    if (flag_view.starts_with(prefix)) {
      flag_view.remove_prefix(prefix.size());
      // This is safe because the string view is still NUL-terminated.
      key = Ref<>::steal(PyUnicode_FromString(flag_view.data()));
      if (key == nullptr) {
        return false;
      }
      resolves_to = PyDict_GetItemWithError(cmdline_args, key);
    }
  }

  if (resolves_to != nullptr) {
    const char* resolved =
        PyUnicode_Check(resolves_to) ? PyUnicode_AsUTF8(resolves_to) : "";
    if (resolved == nullptr) {
      return false;
    }
    option.callback_on_match(resolved);
    return true;
  }

  return false;
}

bool FlagProcessor::handleEnvVar(const Option& option) {
  const std::string& var_name = option.environment_variable;
  if (var_name.empty()) {
    return false;
  }

  const char* env_val = Py_GETENV(var_name.c_str());
  if (env_val != nullptr && env_val[0] != '\0') {
    option.callback_on_match(env_val);
    return true;
  }

  // Didn't find it under the "CINDERX_JIT_..." naming scheme, try the
  // old-school "PYTHONJIT..." scheme.
  std::string old_var_name = option.environment_variable;
  const std::string_view prefix = "CINDERX_JIT";
  if (old_var_name.starts_with(prefix)) {
    old_var_name.replace(0, prefix.size(), "PYTHONJIT");
  }
  std::erase(old_var_name, '_');

  env_val = Py_GETENV(old_var_name.c_str());
  if (env_val != nullptr && env_val[0] != '\0') {
    option.callback_on_match(env_val);
    return true;
  }

  return false;
}

// split long lines into many, but only cut on whitespace
static std::string multi_line_split_(const std::string& src_string) {
  std::vector<std::string> temp_result(1);

  std::stringstream stm(src_string);

  std::string word;
  bool addIndent = false;
  while (stm >> word) {
    if (addIndent) {
      temp_result.emplace_back(indent2);
    }

    if ((temp_result.back().size() + word.size()) <= line_length) {
      temp_result.back() += word + ' ';
      addIndent = false;
    } else {
      temp_result.push_back(word + "\n");
      addIndent = true;
    }
  }

  temp_result.back().pop_back();
  std::string result;
  for (const auto& item : temp_result) {
    result += item;
  }
  return result;
}

std::string Option::getFormatted(std::string left_hand_side) {
  if (!flag_param_name.empty()) {
    return fmt::format("{}=<{}>", left_hand_side, flag_param_name);
  }
  return left_hand_side;
}

std::string Option::getFormattedCmdlineFlag() {
  return getFormatted(cmdline_flag);
}

std::string Option::getFormattedEnvironmentVariable() {
  return environment_variable.empty() ? "" : getFormatted(environment_variable);
}

std::string FlagProcessor::jitXOptionHelpMessage() {
  std::string ret =
      "-X opt : set Cinder JIT-specific option. The following options are "
      "available:\n\n";
  for (auto const& option : options_) {
    if (!option->hidden_flag) {
      std::string fmt_env_var =
          option->getFormattedEnvironmentVariable().empty()
          ? ""
          : fmt::format("; also {}", option->getFormattedEnvironmentVariable());
      ret += indent1;
      ret += multi_line_split_(
                 fmt::format(
                     "-X {}: {}{}\n",
                     option->getFormattedCmdlineFlag(),
                     option->flag_description,
                     fmt_env_var)) +
          "\n";
    }
  }
  return ret;
}

} // namespace cinderx::jit
