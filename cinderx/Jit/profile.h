// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/containers.h"
#include "cinderx/Jit/bytecode_offsets.h"
#include "cinderx/Jit/hir/type.h"
#include "cinderx/Jit/inline_cache.h"

#include <algorithm>
#include <compare>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace cinderx::jit {

// The key we use to identify a profile entry in a profile. Currently this
// is just the code and offset which allows accounting for functions inlined
// on a previous compile but doesn't allow us to account for the same function
// being inlined in different positions with different types.
struct ProfileLocation {
  BorrowedRef<PyCodeObject> code;
  BCOffset bytecode_offset;

  auto operator<=>(const ProfileLocation&) const = default;
};

} // namespace cinderx::jit

template <>
struct std::hash<cinderx::jit::ProfileLocation> {
  size_t operator()(const cinderx::jit::ProfileLocation& loc) const noexcept {
    std::hash<cinderx::BorrowedRef<PyCodeObject>> code_hasher;
    std::hash<cinderx::jit::BCOffset> offset_hasher;
    return cinderx::combineHash(
        code_hasher(loc.code), offset_hasher(loc.bytecode_offset));
  }
};

namespace cinderx::jit {

struct BinaryOpProfile {
  hir::Type left_type, right_type, res_type;

  bool operator==(const BinaryOpProfile&) const = default;
};

// Profile feedback from a Compare inline cache. Mirrors
// BinaryOpProfile: operand types plus the result type (always bool
// for comparisons).
struct CompareProfile {
  hir::Type left_type, right_type, res_type;

  bool operator==(const CompareProfile&) const = default;
};

// Profile feedback from a ToBool inline cache: the operand type observed
// plus the result type (always bool). When the cache fell back to its
// generic path (kGeneric), no single operand type was observed: generic
// is true and operand_type is TObject, meaning the site must be compiled
// generically rather than guarded on any one type.
struct ToBoolProfile {
  hir::Type operand_type, res_type;
  bool generic{false};

  bool operator==(const ToBoolProfile&) const = default;
};

// Profile feedback from a LoadAttr or LoadMethod inline cache. LoadMethod
// caches only use the receiver type (and the polymorphic marker); kind is
// unset for them.
struct LoadAttrProfile {
  // Borrowed reference to the receiver type, present only when the cache
  // observed a single receiver type. The owning reference lives in Profile's
  // owned set, keeping the type alive until the recompilation consumes the
  // profile. For class-receiver entries this is
  // the class itself rather than Py_TYPE(receiver); see kind.
  BorrowedRef<PyTypeObject> receiver_type;
  // Kind of attribute access observed, present only when the cache observed a
  // single entry.
  std::optional<AttributeMutator::Kind> kind;
  // True when the cache observed more than one entry.
  bool polymorphic{false};
  // The module itself for module entries, null otherwise. The owning
  // reference lives in Profile's owned set.
  BorrowedRef<> receiver_module;

  bool operator==(const LoadAttrProfile&) const = default;
};

// Profile feedback from a StoreAttr inline cache.
struct StoreAttrProfile {
  // Borrowed reference to the receiver type, present only when the cache
  // observed a single receiver type. The owning reference lives in Profile's
  // owned set.
  BorrowedRef<PyTypeObject> receiver_type;
  // Kind of attribute access observed, present only when the cache observed a
  // single entry.
  std::optional<AttributeMutator::Kind> kind;
  // True when the cache observed more than one entry.
  bool polymorphic{false};

  bool operator==(const StoreAttrProfile&) const = default;
};

// The various types of entries that can be contained in a profile. Entries
// hold borrowed references so they can be recorded in HIR and in the
// collector's secondary entries without the GIL; the type is kept alive by
// the originating profile during compilation and by CodeRuntime references
// afterwards, and snapshot() takes owning references for the new profile's
// owned set with the GIL held.
using ProfileEntry = std::variant<
    BinaryOpProfile,
    CompareProfile,
    ToBoolProfile,
    LoadAttrProfile,
    StoreAttrProfile>;

// Invokes func once with each Python object borrowed by entry that must be
// kept alive while the entry is in use. Entries hold borrowed references so
// they can be recorded without the GIL; the caller owns taking a strong
// reference, e.g. into Profile's owned set or into the CodeRuntime.
template <typename F>
void collectProfileEntryRefs(const ProfileEntry& entry, F&& func) {
  if (const auto* load_attr = std::get_if<LoadAttrProfile>(&entry)) {
    if (load_attr->receiver_type != nullptr) {
      func(BorrowedRef<>(load_attr->receiver_type.getObj()));
    }
    if (load_attr->receiver_module != nullptr) {
      func(load_attr->receiver_module);
    }
  } else if (const auto* store_attr = std::get_if<StoreAttrProfile>(&entry)) {
    if (store_attr->receiver_type != nullptr) {
      func(BorrowedRef<>(store_attr->receiver_type.getObj()));
    }
  }
}

// A snapshot of the profiling information for a CompiledFunction that can
// be used during re-compilation.
struct Profile {
  Profile() = default;

  explicit Profile(
      std::unordered_map<ProfileLocation, ProfileEntry>&& entries,
      std::unordered_set<Ref<>>&& owned_refs = {},
      std::unordered_set<ProfileLocation>&& deopted = {})
      : entries_(std::move(entries)),
        owned_refs_(std::move(owned_refs)),
        deopted_(std::move(deopted)) {
    for (const auto& entry : entries_) {
      codes_.insert(entry.first.code);
    }
  }

  template <typename T>
  const T* find(const ProfileLocation& location) const {
    if (deopted_.contains(location)) {
      return nullptr;
    }
    auto code_entries = entries_.find(location);
    if (code_entries == entries_.end()) {
      return nullptr;
    }
    return std::get_if<T>(&code_entries->second);
  }

  template <typename T>
  const T* find(BorrowedRef<PyCodeObject> code, BCOffset offset) const {
    return find<T>(ProfileLocation{code, offset});
  }

  const std::unordered_map<ProfileLocation, ProfileEntry>& entries() const {
    return entries_;
  }

  // True when the profile carries an entry for any location in this code
  // object.
  bool containsCode(BorrowedRef<PyCodeObject> code) const {
    return codes_.contains(code);
  }

  // Fold another profile's entries in. Where both describe the same location
  // this profile's entry wins: it came from the compilation being profiled,
  // while the other is only a stand-in for a location that compilation never
  // saw.
  void merge(Profile&& other) {
    deopted_.insert(other.deopted_.begin(), other.deopted_.end());
    entries_.merge(other.entries_);
    owned_refs_.merge(other.owned_refs_);
    // Union rather than only the moved-in entries: a key that stayed behind
    // collided with one of ours, which by definition names a code object we
    // already have.
    codes_.insert(other.codes_.begin(), other.codes_.end());
    // A location deopted on either side stays dead: merging a callee profile
    // must not resurrect an entry the outer deopt already invalidated, and
    // vice versa.
    for (const auto& location : deopted_) {
      entries_.erase(location);
    }
  }

  bool isDeopted(const ProfileLocation& location) const {
    return deopted_.contains(location);
  }

  const std::unordered_set<ProfileLocation>& deoptedLocations() const {
    return deopted_;
  }

 private:
  std::unordered_map<ProfileLocation, ProfileEntry> entries_;
  // Owning references for the borrowed pointers in entries_. Entries hold
  // BorrowedRefs so they can be copied without the GIL during compilation;
  // this set keeps the referents alive until the recompilation consumes the
  // profile.
  std::unordered_set<Ref<>> owned_refs_;
  // Locations whose profile guards deopted. find() returns nullptr for these
  // even if `entries_` still holds them (e.g. re-merged from a callee
  // profile), forcing the site to re-profile instead of re-specializing.
  std::unordered_set<ProfileLocation> deopted_;
  // Code objects appearing in `entries_`, so the inliner can ask whether a
  // callee is covered without walking every location.  Borrowed, like the
  // references in the keys they come from.
  std::unordered_set<BorrowedRef<PyCodeObject>> codes_;
};

using ProfileSource = std::variant<
    BinaryOpCache*,
    CompareCache*,
    ToBoolCache*,
    ContainsCache*,
    LoadAttrCache*,
    LoadMethodCache*,
    StoreAttrCache*>;

// Snapshots the profiling information for a CompiledFunction. The collector
// gets seeded with the caches associated with a CompiledFunction during
// compilation and gets stored with the CompiledFunctionData. When we re-compile
// this will extract all of the collected profiling information to enable
// further specialization.
class ProfileCollector {
 public:
  // Register a live inline cache for a location. Templated over the cache
  // type so new cache kinds only extend ProfileSource; the variant
  // conversion below rejects anything else.
  template <typename CacheT>
  void add(BorrowedRef<PyCodeObject> code, BCOffset offset, CacheT* cache) {
#ifndef ENABLE_PREFORK_MODEL
    std::lock_guard<std::mutex> guard(mutex_);
    entries_[ProfileLocation(code, offset)].emplace_back(cache);
#endif
  }
  // Record a profile used in a re-compile where we're not necessarily
  // emitting an inline cache.
  void add(ProfileLocation location, ProfileEntry payload);
  // Snapshot the observed inline-cache states. Free-threaded builds only
  // snapshot binary-op, comparison and to-bool feedback. Other builds require
  // the GIL: profiling attribute/method caches takes strong references to
  // types.
  Profile snapshot() const;
  // Record a profile guard failure and invalidate its live and carried
  // feedback. Snapshots suppress the location even if stale callee feedback
  // is merged later; unknown locations are still recorded. Returns the updated
  // count, or zero when profiling is disabled in prefork builds.
  uint32_t recordGuardFailure(const ProfileLocation& location);
  // Generation-local count, independent of diagnostic deopt statistics.
  uint32_t guardFailureCount(const ProfileLocation& location) const;
  // Invalidate feedback without recording a guard failure.
  void remove(const ProfileLocation& location);
  // Whether feedback for a location has been invalidated.
  bool isRemoved(const ProfileLocation& location) const;

 private:
  FRIEND_TEST(RecompileBackgroundTest, GuardFailureCountsSaturate);
#ifndef ENABLE_PREFORK_MODEL
  std::unordered_map<ProfileLocation, std::vector<ProfileSource>> entries_;
  // Secondary entries: payloads carried forward from the previous profile.
  // A location may be reached more than once (e.g. the same bytecode offset
  // via multiple inlined ProfileUseTypes), so each location accumulates
  // every carried payload; snapshot() merges them with the same semantics
  // as live caches.
  std::unordered_map<ProfileLocation, std::vector<ProfileEntry>>
      secondary_entries_;
  // Keys identify invalidated locations; counts belong to this generation
  // and are not carried into profile snapshots.
  UnorderedMap<ProfileLocation, uint32_t> guard_failure_counts_;
  // A guard can deopt on one thread while another snapshots for a recompile.
  mutable std::mutex mutex_;
#endif
};

} // namespace cinderx::jit
