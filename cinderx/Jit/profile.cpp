// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/profile.h"

#include <limits>
#include <optional>

using namespace cinderx::jit::hir;

namespace cinderx::jit {

namespace {

std::optional<ProfileEntry> binaryOpPayload(const BinaryOpCache& cache) {
  const BinaryOpCache::BinarySpecialization specialization =
      cache.specializedTypes();
  const std::optional<Type> left_type =
      specializedTypeToHirType(specialization.lhs);
  const std::optional<Type> right_type =
      specializedTypeToHirType(specialization.rhs);
  const std::optional<Type> res = specializedTypeToHirType(specialization.ret);
  if (!left_type.has_value() || !right_type.has_value()) {
    return std::nullopt;
  }
  return BinaryOpProfile{
      *left_type, *right_type, res.has_value() ? *res : TObject};
}

std::optional<ProfileEntry> comparePayload(const CompareCache& cache) {
  const CompareCache::CompareSpecialization specialization =
      cache.specializedTypes();
  const std::optional<Type> left_type =
      specializedTypeToHirType(specialization.lhs);
  const std::optional<Type> right_type =
      specializedTypeToHirType(specialization.rhs);
  const std::optional<Type> res = specializedTypeToHirType(specialization.ret);
  if (!left_type.has_value() || !right_type.has_value()) {
    return std::nullopt;
  }
  return CompareProfile{
      *left_type, *right_type, res.has_value() ? *res : TObject};
}

std::optional<ProfileEntry> toBoolPayload(const ToBoolCache& cache) {
  const SpecializedType specialized_type = cache.specializedType();
  if (specialized_type == SpecializedType::kUninitialized) {
    return std::nullopt;
  }
  if (specialized_type == SpecializedType::kGeneric) {
    // A generic cache observed operand types no single guard can cover.
    // Record that explicitly: returning nothing here would let the
    // recompile fall back to the interpreter's specialized opcode.
    return ToBoolProfile{TObject, TBool, true};
  }
  const std::optional<Type> operand_type =
      specializedTypeToHirType(specialized_type);
  if (!operand_type.has_value()) {
    return std::nullopt;
  }
  return ToBoolProfile{*operand_type, TBool};
}

// Profile feedback from a ContainsCache. The needle is never specialized,
// so only the container type is reported, as a CompareProfile: the HIR
// builder consumes it with the same profile-guard machinery as Compare.
// The result is always a bool.
std::optional<ProfileEntry> containsPayload(const ContainsCache& cache) {
  const ContainsCache::ContainsSpecialization specialization =
      cache.specializedTypes();
  // A cache that saw several container types reports an unspecialized
  // container, so the recompile leaves the site generic rather than falling
  // back to the interpreter's specialization of the bytecode.
  if (specialization.rhs == SpecializedType::kGeneric) {
    return CompareProfile{TObject, TObject, TBool};
  }
  const std::optional<Type> container_type =
      specializedTypeToHirType(specialization.rhs);
  if (!container_type.has_value()) {
    return std::nullopt;
  }
  return CompareProfile{TObject, *container_type, TBool};
}

std::optional<ProfileEntry> loadAttrPayload(const LoadAttrCache& cache) {
  const std::vector<LoadAttrCache::ProfiledEntry> entries =
      cache.profiledEntries();
  if (entries.empty()) {
    return std::nullopt;
  }
  if (entries.size() > 1) {
    return LoadAttrProfile{{}, std::nullopt, true};
  }
  const LoadAttrCache::ProfiledEntry& entry = entries.front();
  // Class-receiver entries store the class itself rather than
  // Py_TYPE(receiver); the kind tells the consumer to guard identity.
  return LoadAttrProfile{entry.type, entry.kind, false, entry.module};
}

// LoadMethod caches reuse LoadAttrProfile with no kind: only the receiver
// type (and the polymorphic marker) is meaningful for them.
std::optional<ProfileEntry> loadMethodPayload(const LoadMethodCache& cache) {
  const std::vector<LoadMethodCache::ProfiledEntry> entries =
      cache.profiledEntries();
  if (entries.empty()) {
    return std::nullopt;
  }
  if (entries.size() > 1) {
    return LoadAttrProfile{{}, std::nullopt, true};
  }
  const LoadMethodCache::ProfiledEntry& entry = entries.front();
  if (entry.is_type_receiver) {
    // Class receivers aren't specialized yet.
    return std::nullopt;
  }
  if (!entry.is_bound_method) {
    // Unbound entries (staticmethods, class variables, __getattr__ sentinels)
    // and class methods are not plain method calls on the receiver, so they
    // cannot be specialized as a receiver-type guard.
    return std::nullopt;
  }
  return LoadAttrProfile{entry.type, std::nullopt, false};
}

std::optional<ProfileEntry> storeAttrPayload(const StoreAttrCache& cache) {
  const std::vector<StoreAttrCache::ProfiledEntry> entries =
      cache.profiledEntries();
  if (entries.empty()) {
    return std::nullopt;
  }
  if (entries.size() > 1) {
    return StoreAttrProfile{{}, std::nullopt, true};
  }
  const StoreAttrCache::ProfiledEntry& entry = entries.front();
  return StoreAttrProfile{entry.type, entry.kind, false};
}

std::optional<ProfileEntry> cachePayload(const ProfileSource& source) {
  if (const auto* cache = std::get_if<BinaryOpCache*>(&source)) {
    return binaryOpPayload(**cache);
  }
  if (const auto* cache = std::get_if<CompareCache*>(&source)) {
    return comparePayload(**cache);
  }
  if (const auto* cache = std::get_if<ToBoolCache*>(&source)) {
    return toBoolPayload(**cache);
  }

  if (const auto* cache = std::get_if<ContainsCache*>(&source)) {
    return containsPayload(**cache);
  }
  if constexpr (kFreeThreadedBuild) {
    return std::nullopt;
  }
  if (const auto* cache = std::get_if<LoadAttrCache*>(&source)) {
    return loadAttrPayload(**cache);
  }
  if (const auto* cache = std::get_if<LoadMethodCache*>(&source)) {
    return loadMethodPayload(**cache);
  }
  if (const auto* cache = std::get_if<StoreAttrCache*>(&source)) {
    return storeAttrPayload(**cache);
  }
  return std::nullopt;
}
// Merge the payloads observed at one location by several inline caches (see
// ProfileCollector::add). Returns nullopt when the observations
// contradict each other and their kind has no polymorphic representation; the
// caller then drops the entry entirely.
// Takes the observations by mutable reference and moves the surviving payload
// out; the vector is not used afterwards.
std::optional<ProfileEntry> mergePayloads(std::vector<ProfileEntry>& observed) {
  JIT_DCHECK(!observed.empty(), "merging requires at least one observation");
  const ProfileEntry& first = observed.front();
  if (std::all_of(
          observed.begin(), observed.end(), [&](const ProfileEntry& entry) {
            return entry == first;
          })) {
    return std::move(observed.front());
  }
  if (std::holds_alternative<ToBoolProfile>(first)) {
    // Any generic observation means the site saw types no single guard
    // covers, so the merged profile must stay generic even if another
    // observation specialized.
    for (const ProfileEntry& entry : observed) {
      if (const auto* to_bool = std::get_if<ToBoolProfile>(&entry)) {
        if (to_bool->generic) {
          return ToBoolProfile{TObject, TBool, true};
        }
      }
    }
  }
  if (std::holds_alternative<LoadAttrProfile>(first)) {
    return LoadAttrProfile{{}, std::nullopt, true};
  }
  if (std::holds_alternative<StoreAttrProfile>(first)) {
    return StoreAttrProfile{{}, std::nullopt, true};
  }
  return std::nullopt;
}

// Take owning references for the borrowed pointers in a final entry, for
// Profile's owned set. Must be called with the GIL held.
void collectOwnedRefs(
    const ProfileEntry& entry,
    std::unordered_set<Ref<>>& owned) {
  collectProfileEntryRefs(entry, [&](BorrowedRef<> obj) {
    owned.insert(Ref<>::create(obj.get()));
  });
}

} // namespace

void ProfileCollector::add(ProfileLocation location, ProfileEntry payload) {
#ifndef ENABLE_PREFORK_MODEL
  std::lock_guard<std::mutex> guard(mutex_);
  secondary_entries_[std::move(location)].emplace_back(std::move(payload));
#endif
}

void ProfileCollector::remove(const ProfileLocation& location) {
#ifndef ENABLE_PREFORK_MODEL
  std::lock_guard<std::mutex> guard(mutex_);
  entries_.erase(location);
  secondary_entries_.erase(location);
  guard_failure_counts_.try_emplace(location, 0);
#endif
}

uint32_t ProfileCollector::recordGuardFailure(const ProfileLocation& location) {
#ifdef ENABLE_PREFORK_MODEL
  return 0;
#else
  std::lock_guard<std::mutex> guard(mutex_);
  entries_.erase(location);
  secondary_entries_.erase(location);
  uint32_t& count = guard_failure_counts_[location];
  if (count != std::numeric_limits<uint32_t>::max()) {
    count++;
  }
  return count;
#endif
}

uint32_t ProfileCollector::guardFailureCount(
    const ProfileLocation& location) const {
#ifdef ENABLE_PREFORK_MODEL
  return 0;
#else
  std::lock_guard<std::mutex> guard(mutex_);
  auto it = guard_failure_counts_.find(location);
  return it == guard_failure_counts_.end() ? 0 : it->second;
#endif
}

bool ProfileCollector::isRemoved(const ProfileLocation& location) const {
#ifdef ENABLE_PREFORK_MODEL
  // Nothing is tracked, so there is never anything left to remove.
  return true;
#else
  std::lock_guard<std::mutex> guard(mutex_);
  return guard_failure_counts_.contains(location);
#endif
}

Profile ProfileCollector::snapshot() const {
#ifdef ENABLE_PREFORK_MODEL
  return Profile{};
#else
  std::lock_guard<std::mutex> guard(mutex_);
  std::unordered_map<ProfileLocation, ProfileEntry> entries;
  // Populate the uses first; live caches below overwrite them.
  for (const auto& [location, sources] : secondary_entries_) {
    if (guard_failure_counts_.contains(location)) {
      continue;
    }
    std::vector<ProfileEntry> observed;
    observed.reserve(sources.size());
    for (const auto& source : sources) {
      if constexpr (kFreeThreadedBuild) {
        if (!std::holds_alternative<BinaryOpProfile>(source) &&
            !std::holds_alternative<CompareProfile>(source) &&
            !std::holds_alternative<ToBoolProfile>(source)) {
          continue;
        }
      }
      observed.push_back(source);
    }
    if (observed.empty()) {
      continue;
    }
    if (auto merged = mergePayloads(observed)) {
      entries.insert_or_assign(location, std::move(merged.value()));
    }
    // Contradictory carried payloads with no polymorphic representation emit
    // nothing, so the next compile stays generic.
  }
  for (const auto& [location, sources] : entries_) {
    if (guard_failure_counts_.contains(location)) {
      continue;
    }
    std::vector<ProfileEntry> observed;
    for (const auto& source : sources) {
      if (auto payload = cachePayload(source)) {
        observed.push_back(std::move(payload.value()));
      }
    }
    if (observed.empty()) {
      // Cold caches carry no new information; keep any carried payload.
      continue;
    }
    if (auto merged = mergePayloads(observed)) {
      entries.insert_or_assign(location, std::move(merged.value()));
    } else {
      // Contradictory observations with no polymorphic representation: drop
      // any carried payload so the next compile stays generic.
      entries.erase(location);
    }
  }
  std::unordered_set<Ref<>> owned_refs;
  for (const auto& [location, entry] : entries) {
    collectOwnedRefs(entry, owned_refs);
  }
  std::unordered_set<ProfileLocation> deopted_locations;
  deopted_locations.reserve(guard_failure_counts_.size());
  for (const auto& [location, count] : guard_failure_counts_) {
    deopted_locations.insert(location);
  }
  return Profile(
      std::move(entries), std::move(owned_refs), std::move(deopted_locations));
#endif
}

} // namespace cinderx::jit
