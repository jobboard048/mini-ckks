// What the client and the server must agree on. They only communicate through
// files in a shared folder:
//
//   client -> server   evaluation_keys.bin   once
//   client -> server   input_00042.bin       one encrypted image
//   server -> client   output_00042.bin      its ten encrypted scores
#pragma once

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "ckks/operators.hpp"
#include "ckks/serialize.hpp"

namespace protocol {

// The network is pixels -> linear -> x^2 -> linear -> scores.
inline constexpr std::size_t kPixels = 28 * 28, kHidden = 64, kClasses = 10;

inline ckks::Context make_context() { return ckks::Context(ckks::Params{}); }

inline ckks::MatrixPlan first_plan(const ckks::Context& ctx) {
  return ckks::plan_matrix(ctx, kHidden, kPixels);
}
inline ckks::MatrixPlan second_plan(const ckks::Context& ctx) {
  return ckks::plan_matrix(ctx, kClasses, kHidden);
}

inline const char* const kEvaluationKeys = "evaluation_keys.bin";

inline std::string file_name(const std::string& prefix, std::size_t index) {
  char digits[24];
  std::snprintf(digits, sizeof digits, "%05zu", index);
  return prefix + digits + ".bin";
}

struct IndexedFile {
  std::size_t index;
  std::filesystem::path path;
};

// The files called <prefix><number>.bin in a folder, by increasing number.
inline std::vector<IndexedFile> find_files(const std::filesystem::path& folder,
                                           const std::string& prefix) {
  std::vector<IndexedFile> files;
  for (const auto& entry : std::filesystem::directory_iterator(folder)) {
    const std::string name = entry.path().filename().string();
    if (!name.starts_with(prefix) || !name.ends_with(".bin")) continue;
    const std::string digits = name.substr(prefix.size(), name.size() - prefix.size() - 4);
    if (digits.empty() || digits.size() > 9 ||
        !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; }))
      continue;
    files.push_back({std::stoul(digits), entry.path()});
  }
  std::sort(files.begin(), files.end(),
            [](const IndexedFile& a, const IndexedFile& b) { return a.index < b.index; });
  return files;
}

}  // namespace protocol
