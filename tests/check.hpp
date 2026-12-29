// A minimal test harness: failures are reported and counted, not fatal.
#pragma once

#include <iostream>

inline int failures = 0;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      ++failures;                                                                 \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n";  \
    }                                                                             \
  } while (0)

// Checks a < b and shows both values on failure.
#define CHECK_LT(a, b)                                                            \
  do {                                                                            \
    const auto va = (a);                                                          \
    const auto vb = (b);                                                          \
    if (!(va < vb)) {                                                             \
      ++failures;                                                                 \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #a " < " #b  \
                << " (" << va << " vs " << vb << ")\n";                           \
    }                                                                             \
  } while (0)

#define CHECK_THROWS(expr)                                                        \
  do {                                                                            \
    bool threw = false;                                                           \
    try {                                                                         \
      (void)(expr);                                                               \
    } catch (const std::exception&) {                                             \
      threw = true;                                                               \
    }                                                                             \
    if (!threw) {                                                                 \
      ++failures;                                                                 \
      std::cerr << __FILE__ << ":" << __LINE__ << ": expected a throw: " #expr "\n"; \
    }                                                                             \
  } while (0)

inline int report(const char* name) {
  if (failures == 0) std::cout << name << ": all checks passed\n";
  else std::cout << name << ": " << failures << " checks FAILED\n";
  return failures == 0 ? 0 : 1;
}
