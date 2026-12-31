#pragma once
// Checks that also run in Release builds, where assert() is compiled out.
#include <cstdio>
#include <exception>
#include <string>

inline int g_failures = 0, g_checks = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(cond)) { ++g_failures; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

// The expression must throw, with `part` somewhere in the message.
#define CHECK_THROWS(expr, part)                                                       \
    do {                                                                               \
        ++g_checks;                                                                    \
        std::string what_ = "(no error)";                                              \
        bool threw_ = false;                                                           \
        try { (void)(expr); } catch (const std::exception& e_) { what_ = e_.what(); threw_ = true; } \
        if (!threw_ || what_.find(part) == std::string::npos) {                        \
            ++g_failures;                                                              \
            std::printf("FAIL %s:%d: %s gave: %s\n", __FILE__, __LINE__, #expr, what_.c_str()); \
        }                                                                              \
    } while (0)

inline int report(const char* name) {
    std::printf("%s: %d checks, %d failures\n", name, g_checks, g_failures);
    return g_failures ? 1 : 0;
}
