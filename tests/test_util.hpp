// Helpers the model tests share: file_ok, and need_files, the skip check of
// every test that reads its models from the environment (exit 77, ctest's
// SKIP_RETURN_CODE, when one is missing).
#ifndef VV_TEST_UTIL_HPP
#define VV_TEST_UTIL_HPP

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

// True when p names a file that opens for reading; false for null or "".
inline bool file_ok(const char* p) {
    if (!p || !*p) return false;
    FILE* f = std::fopen(p, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// Reads the named environment variables into `paths`, in order. True when
// each names a readable file; else prints "skip: <test> needs <all names>
// (missing: <name>=<value>, ...)" and returns false, `paths` still filled.
inline bool need_files(const char* test, std::initializer_list<const char*> names,
                       std::vector<const char*>* paths) {
    paths->clear();
    std::string all, missing;
    for (const char* n : names) {
        const char* v = std::getenv(n);
        paths->push_back(v);
        all += all.empty() ? n : std::string(", ") + n;
        if (!file_ok(v)) {
            missing += (missing.empty() ? "" : ", ") + std::string(n) + "=" + (v ? v : "(unset)");
        }
    }
    if (missing.empty()) return true;
    std::fprintf(stderr, "skip: %s needs %s (missing: %s)\n", test, all.c_str(), missing.c_str());
    return false;
}

#endif  // VV_TEST_UTIL_HPP
