// Helpers the model tests share.
#ifndef VV_TEST_UTIL_HPP
#define VV_TEST_UTIL_HPP

#include <cstdio>

// True when p names a file that opens for reading; false for null or "".
inline bool file_ok(const char* p) {
    if (!p || !*p) return false;
    FILE* f = std::fopen(p, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

#endif  // VV_TEST_UTIL_HPP
