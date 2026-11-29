// Smoke test — proves tests compile & link against libvibevoice.

#include "vibevoice.h"

#include <cstdio>
#include <cstring>

int main() {
    const char* v = vv_version();
    if (!v || std::strlen(v) == 0) {
        std::fprintf(stderr, "vv_version() returned empty\n");
        return 1;
    }
    std::printf("smoke ok: %s\n", v);
    return 0;
}
