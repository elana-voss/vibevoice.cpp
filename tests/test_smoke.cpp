// Smoke test — proves tests compile & link against libvibevoice, and that
// the library has one version string (vv_version, vv_capi_version).

#include "vibevoice.h"
#include "vibevoice_capi.h"

#include <cstdio>
#include <cstring>

int main() {
    const char* v = vv_version();
    if (!v || std::strlen(v) == 0) {
        std::fprintf(stderr, "vv_version() returned empty\n");
        return 1;
    }
    if (std::strcmp(v, vv_capi_version()) != 0) {
        std::fprintf(stderr, "vv_capi_version() %s differs from vv_version() %s\n",
                     vv_capi_version(), v);
        return 1;
    }
    std::printf("smoke ok: %s\n", v);
    return 0;
}
