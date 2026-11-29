// Status codes: every code in vibevoice.h's VV_STATUS_LIST is distinct, and a
// real failure (a render with no model loaded) returns its own code, not the
// one a missing file returns.

#include "vibevoice.h"
#include "vibevoice_capi.h"

#include <cstdio>
#include <set>

int main() {
    std::set<int> seen;
    int n = 0;
#define VV_STATUS_SEEN(name, value) \
    ++n;                            \
    if (!seen.insert(value).second) std::fprintf(stderr, "FAIL: %s=%d repeats a code\n", #name, value);
    VV_STATUS_LIST(VV_STATUS_SEEN)
#undef VV_STATUS_SEEN
    if (static_cast<int>(seen.size()) != n) return 1;

    const int no_model = vv_capi_tts("hello", nullptr, nullptr, 0, "unused.wav", 0, 0.0f, 0, 0);
    vv_audio a{};
    const int no_file = vv_load_wav("no-such-file.wav", &a);
    if (no_model != VV_ERR_NO_TTS_MODEL || no_file != VV_ERR_FILE_NOT_FOUND) {
        std::fprintf(stderr, "FAIL: no model rc=%d (want %d), missing file rc=%d (want %d)\n",
                     no_model, VV_ERR_NO_TTS_MODEL, no_file, VV_ERR_FILE_NOT_FOUND);
        return 2;
    }
    std::printf("status codes ok: %d distinct\n", n);
    return 0;
}
