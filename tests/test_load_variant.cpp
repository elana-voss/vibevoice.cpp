// A model of a variant no renderer takes (here "3b") is refused at load, with
// a log line naming the variant; before, the loader read what every variant
// has and returned a model nothing renders.
// No model needed: the file is built here and removed after.

#include "vibevoice.h"
#include "vibevoice_tts.hpp"

#include "gguf.h"

#include <cstdio>
#include <string>

namespace {
void keep_log(vv_log_level, const char* msg, void* user) {
    *static_cast<std::string*>(user) += msg;
}
}  // namespace

int main() {
    const char* path = "test_load_variant.gguf";
    struct gguf_context* g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "vibevoice");
    gguf_set_val_str(g, "vibevoice.variant", "3b");
    const bool written = gguf_write_to_file(g, path, false);
    gguf_free(g);
    if (!written) {
        std::fprintf(stderr, "FAIL: could not write %s\n", path);
        return 1;
    }

    std::string log;
    vv_set_log_callback(keep_log, &log);
    vv::VibeVoiceModel model;
    const bool loaded = vv::vibevoice_load(path, &model);
    vv_set_log_callback(nullptr, nullptr);
    std::remove(path);  // a leftover file only costs disk; the result stands

    if (loaded) {
        std::fprintf(stderr, "FAIL: variant 3b loaded\n");
        return 1;
    }
    if (log.find("3b") == std::string::npos) {
        std::fprintf(stderr, "FAIL: no log line names variant 3b; log: %s\n", log.c_str());
        return 1;
    }
    std::printf("variant 3b refused\n");
    return 0;
}
