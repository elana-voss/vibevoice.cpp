// An audio.cpp header whose embedded-file offsets are strings, not integers,
// is refused as an error (read_audiocpp_layout returns Error); before, the
// offsets' data was read before its type and ggml aborted the program.
// No model needed: the header is built in memory.

#include "audiocpp_layout.hpp"
#include "model_loader.hpp"

#include "gguf.h"

#include <cstdint>
#include <cstdio>

int main() {
    struct gguf_context* g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "audiocpp");
    gguf_set_val_str(g, "audiocpp.model_spec.family", "vibevoice");
    gguf_set_arr_str(g, "audiocpp.tensor_names", nullptr, 0);
    const char* names[] = {"config.json"};
    gguf_set_arr_str(g, "audiocpp.embedded_files.names", names, 1);
    const char* offsets[] = {"0"};
    gguf_set_arr_str(g, "audiocpp.embedded_files.offsets", offsets, 1);
    const uint8_t data[] = {'{', '}'};
    gguf_set_arr_data(g, "audiocpp.embedded_files.data", GGUF_TYPE_UINT8, data, 2);

    vv::ForeignLayout layout;
    const vv::LayoutKind kind = vv::read_audiocpp_layout(vv::ModelLoader(g), &layout);
    gguf_free(g);
    if (kind != vv::LayoutKind::Error) {
        std::fprintf(stderr, "FAIL: string offsets not refused\n");
        return 1;
    }
    std::printf("string offsets refused\n");
    return 0;
}
