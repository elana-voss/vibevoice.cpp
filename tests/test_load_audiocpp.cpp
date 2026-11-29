// audio.cpp's VibeVoice 1.5B file (general.architecture "audiocpp") loads
// as our own 1.5B files do: our tensor names, its settings from the
// embedded config.json, no BF16 tensor left, the speech scaling read (not 0)
// and lm_head the token embedding itself.
//
// Skips with rc=77 when VIBEVOICE_AUDIOCPP_15B_MODEL is not set to the file
// (huggingface.co/audio-cpp/audio.cpp-gguf, VibeVoice-1.5B-GGUF).

#include "model_loader.hpp"
#include "vibevoice_tts.hpp"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>

int main() {
    const char* path = std::getenv("VIBEVOICE_AUDIOCPP_15B_MODEL");
    FILE* f = path && *path ? std::fopen(path, "rb") : nullptr;
    if (!f) {
        std::fprintf(stderr, "skip: set VIBEVOICE_AUDIOCPP_15B_MODEL to audio.cpp's "
                             "vibevoice-1.5b-q8_0.gguf.\n");
        return 77;
    }
    std::fclose(f);

    vv::VibeVoiceModel mm;
    if (!vv::vibevoice_load(path, &mm)) {
        std::fprintf(stderr, "FAIL: vibevoice_load returned false\n");
        return 1;
    }
    const auto& c = mm.cfg;
    std::printf("variant=%s hidden=%d lm=%d+%d heads=%d/%d hd=%d scaling=%g bias=%g\n",
                mm.variant.c_str(), c.hidden, c.n_layers_lm, c.n_layers_tlm, c.n_heads,
                c.n_kv_heads, c.head_dim, static_cast<double>(c.speech_scaling),
                static_cast<double>(c.speech_bias));
    if (mm.variant != "1.5b" || c.hidden != 1536 || c.n_layers_lm != 28 ||
        c.n_layers_tlm != 0 || c.n_heads != 12 || c.n_kv_heads != 2 || c.head_dim != 128 ||
        c.max_position != 65536) {
        std::fprintf(stderr, "FAIL: settings not those of the 1.5B config.json\n");
        return 2;
    }
    if (c.acoustic.depths.size() != 7 || c.acoustic.depths[6] != 8) {
        std::fprintf(stderr, "FAIL: encoder depths not 3-3-3-3-3-3-8\n");
        return 3;
    }
    // diffusion_head_config.rms_norm_eps (1e-5), not the decoder's (1e-6).
    if (vv::diffusion_head_config(c).eps != 1.0e-5f) {
        std::fprintf(stderr, "FAIL: diffusion head eps %g, want 1e-05\n",
                     static_cast<double>(vv::diffusion_head_config(c).eps));
        return 8;
    }
    int bf16 = 0;
    for (const auto& n : mm.loader.tensor_names())
        if (mm.loader.tensor(n)->type == GGML_TYPE_BF16) ++bf16;
    if (bf16 > 0) {
        std::fprintf(stderr, "FAIL: %d BF16 tensors left\n", bf16);
        return 4;
    }
    if (c.speech_scaling == 0.0f) {
        std::fprintf(stderr, "FAIL: speech scaling read as 0\n");
        return 5;
    }
    if (mm.lm_head == nullptr || mm.lm_head != mm.w.lm_tok_embd) {
        std::fprintf(stderr, "FAIL: lm_head is not the token embedding\n");
        return 6;
    }
    std::printf("ok: %zu names, no BF16\n", mm.loader.tensor_names().size());
    return 0;
}
