// Voice switching on one thread: loads voice A, then B, then A again for one
// Realtime-0.5B model, as a server thread does when the voice changes between
// requests. Each load must succeed, and the second load of A must equal the
// first (a loader kept between calls refused any second file).
//
// Needs VIBEVOICE_MODEL (Realtime-0.5B gguf), VIBEVOICE_VOICE and
// VIBEVOICE_VOICE_B (two different voice ggufs). A missing one fails: this
// test is built only with VIBEVOICE_TEST_LARGE, where the files are expected.

#include "vibevoice_tts.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

bool file_ok(const char* p) {
    if (!p || !*p) return false;
    FILE* f = std::fopen(p, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

bool same_voice(const vv::VibeVoiceVoice& a, const vv::VibeVoiceVoice& b) {
    if (a.seq_lm != b.seq_lm || a.seq_tlm != b.seq_tlm) return false;
    if (a.kv_lm.size() != b.kv_lm.size()) return false;
    for (size_t i = 0; i < a.kv_lm.size(); ++i) {
        if (a.kv_lm[i].k != b.kv_lm[i].k || a.kv_lm[i].v != b.kv_lm[i].v) return false;
    }
    return a.tlm_last_hidden == b.tlm_last_hidden;
}

}  // namespace

int main() {
    const char* model_env = std::getenv("VIBEVOICE_MODEL");
    const char* a_env     = std::getenv("VIBEVOICE_VOICE");
    const char* b_env     = std::getenv("VIBEVOICE_VOICE_B");
    if (!file_ok(model_env) || !file_ok(a_env) || !file_ok(b_env)) {
        std::fprintf(stderr, "FAIL: set VIBEVOICE_MODEL, VIBEVOICE_VOICE and "
                             "VIBEVOICE_VOICE_B to existing files\n");
        return 1;
    }
    if (std::string(a_env) == b_env) {
        std::fprintf(stderr, "FAIL: VIBEVOICE_VOICE and VIBEVOICE_VOICE_B are one file\n");
        return 1;
    }

    vv::VibeVoiceModel model;
    if (!vv::vibevoice_load(model_env, &model)) {
        std::fprintf(stderr, "FAIL: load model\n");
        return 2;
    }
    vv::VibeVoiceVoice a1, b, a2;
    if (!vv::vibevoice_voice_load(a_env, model, &a1)) {
        std::fprintf(stderr, "FAIL: first load of voice A\n");
        return 3;
    }
    if (!vv::vibevoice_voice_load(b_env, model, &b)) {
        std::fprintf(stderr, "FAIL: voice B after voice A\n");
        return 4;
    }
    if (!vv::vibevoice_voice_load(a_env, model, &a2)) {
        std::fprintf(stderr, "FAIL: voice A again after voice B\n");
        return 5;
    }
    if (!same_voice(a1, a2)) {
        std::fprintf(stderr, "FAIL: voice A loaded twice differs\n");
        return 6;
    }
    if (same_voice(a1, b)) {
        std::fprintf(stderr, "FAIL: voices A and B are equal\n");
        return 7;
    }
    std::printf("ok: voices A, B, A loaded on one thread\n");
    return 0;
}
