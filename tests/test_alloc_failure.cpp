// A failure of the shared graph allocator (a full card) ends a render with
// an error, at every place it can happen: the run is repeated with the
// allocator failing after 0, 1, 2, ... successes until a run meets no
// failure. Each run that met one must return an error, never 0, and never
// crash (an ignored empty result was read as a vector of `hidden` floats).
//
// Gated: the 0.5B part needs VIBEVOICE_TTS_MODEL, VIBEVOICE_TOKENIZER and
// VIBEVOICE_VOICE; the 1.5B part VIBEVOICE_TTS_15B_MODEL, VIBEVOICE_TOKENIZER
// and VIBEVOICE_REF_WAV (24 kHz mono). Each part skips by name without them;
// with neither the test returns 77.

#include "backend.hpp"
#include "vibevoice_tts.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

bool file_ok(const char* p) {
    if (!p || !*p) return false;
    FILE* f = std::fopen(p, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// Returns the number of failing places checked, or -1 on a wrong result.
int sweep(const char* name, vv::VibeVoiceModel* model, const vv::VibeVoiceTTSParams& p,
          int count) {
    for (int n = 0; n < 5000; ++n) {
        vv::fail_shared_alloc_after(n, count);
        std::vector<float> pcm;
        const int rc = vv::vibevoice_tts_generate(model, "Hello there.", p, &pcm);
        const int injected = vv::fail_shared_alloc_after(-1);
        if (injected == 0) {
            if (rc != 0) {
                std::fprintf(stderr, "FAIL %s: rc=%d with no failure\n", name, rc);
                return -1;
            }
            return n;
        }
        if (rc == 0) {
            std::fprintf(stderr, "FAIL %s: allocator failed after %d successes, rc 0\n",
                         name, n);
            return -1;
        }
    }
    std::fprintf(stderr, "FAIL %s: no run without a failure\n", name);
    return -1;
}

}  // namespace

int main() {
    const char* tok = std::getenv("VIBEVOICE_TOKENIZER");
    const char* m05 = std::getenv("VIBEVOICE_TTS_MODEL");
    const char* voice = std::getenv("VIBEVOICE_VOICE");
    const char* m15 = std::getenv("VIBEVOICE_TTS_15B_MODEL");
    const char* ref = std::getenv("VIBEVOICE_REF_WAV");
    int fails = 0, parts = 0;

    vv::VibeVoiceTTSParams p;
    p.max_speech_frames = 4;
    p.n_diffusion_steps = 2;

    if (file_ok(m05) && file_ok(tok) && file_ok(voice)) {
        vv::VibeVoiceModel model;
        vv::VibeVoiceVoice v;
        if (!vv::vibevoice_load(m05, &model) || !model.tokenizer.load_from_file(tok) ||
            !vv::vibevoice_voice_load(voice, model, &v)) {
            std::fprintf(stderr, "FAIL 0.5B: load\n");
            return 1;
        }
        vv::VibeVoiceTTSParams q = p;
        q.voice = &v;
        for (int count = 1; count <= 2; ++count) {
            const int n = sweep("0.5B", &model, q, count);
            if (n < 0) ++fails;
            else std::printf("0.5B: %d places failing %d in a row end in an error\n", n, count);
        }
        ++parts;
    } else {
        std::fprintf(stderr, "skip 0.5B: set VIBEVOICE_TTS_MODEL, VIBEVOICE_TOKENIZER, VIBEVOICE_VOICE\n");
    }

    if (file_ok(m15) && file_ok(tok) && file_ok(ref)) {
        vv::VibeVoiceModel model;
        if (!vv::vibevoice_load(m15, &model) || !model.tokenizer.load_from_file(tok)) {
            std::fprintf(stderr, "FAIL 1.5B: load\n");
            return 1;
        }
        vv::VibeVoiceTTSParams q = p;
        q.ref_audio_paths = {ref};
        for (int count = 1; count <= 2; ++count) {
            const int n = sweep("1.5B", &model, q, count);
            if (n < 0) ++fails;
            else std::printf("1.5B: %d places failing %d in a row end in an error\n", n, count);
        }
        ++parts;
    } else {
        std::fprintf(stderr, "skip 1.5B: set VIBEVOICE_TTS_15B_MODEL, VIBEVOICE_TOKENIZER, VIBEVOICE_REF_WAV\n");
    }

    if (parts == 0) return 77;
    return fails ? 1 : 0;
}
