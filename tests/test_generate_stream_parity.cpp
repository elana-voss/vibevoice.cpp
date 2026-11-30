// Streaming-generate plumbing test (realtime-0.5b).
//
// Because vibevoice_tts_generate is now a thin wrapper around
// vibevoice_tts_generate_streaming, a naive "streaming == batch" assertion is
// tautological — the decode bit-exactness is already proven by Task 2's
// test_decoder_chunked_parity gate. This test instead exercises the STREAMING
// PLUMBING itself:
//   - the callback fires >= 2 times for a multi-word sentence (multiple windows)
//   - concatenated callback audio length == batch length, and first/last
//     samples match (no dropped/duplicated windows, correct accumulation)
//   - an on_chunk returning false aborts early (fewer samples) and cleanly
//
// Gated: needs a realtime-0.5b gguf (VIBEVOICE_TTS_MODEL), a tokenizer
// (VIBEVOICE_TOKENIZER) and a voice gguf (VIBEVOICE_VOICE). Skips (return 77)
// when any is unset. Gated by VIBEVOICE_TEST_LARGE in CMake.

#include "tokenizer.hpp"
#include "vibevoice_tts.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// The 0.5B, its tokenizer and the voice: 0, else the failing code.
int load(const char* model_env, const char* tok_env, const char* voice_env,
         vv::VibeVoiceModel* model, vv::VibeVoiceVoice* voice) {
    if (!vv::vibevoice_load(model_env, model)) {
        std::fprintf(stderr, "FAIL: load model\n");
        return 1;
    }
    if (model->variant != "realtime-0.5b") {
        std::fprintf(stderr, "FAIL: want realtime-0.5b got %s\n",
                     model->variant.c_str());
        return 2;
    }
    if (!model->tokenizer.load_from_file(tok_env)) {
        std::fprintf(stderr, "FAIL: load tokenizer\n");
        return 3;
    }
    if (!vv::vibevoice_voice_load(voice_env, *model, voice)) {
        std::fprintf(stderr, "FAIL: load voice\n");
        return 4;
    }
    return 0;
}

// Streaming with every chunk kept gives the batch render `ref`: 0, else the failing code.
int check_stream(vv::VibeVoiceModel* model, const std::string& text,
                 const vv::VibeVoiceTTSParams& p, const std::vector<float>& ref) {
    // ---- 2. streaming, accumulate every chunk ----
    std::vector<float> got;
    got.reserve(ref.size());
    int chunk_count = 0;
    const int rc = vv::vibevoice_tts_generate_streaming(
        model, text, p,
        [&](const float* s, int n) {
            ++chunk_count;
            got.insert(got.end(), s, s + n);
            return true;
        });
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: streaming generate rc=%d\n", rc);
        return 7;
    }

    std::printf("stream plumbing: %d chunks, batch=%zu streaming=%zu samples\n",
                chunk_count, ref.size(), got.size());

    // (a) callback fired for multiple windows.
    if (chunk_count < 2) {
        std::fprintf(stderr, "FAIL: expected >=2 chunks, got %d\n", chunk_count);
        return 8;
    }
    // (b) accumulation is complete and correctly ordered.
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL: length mismatch streaming=%zu batch=%zu\n",
                     got.size(), ref.size());
        return 9;
    }
    if (got.front() != ref.front() || got.back() != ref.back()) {
        std::fprintf(stderr,
                     "FAIL: boundary sample mismatch: front %.6f vs %.6f, "
                     "back %.6f vs %.6f\n",
                     got.front(), ref.front(), got.back(), ref.back());
        return 10;
    }
    return 0;
}

// An on_chunk returning false stops early and cleanly: 0, else the failing code.
int check_abort(vv::VibeVoiceModel* model, const std::string& text,
                const vv::VibeVoiceTTSParams& p, const std::vector<float>& ref) {
    // ---- 3. abort after the first chunk ----
    std::vector<float> aborted;
    int abort_calls = 0;
    const int rc = vv::vibevoice_tts_generate_streaming(
        model, text, p,
        [&](const float* s, int n) {
            ++abort_calls;
            if (abort_calls >= 2) return false;  // stop after the 1st chunk
            aborted.insert(aborted.end(), s, s + n);
            return true;
        });
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: aborted streaming rc=%d (want clean 0)\n", rc);
        return 11;
    }
    if (aborted.empty()) {
        std::fprintf(stderr, "FAIL: abort kept no audio\n");
        return 12;
    }
    if (aborted.size() >= ref.size()) {
        std::fprintf(stderr,
                     "FAIL: abort did not stop early (aborted=%zu full=%zu)\n",
                     aborted.size(), ref.size());
        return 13;
    }
    std::printf("abort: stopped after %d call(s), kept %zu of %zu samples\n",
                abort_calls, aborted.size(), ref.size());
    return 0;
}

}  // namespace

int main() {
    std::vector<const char*> env;
    if (!need_files("test_generate_stream_parity",
                    {"VIBEVOICE_TTS_MODEL", "VIBEVOICE_TOKENIZER", "VIBEVOICE_VOICE"}, &env))
        return 77;
    const char* model_env = env[0];
    const char* tok_env = env[1];
    const char* voice_env = env[2];

    vv::VibeVoiceModel model;
    vv::VibeVoiceVoice voice;
    if (int rc = load(model_env, tok_env, voice_env, &model, &voice)) return rc;

    // A multi-word sentence — long enough to generate more than one 6-frame
    // speech window so we can assert the callback fires multiple times.
    const std::string text =
        "Hello world, this is a test of the streaming synthesis system.";

    vv::VibeVoiceTTSParams p;
    p.voice             = &voice;
    p.max_speech_frames = 60;
    p.n_diffusion_steps = 10;
    p.seed              = 12345;   // fixed so batch and streaming are identical
    p.min_decode_frames = 12;      // the batch path's piece size, for both calls
    p.verbose           = false;

    // ---- 1. batch reference ----
    std::vector<float> ref;
    int rc = vv::vibevoice_tts_generate(&model, text, p, &ref);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: batch generate rc=%d\n", rc);
        return 5;
    }
    if (ref.empty()) {
        std::fprintf(stderr, "FAIL: batch produced empty audio\n");
        return 6;
    }

    if (int r = check_stream(&model, text, p, ref)) return r;
    return check_abort(&model, text, p, ref);
}
