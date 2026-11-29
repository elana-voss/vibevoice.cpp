// The 1.5B's voice store (voice_store.hpp), in one loaded model:
//   1. two renders of voice A, same seed: the first encodes, the second takes
//      the store, and both are sample-equal (the noise still comes from each
//      render's rng);
//   2. the same file rewritten in place with voice B's samples is encoded
//      anew (no store hit) and sounds different from A;
//   3. voice B under another name takes the store and equals render 2's.
// Voice B is voice A reversed in time, written as a WAV beside A's copy.
//
// Needs VIBEVOICE_AUDIOCPP_15B_MODEL (1.5B gguf), VIBEVOICE_TOKENIZER and
// VIBEVOICE_REF_WAV; a missing one skips (77) by name.

#include "audio_io.hpp"
#include "vibevoice_tts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

bool write_wav(const std::string& path, std::vector<float> samples) {
    vv_audio a{samples.data(), samples.size(), vv::kVibeVoiceSampleRate, 1};
    return vv::save_wav_pcm16(path, a) == 0;
}

int render(vv::VibeVoiceModel* model, const std::string& wav, std::vector<float>* out) {
    vv::VibeVoiceTTSParams p;
    p.ref_audio_paths   = {wav};
    p.max_speech_frames = 16;
    p.seed              = 4242;
    return vv::vibevoice_tts_generate(model, "Hello world.", p, out);
}

}  // namespace

int main() {
    const char* model_path = std::getenv("VIBEVOICE_AUDIOCPP_15B_MODEL");
    const char* tok_path   = std::getenv("VIBEVOICE_TOKENIZER");
    const char* ref_wav    = std::getenv("VIBEVOICE_REF_WAV");
    if (!file_ok(model_path) || !file_ok(tok_path) || !file_ok(ref_wav)) {
        std::fprintf(stderr, "skip: test_15b_voice_store needs VIBEVOICE_AUDIOCPP_15B_MODEL, "
                             "VIBEVOICE_TOKENIZER and VIBEVOICE_REF_WAV\n");
        return 77;
    }
    std::vector<float> voice_a;
    if (vv::load_wav_24k_mono(ref_wav, &voice_a) != 0 || voice_a.empty()) {
        std::fprintf(stderr, "FAIL: read %s\n", ref_wav);
        return 1;
    }
    std::vector<float> voice_b(voice_a.rbegin(), voice_a.rend());
    const auto dir = std::filesystem::temp_directory_path() / "vv_test_voice_store";
    std::filesystem::create_directories(dir);
    const std::string path   = (dir / "voice.wav").string();
    const std::string path_b = (dir / "voice_b.wav").string();
    if (!write_wav(path, voice_a) || !write_wav(path_b, voice_b)) {
        std::fprintf(stderr, "FAIL: write the test voices in %s\n", dir.string().c_str());
        return 1;
    }

    vv::VibeVoiceModel model;
    if (!vv::vibevoice_load(model_path, &model) || !model.tokenizer.load_from_file(tok_path)) {
        std::fprintf(stderr, "FAIL: load model or tokenizer\n");
        return 2;
    }
    std::vector<float> a1, a2, b1, b2;
    int fails = 0;
    if (render(&model, path, &a1) != 0 || render(&model, path, &a2) != 0) {
        std::fprintf(stderr, "FAIL: render voice A\n");
        return 3;
    }
    const int hits_a = model.voice_store.hits();
    if (hits_a != 1) { std::fprintf(stderr, "FAIL: second render of A: store hits %d, want 1\n", hits_a); ++fails; }
    if (a1.empty() || a1 != a2) { std::fprintf(stderr, "FAIL: renders of A differ (%zu vs %zu samples)\n", a1.size(), a2.size()); ++fails; }

    if (!write_wav(path, voice_b) || render(&model, path, &b1) != 0) {
        std::fprintf(stderr, "FAIL: rewrite or render the replaced file\n");
        return 4;
    }
    if (model.voice_store.hits() != hits_a) { std::fprintf(stderr, "FAIL: the replaced file took the store\n"); ++fails; }
    if (b1 == a1) { std::fprintf(stderr, "FAIL: the replaced file rendered voice A\n"); ++fails; }

    if (render(&model, path_b, &b2) != 0) {
        std::fprintf(stderr, "FAIL: render voice B under its own name\n");
        return 5;
    }
    if (model.voice_store.hits() != hits_a + 1) { std::fprintf(stderr, "FAIL: voice B under another name did not take the store\n"); ++fails; }
    if (b1 != b2) { std::fprintf(stderr, "FAIL: voice B's renders differ\n"); ++fails; }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);  // a leftover temp folder is harmless
    if (fails) return 6;
    std::printf("PASS: store hits %d, renders equal per voice, a replaced file encoded anew\n",
                model.voice_store.hits());
    return 0;
}
