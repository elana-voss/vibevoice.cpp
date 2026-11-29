// Cancelling a render through the C API, once per model: render A, a render
// cancelled before it starts loads no voice, a render cancelled at its k-th check returns VV_ERR_CANCELLED and writes no WAV, and
// render A again is byte-equal to the first (state kept between renders, such
// as the 1.5B's solver graphs, must not carry the cancelled render over).
//
// Needs VIBEVOICE_TOKENIZER, VIBEVOICE_TTS_MODEL + VIBEVOICE_VOICE (0.5B) and
// VIBEVOICE_TTS_15B_MODEL + VIBEVOICE_REF_WAV (1.5B). A missing one fails:
// this test is built only with VIBEVOICE_TEST_LARGE, where they are expected.

#include "vibevoice.h"
#include "vibevoice_capi.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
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

std::vector<char> read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Counts the checks; answers "cancelled" from the `at`-th on (0: never).
struct Counter {
    int calls = 0;
    int at    = 0;
};

int cancel_at(void* user) {
    auto* c = static_cast<Counter*>(user);
    ++c->calls;
    return c->at > 0 && c->calls >= c->at;
}

// 0 ok, else a failure already printed.
int check_model(const char* name, const char* voice, const char* ref_wav,
                const std::string& out_dir) {
    const char* text = "The quick brown fox jumps over the lazy dog, twice.";
    const char* refs[1] = {ref_wav};
    const int n_refs = ref_wav ? 1 : 0;
    const std::string a1 = out_dir + "/cancel_" + name + "_a1.wav";
    const std::string cw = out_dir + "/cancel_" + name + "_cancelled.wav";
    const std::string a2 = out_dir + "/cancel_" + name + "_a2.wav";
    std::remove(cw.c_str());

    Counter never;
    int rc = vv_capi_tts_cancellable(text, voice, ref_wav ? refs : nullptr, n_refs,
                                     a1.c_str(), 0, 0.0f, 24, 0, cancel_at, &never);
    if (rc != 0) { std::fprintf(stderr, "FAIL %s: render A rc=%d\n", name, rc); return 1; }

    // Cancelled while it waited for the lock: no voice is loaded first (a
    // missing voice file would answer -3; a real one would replace the voice).
    Counter first;
    first.at = 1;
    rc = vv_capi_tts_cancellable(text, ref_wav ? nullptr : "no-such-voice.gguf",
                                 ref_wav ? refs : nullptr, n_refs, cw.c_str(), 0, 0.0f, 24, 0,
                                 cancel_at, &first);
    if (rc != VV_ERR_CANCELLED) {
        std::fprintf(stderr, "FAIL %s: render cancelled before it starts rc=%d\n", name, rc);
        return 7;
    }

    Counter third;
    third.at = 3;
    rc = vv_capi_tts_cancellable(text, voice, ref_wav ? refs : nullptr, n_refs,
                                 cw.c_str(), 0, 0.0f, 24, 0, cancel_at, &third);
    if (rc != VV_ERR_CANCELLED) {
        std::fprintf(stderr, "FAIL %s: cancelled render rc=%d, want %d (checks %d)\n",
                     name, rc, VV_ERR_CANCELLED, third.calls);
        return 2;
    }
    if (third.calls != 3) {
        std::fprintf(stderr, "FAIL %s: %d checks after the cancel at 3\n", name, third.calls);
        return 3;
    }
    if (file_ok(cw.c_str())) {
        std::fprintf(stderr, "FAIL %s: the cancelled render wrote %s\n", name, cw.c_str());
        return 4;
    }

    rc = vv_capi_tts(text, voice, ref_wav ? refs : nullptr, n_refs, a2.c_str(), 0, 0.0f, 24, 0);
    if (rc != 0) { std::fprintf(stderr, "FAIL %s: render A again rc=%d\n", name, rc); return 5; }
    const auto w1 = read_all(a1), w2 = read_all(a2);
    if (w1.empty() || w1 != w2) {
        std::fprintf(stderr, "FAIL %s: render A after the cancel differs (%zu vs %zu bytes)\n",
                     name, w1.size(), w2.size());
        return 6;
    }
    std::printf("ok %s: cancelled at check 3, render A byte-equal after it (%d checks uncancelled)\n",
                name, never.calls);
    return 0;
}

}  // namespace

int main() {
    const char* tok    = std::getenv("VIBEVOICE_TOKENIZER");
    const char* m05    = std::getenv("VIBEVOICE_TTS_MODEL");
    const char* voice  = std::getenv("VIBEVOICE_VOICE");
    const char* m15    = std::getenv("VIBEVOICE_TTS_15B_MODEL");
    const char* ref    = std::getenv("VIBEVOICE_REF_WAV");
    if (!file_ok(tok) || !file_ok(m05) || !file_ok(voice) || !file_ok(m15) || !file_ok(ref)) {
        std::fprintf(stderr, "FAIL: set VIBEVOICE_TOKENIZER, VIBEVOICE_TTS_MODEL, VIBEVOICE_VOICE, "
                             "VIBEVOICE_TTS_15B_MODEL and VIBEVOICE_REF_WAV to existing files\n");
        return 1;
    }
    const char* tmp = std::getenv("TEMP");
    const std::string out_dir = (tmp && *tmp) ? tmp : ".";

    if (vv_capi_load(m05, nullptr, tok, voice, 0) != 0) {
        std::fprintf(stderr, "FAIL: load 0.5B\n");
        return 10;
    }
    if (int r = check_model("05b", voice, nullptr, out_dir)) return 10 + r;
    if (vv_capi_load(m15, nullptr, tok, nullptr, 0) != 0) {
        std::fprintf(stderr, "FAIL: load 1.5B\n");
        return 20;
    }
    if (int r = check_model("15b", nullptr, ref, out_dir)) return 20 + r;
    vv_capi_unload();
    return 0;
}
