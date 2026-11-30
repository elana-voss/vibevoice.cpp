// vv_capi_tts_wav_buffer with the 1.5B: the WAV it hands back in memory is
// byte-equal (so sample for sample) to the file vv_capi_tts writes for the
// same text, voice and seed, and a render cancelled before it starts returns
// VV_ERR_CANCELLED without calling on_wav.
//
// Needs VIBEVOICE_TOKENIZER, VIBEVOICE_TTS_15B_MODEL and VIBEVOICE_REF_WAV; a
// missing one skips by name (exit 77, ctest's SKIP_RETURN_CODE).

#include "vibevoice.h"
#include "vibevoice_capi.h"
#include "test_util.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::vector<unsigned char> read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

struct Got {
    int                        calls = 0;
    std::vector<unsigned char> bytes;
};

void keep_wav(const unsigned char* bytes, size_t n, void* user) {
    auto* g = static_cast<Got*>(user);
    ++g->calls;
    g->bytes.assign(bytes, bytes + n);
}

int always(void*) { return 1; }

}  // namespace

int main() {
    const char* tok = std::getenv("VIBEVOICE_TOKENIZER");
    const char* m15 = std::getenv("VIBEVOICE_TTS_15B_MODEL");
    const char* ref = std::getenv("VIBEVOICE_REF_WAV");
    if (!file_ok(tok) || !file_ok(m15) || !file_ok(ref)) {
        std::fprintf(stderr, "skip: test_capi_wav_buffer needs VIBEVOICE_TOKENIZER, "
                             "VIBEVOICE_TTS_15B_MODEL and VIBEVOICE_REF_WAV\n");
        return 77;
    }
    const char* tmp = std::getenv("TEMP");
    const std::string file = std::string((tmp && *tmp) ? tmp : ".") + "/wav_buffer_15b.wav";
    if (vv_capi_load(m15, tok, nullptr, 0) != 0) {
        std::fprintf(stderr, "FAIL: load 1.5B\n");
        return 1;
    }
    const char* text    = "The quick brown fox jumps over the lazy dog, twice.";
    const char* refs[1] = {ref};
    const uint32_t seed = 42;

    int rc = vv_capi_tts(text, nullptr, refs, 1, file.c_str(), 0, 0.0f, 24, seed);
    if (rc != 0) { std::fprintf(stderr, "FAIL: file render rc=%d\n", rc); return 2; }
    const auto want = read_all(file);
    std::remove(file.c_str());

    Got got;
    rc = vv_capi_tts_wav_buffer(text, nullptr, refs, 1, 0, 0.0f, 24, seed, nullptr, nullptr,
                                keep_wav, &got);
    if (rc != 0) { std::fprintf(stderr, "FAIL: in-memory render rc=%d\n", rc); return 3; }
    if (got.calls != 1 || want.size() <= 44 || got.bytes != want) {
        std::fprintf(stderr, "FAIL: in-memory WAV differs (%d calls, %zu vs %zu bytes)\n",
                     got.calls, got.bytes.size(), want.size());
        return 4;
    }

    Got none;
    rc = vv_capi_tts_wav_buffer(text, nullptr, refs, 1, 0, 0.0f, 24, seed, always, nullptr,
                                keep_wav, &none);
    if (rc != VV_ERR_CANCELLED || none.calls != 0) {
        std::fprintf(stderr, "FAIL: cancelled render rc=%d, on_wav called %d times\n", rc,
                     none.calls);
        return 5;
    }
    vv_capi_unload();
    std::printf("ok: in-memory WAV byte-equal to the file render (%zu bytes, %zu samples)\n",
                want.size(), (want.size() - 44) / 2);
    return 0;
}
