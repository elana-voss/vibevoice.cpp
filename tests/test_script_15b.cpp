// The 1.5B generation rules that need no model, as Microsoft's processor and
// generate() have them: the script lines (a text file's line breaks never
// reach the prompt, each speaker line is " Speaker N: <trimmed text>\n", ids
// start at 0); the reference voice's prompt latents ((mean + bias) * scaling,
// the noise scaled by fix_std); the next token picked among the four speech
// tokens only.

#include "vibevoice_tts_internal.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
static void expect(const char* what, const std::string& got, const std::string& want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: [%s], want [%s]\n", what, got.c_str(), want.c_str());
        ++fails;
    }
}
static void expect_i(const char* what, long got, long want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: %ld, want %ld\n", what, got, want);
        ++fails;
    }
}

static void voice_latents() {
    const std::vector<float> mean = {1.0f, -2.0f, 0.5f};
    std::vector<float> v = mean;
    vv::prompt_voice_latents_15b(&v, /*fix_std=*/0.5f, /*scaling=*/2.0f, /*bias=*/0.25f, nullptr);
    const std::vector<float> want = {2.5f, -3.5f, 1.5f};
    for (size_t i = 0; i < want.size(); ++i)
        if (std::fabs(v[i] - want[i]) > 1e-6f) {
            std::fprintf(stderr, "FAIL voice latent %zu without noise: %g, want %g\n",
                         i, static_cast<double>(v[i]), static_cast<double>(want[i]));
            ++fails;
        }
    std::mt19937 rng(1234);
    std::vector<float> still = mean;
    vv::prompt_voice_latents_15b(&still, /*fix_std=*/0.0f, 2.0f, 0.25f, &rng);
    for (size_t i = 0; i < want.size(); ++i)
        if (std::fabs(still[i] - want[i]) > 1e-6f) {
            std::fprintf(stderr, "FAIL voice latent %zu with fix_std 0 moved\n", i);
            ++fails;
        }
    std::vector<float> noisy = mean;
    vv::prompt_voice_latents_15b(&noisy, /*fix_std=*/0.5f, 2.0f, 0.25f, &rng);
    if (noisy == want) {
        std::fprintf(stderr, "FAIL voice latents with fix_std 0.5 carry no noise\n");
        ++fails;
    }
}

static void token_pick() {
    std::vector<float> logits(151656, 0.0f);
    logits[5] = 100.0f;           // a text token, never picked
    logits[151653] = 3.0f;        // speech_end
    logits[151654] = 2.0f;        // speech_diffusion
    expect_i("pick among the speech tokens", vv::pick_speech_token_15b(logits), 151653);
    logits[151643] = 4.0f;        // <|endoftext|>
    expect_i("pick eos", vv::pick_speech_token_15b(logits), 151643);
    expect_i("logits too short", vv::pick_speech_token_15b(std::vector<float>(100, 0.0f)), -1);
}

int main() {
    using vv::script_lines_15b;
    expect("untagged, CRLF wrapped",
           script_lines_15b("Dr. Okonkwo met\r\nhim at 10:45 a.m.\r\n"),
           " Speaker 0: Dr. Okonkwo met him at 10:45 a.m.\n");
    expect("tagged, ids from 1",
           script_lines_15b("Speaker 1:  Hello.\r\nSpeaker 2:Hi.\n"),
           " Speaker 0: Hello.\n Speaker 1: Hi.\n");
    expect("tagged, leading space and a continuation",
           script_lines_15b(" Speaker 0: One\ntwo.\n Speaker 1: Three."),
           " Speaker 0: One two.\n Speaker 1: Three.\n");
    voice_latents();
    token_pick();
    if (fails) return 1;
    std::printf("1.5B rules ok\n");
    return 0;
}
