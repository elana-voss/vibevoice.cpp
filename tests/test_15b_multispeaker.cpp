// Multi-speaker render test for the 1.5B path.
//
// Synthesize a three-line dialog conditioned on two reference WAVs
// (Speaker 0 + Speaker 1), save it as vibevoice_15b_multi.wav and hear it:
// tools/hear.py has whisper-server transcribe the WAV and fails the test
// (rc=7) unless the dialog's lines are heard in order (word-match share at
// least 0.8, the measure of the SillyTavern extension's hear.mjs).
// Multi-speaker is marked for potential removal later (the owner, 2026-11-30).
//
// Skips with rc=77, by name, unless these env vars all point at valid files:
//   VIBEVOICE_TTS_15B_MODEL  -> 1.5B gguf
//   VIBEVOICE_TOKENIZER      -> tokenizer gguf
//   VIBEVOICE_REF_WAV        -> Speaker 0's reference (24 kHz mono)
//   VIBEVOICE_REF_WAV_2      -> Speaker 1's reference (24 kHz mono)
// and unless VIBEVOICE_WHISPER_URL names a running whisper-server
// (e.g. http://127.0.0.1:8180) and CMake found Python 3 (VV_PYTHON).

#include "audio_io.hpp"
#include "vibevoice_tts.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

#ifndef VV_PYTHON
#define VV_PYTHON ""
#endif
#ifndef VV_HEAR_PY
#define VV_HEAR_PY ""
#endif

namespace {

// The dialog's lines, spoken by speakers 0, 1, 0. The 1.5B model uses the
// Text-input dialog as a "schedule" of turns; with only two lines it tends
// to emit speech_end after speaker 0's turn. A third line gives it enough
// runway to switch voices.
const char* const kLines[] = {
    "Hello there, this is the first speaker.",
    "And this is the second speaker responding.",
    "Nice to meet you.",
};

// tools/hear.py's exit code for the WAV against the dialog's lines.
int hear(const char* wav, const char* url) {
    std::string text;
    for (const char* l : kLines) text += (text.empty() ? "" : " ") + std::string(l);
    std::string cmd = std::string("\"") + VV_PYTHON + "\" \"" + VV_HEAR_PY + "\" --wav \"" + wav +
                      "\" --text \"" + text + "\" --whisper \"" + url + "\" --language en";
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";  // cmd /c drops the outer pair of quotes
#endif
    std::fflush(stdout);
    int rc = std::system(cmd.c_str());
#ifndef _WIN32
    if (rc != -1 && WIFEXITED(rc)) rc = WEXITSTATUS(rc);
#endif
    return rc;
}

}  // namespace

int main() {
    std::vector<const char*> env;
    if (!need_files("test_15b_multispeaker",
                    {"VIBEVOICE_TTS_15B_MODEL", "VIBEVOICE_TOKENIZER", "VIBEVOICE_REF_WAV",
                     "VIBEVOICE_REF_WAV_2"}, &env))
        return 77;
    const char* url = std::getenv("VIBEVOICE_WHISPER_URL");
    if (!url || !*url || !*VV_PYTHON) {
        std::fprintf(stderr, "skip: test_15b_multispeaker needs VIBEVOICE_WHISPER_URL and Python 3 "
                             "(VIBEVOICE_WHISPER_URL=%s, python=%s)\n",
                     url && *url ? url : "(unset)", *VV_PYTHON ? VV_PYTHON : "(not found by CMake)");
        return 77;
    }

    // ---- 1. load 1.5B + tokenizer ----
    vv::VibeVoiceModel m15;
    if (!vv::vibevoice_load(env[0], &m15)) { std::fprintf(stderr, "FAIL: load 1.5B\n"); return 1; }
    if (!m15.tokenizer.load_from_file(env[1])) { std::fprintf(stderr, "FAIL: tokenizer load\n"); return 2; }
    if (m15.variant != "1.5b") {
        std::fprintf(stderr, "FAIL: variant=%s want 1.5b\n", m15.variant.c_str());
        return 3;
    }

    // ---- 2. synthesize the dialog ----
    std::string dialog;
    int speaker = 0;
    for (const char* l : kLines) {
        dialog += (dialog.empty() ? " Speaker " : "\n Speaker ") + std::to_string(speaker) + ": " + l;
        speaker = 1 - speaker;
    }

    vv::VibeVoiceTTSParams p;
    p.ref_audio_paths   = {env[2], env[3]};
    p.max_speech_frames = 200;
    p.n_diffusion_steps = 20;
    p.cfg_scale         = 1.3f;
    p.seed              = 42;
    p.verbose           = false;

    std::vector<float> samples;
    if (vv::vibevoice_tts_generate(&m15, dialog, p, &samples) != 0 || samples.empty()) {
        std::fprintf(stderr, "FAIL: tts produced no audio\n"); return 4;
    }
    std::printf("[multi] TTS produced %zu samples (%.2fs)\n", samples.size(), samples.size() / 24000.0);

    vv_audio a{};
    a.samples     = samples.data();
    a.n_samples   = samples.size();
    a.sample_rate = 24000;
    a.channels    = 1;
    const char* wav = "vibevoice_15b_multi.wav";
    if (vv::save_wav_pcm16(wav, a) != 0) { std::fprintf(stderr, "FAIL: save wav\n"); return 5; }

    // ---- 3. hear it ----
    const int rc = hear(wav, url);
    if (rc == 1) { std::fprintf(stderr, "FAIL: the dialog's lines are not heard in order\n"); return 7; }
    if (rc != 0) { std::fprintf(stderr, "FAIL: hear.py could not transcribe (rc=%d)\n", rc); return 8; }
    return 0;
}
