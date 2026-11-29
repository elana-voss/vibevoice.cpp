// Multi-speaker render test for the 1.5B path.
//
// Synthesize a three-line dialog conditioned on two reference WAVs
// (Speaker 0 + Speaker 1) and check that the render succeeds, gives at
// least one second of audio and saves as a WAV.
//
// Skips with rc=77 unless these env vars all point at valid files:
//   VIBEVOICE_TTS_15B_MODEL  -> 1.5B gguf
//   VIBEVOICE_TOKENIZER      -> tokenizer gguf
//   VIBEVOICE_REF_WAV        -> Speaker 0's reference (24 kHz mono)
//   VIBEVOICE_REF_WAV_2      -> Speaker 1's reference (24 kHz mono)

#include "audio_io.hpp"
#include "vibevoice_tts.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main() {
    const char* tts15b = std::getenv("VIBEVOICE_TTS_15B_MODEL");
    const char* tok_p  = std::getenv("VIBEVOICE_TOKENIZER");
    const char* ref_a  = std::getenv("VIBEVOICE_REF_WAV");
    const char* ref_b  = std::getenv("VIBEVOICE_REF_WAV_2");

    if (!file_ok(tts15b) || !file_ok(tok_p) || !file_ok(ref_a) || !file_ok(ref_b)) {
        std::fprintf(stderr,
            "skip: multi-speaker test needs VIBEVOICE_{TTS_15B_MODEL,"
            "TOKENIZER,REF_WAV,REF_WAV_2} all set to valid "
            "files (got 15b=%s tok=%s ref0=%s ref1=%s)\n",
            tts15b ? tts15b : "(null)", tok_p ? tok_p : "(null)",
            ref_a ? ref_a : "(null)", ref_b ? ref_b : "(null)");
        return 77;
    }

    // ---- 1. load 1.5B + tokenizer ----
    vv::VibeVoiceModel m15;
    if (!vv::vibevoice_load(tts15b, &m15)) { std::fprintf(stderr, "FAIL: load 1.5B\n"); return 1; }
    if (!m15.tokenizer.load_from_file(tok_p)) { std::fprintf(stderr, "FAIL: tokenizer load\n"); return 2; }
    if (m15.variant != "1.5b") {
        std::fprintf(stderr, "FAIL: variant=%s want 1.5b\n", m15.variant.c_str());
        return 3;
    }

    // ---- 2. synthesize the dialog ----
    // The 1.5B model uses the Text-input dialog as a "schedule" of
    // turns; with only two lines in the script it tends to emit
    // speech_end after speaker 0's turn. A third line gives it enough
    // runway to switch voices.
    const std::string dialog =
        " Speaker 0: Hello there, this is the first speaker.\n"
        " Speaker 1: And this is the second speaker responding.\n"
        " Speaker 0: Nice to meet you.";

    vv::VibeVoiceTTSParams p;
    p.ref_audio_paths   = {ref_a, ref_b};
    p.max_speech_frames = 200;
    p.n_diffusion_steps = 20;
    p.cfg_scale         = 1.3f;
    p.seed              = 42;
    p.verbose           = false;

    std::vector<float> samples;
    if (vv::vibevoice_tts_generate(&m15, dialog, p, &samples) != 0
        || samples.empty()) {
        std::fprintf(stderr, "FAIL: tts produced no audio\n"); return 4;
    }
    std::printf("[multi] TTS produced %zu samples (%.2fs)\n",
                samples.size(), samples.size() / 24000.0);
    if (samples.size() < 24000) {
        std::fprintf(stderr, "FAIL: under one second of audio for three lines\n"); return 6;
    }

    vv_audio a{};
    a.samples     = samples.data();
    a.n_samples   = samples.size();
    a.sample_rate = 24000;
    a.channels    = 1;
    if (vv::save_wav_pcm16("vibevoice_15b_multi.wav", a) != 0) {
        std::fprintf(stderr, "FAIL: save wav\n"); return 5;
    }
    return 0;
}
