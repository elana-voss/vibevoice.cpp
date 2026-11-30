// Encoder chunked-vs-single-shot parity test.
//
// The acoustic / semantic encoders are causal stacks of conv1d + ConvNeXt
// blocks. Upstream's streaming path keeps a per-conv1d cache of the last
// `kernel_size - 1 - (stride - 1)` samples and feeds it as left context
// for the next chunk; that makes chunked encoding bit-identical (modulo
// floating-point noise) to a single-shot encode.
//
// It pins the product's chunked path (src/vibevoice_speech_helpers.cpp) on
// the 1.5B model's acoustic encoder against the product's single-shot encode
// (run_encoder_single_shot), the difference's RMSE under 1 % of the latents' RMS:
//   1. run_encoder_chunk_streaming over 4 equal chunks with one cache: the
//      graph kept in the cache and reused per chunk, rebuilt for the final.
//   2. run_encoder_buf on the whole buffer, the call that encodes the 1.5B's
//      reference voice: on CUDA it splits 64000 samples into 2 s chunks
//      (48000 + 16000) itself; on the CPU (10 s chunks) it encodes in one go.
//
// Skips (rc=77) by name unless VIBEVOICE_TTS_15B_MODEL names a file. Gated by
// VIBEVOICE_TEST_LARGE in CMake.

#include "acoustic_tokenizer.hpp"
#include "vibevoice_speech_helpers.hpp"
#include "vibevoice_tts.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// 0 when `got` matches the single-shot `ref` within 1 % relative RMSE; else
// the failing code, the numbers printed under `name`.
int compare(const char* name, const std::vector<float>& ref, int ref_Tc,
            const std::vector<float>& got, int got_Tc) {
    if (got_Tc != ref_Tc || got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL %s: %d frames (%zu floats) != single-shot %d (%zu)\n",
                     name, got_Tc, got.size(), ref_Tc, ref.size());
        return 5;
    }
    double max_abs = 0.0, sum_sq_diff = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - got[i];
        max_abs = std::max(max_abs, std::fabs(d));
        sum_sq_diff += d * d;
        sum_sq_ref  += static_cast<double>(ref[i]) * ref[i];
    }
    const double rmse = std::sqrt(sum_sq_diff / ref.size());
    const double rms_ref = std::sqrt(sum_sq_ref / ref.size());
    std::printf("%s: max_abs=%.4f rmse=%.4f rms_ref=%.4f rmse/rms=%.3f\n",
                name, max_abs, rmse, rms_ref, rmse / std::max(rms_ref, 1e-12));
    if (!std::isfinite(sum_sq_diff) || !std::isfinite(sum_sq_ref) || !(rms_ref > 0.0)) {
        std::fprintf(stderr, "FAIL %s: encoder output is NaN, infinite or all zero\n", name);
        return 7;
    }
    // With the streaming cache, the only difference from single-shot should
    // be fp16 accumulation noise inside each conv1d. Anything over 1 %
    // relative RMSE means the cache is missing a layer or saving the wrong
    // slice.
    if (rmse / rms_ref > 0.01) {
        std::fprintf(stderr, "FAIL %s: chunked encoder diverges from single-shot\n", name);
        return 6;
    }
    return 0;
}

}  // namespace

int main() {
    std::vector<const char*> env;
    if (!need_files("test_encoder_chunked_parity", {"VIBEVOICE_TTS_15B_MODEL"}, &env)) return 77;
    const char* model_env = env[0];

    vv::VibeVoiceModel model;
    if (!vv::vibevoice_load(model_env, &model)) {
        std::fprintf(stderr, "FAIL: load %s\n", model_env);
        return 1;
    }
    if (model.variant != "1.5b") {
        std::fprintf(stderr, "FAIL: expected 1.5b, got %s\n", model.variant.c_str());
        return 2;
    }

    // Synthetic audio: 64000 samples (2.67 s) of mixed sines so each conv
    // layer sees structure (a single tone leaves most channels at zero and
    // hides streaming bugs because zero × anything = 0). One graph on CUDA
    // takes at most 65535 samples (ggml-cuda's IM2COL grid; see
    // run_encoder_buf), so the single-shot reference stays under it.
    constexpr int kSampleRate    = 24000;
    constexpr int kCompressRatio = 3200;
    constexpr int kChunks        = 4;
    const int T = kChunks * 5 * kCompressRatio;
    std::vector<float> audio(T);
    for (int i = 0; i < T; ++i) {
        const float t = static_cast<float>(i) / kSampleRate;
        audio[i] = 0.20f * std::sin(2.0f * 3.14159265f * 200.0f * t)
                + 0.10f * std::sin(2.0f * 3.14159265f * 800.0f * t)
                + 0.05f * std::sin(2.0f * 3.14159265f * 3000.0f * t);
    }

    // ---- Reference: single-shot encode of the whole buffer ----
    std::vector<float> ref_latents;
    int ref_Tc = 0;
    if (!vv::detail::run_encoder_single_shot(model.at_enc, model.cfg.acoustic, audio,
                                             &ref_latents, &ref_Tc)) {
        std::fprintf(stderr, "FAIL: single-shot encode\n"); return 3;
    }
    std::printf("single-shot: %d frames, %zu floats\n", ref_Tc, ref_latents.size());

    // ---- 1. The product's chunk step: 4 chunks of 5 frames, one cache ----
    const int chunk_samples = T / kChunks;
    std::vector<float> chunked;
    int chunked_Tc = 0;
    vv::StreamingCache cache;
    cache.is_first_chunk = true;
    for (int off = 0; off < T; off += chunk_samples) {
        const int end = std::min(off + chunk_samples, T);
        cache.is_final_chunk = (end == T);
        const std::vector<float> seg(audio.begin() + off, audio.begin() + end);
        std::vector<float> seg_lat;
        int seg_T = 0;
        if (!vv::detail::run_encoder_chunk_streaming(model.at_enc, model.cfg.acoustic,
                                                     seg, cache, &seg_lat, &seg_T)) {
            std::fprintf(stderr, "FAIL: run_encoder_chunk_streaming at sample %d\n", off);
            return 4;
        }
        chunked.insert(chunked.end(), seg_lat.begin(), seg_lat.end());
        chunked_Tc += seg_T;
    }
    if (int rc = compare("run_encoder_chunk_streaming x4", ref_latents, ref_Tc,
                         chunked, chunked_Tc)) return rc;

    // ---- 2. The product's long-form encode, chunking by itself ----
    std::vector<float> buf_latents;
    int buf_Tc = 0;
    if (!vv::detail::run_encoder_buf(model.at_enc, model.cfg.acoustic, audio,
                                     &buf_latents, &buf_Tc)) {
        std::fprintf(stderr, "FAIL: run_encoder_buf\n"); return 4;
    }
    if (int rc = compare("run_encoder_buf", ref_latents, ref_Tc, buf_latents, buf_Tc))
        return 10 + rc;
    return 0;
}
