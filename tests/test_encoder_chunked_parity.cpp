// Encoder chunked-vs-single-shot parity test.
//
// The acoustic / semantic encoders are causal stacks of conv1d + ConvNeXt
// blocks. Upstream's streaming path keeps a per-conv1d cache of the last
// `kernel_size - 1 - (stride - 1)` samples and feeds it as left context
// for the next chunk; that makes chunked encoding bit-identical (modulo
// floating-point noise) to a single-shot encode.
//
// It pins the product's chunked path (src/vibevoice_speech_helpers.cpp) on
// the 1.5B model's acoustic encoder against this test's own single-shot
// encode, max-abs of the difference under a small tolerance:
//   1. run_encoder_chunk_streaming over 4 equal chunks with one cache: the
//      graph kept in the cache and reused per chunk, rebuilt for the final.
//   2. run_encoder_buf on the whole buffer, the call that encodes the 1.5B's
//      reference voice: on CUDA it splits 64000 samples into 2 s chunks
//      (48000 + 16000) itself; on the CPU (10 s chunks) it encodes in one go.
//
// Skips (rc=77) unless VIBEVOICE_TTS_15B_MODEL is set. Gated by
// VIBEVOICE_TEST_LARGE in CMake.

#include "acoustic_tokenizer.hpp"
#include "backend.hpp"
#include "ggml-cpu.h"
#include "ggml.h"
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

// Run the encoder on a full audio buffer in one ggml graph, on the active
// backend (the model's weights live there).
// Returns latents in [vae_dim, T_compressed] row-major (vae_dim innermost).
bool encode(const vv::EncoderWeights& w, const vv::AcousticConfig& cfg,
            const std::vector<float>& audio,
            std::vector<float>* out_latents,
            int* out_T_compressed) {
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 16384
               + ggml_graph_overhead_custom(16384, false);
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);
    if (!ctx) return false;
    const int T = static_cast<int>(audio.size());
    struct ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, 1, 1);
    struct ggml_tensor* y_raw = vv::encoder_forward(ctx, x, w, cfg);
    struct ggml_tensor* y = ggml_cont(ctx, ggml_permute(ctx, y_raw, 1, 0, 2, 3));
    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return false; }
    ggml_backend_tensor_set(x, audio.data(), 0, sizeof(float) * T);
    if (!vv::compute_graph(gf)) {
        ggml_backend_buffer_free(in_buf); ggml_free(ctx); return false;
    }
    const int latent_dim = static_cast<int>(y->ne[0]);
    *out_T_compressed = static_cast<int>(y->ne[1]);
    out_latents->assign(static_cast<size_t>(latent_dim) * (*out_T_compressed), 0.0f);
    ggml_backend_tensor_get(y, out_latents->data(), 0, sizeof(float) * out_latents->size());
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return true;
}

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
    const char* model_env = std::getenv("VIBEVOICE_TTS_15B_MODEL");
    if (!file_ok(model_env)) {
        std::fprintf(stderr,
            "skip: set VIBEVOICE_TTS_15B_MODEL to a converted 1.5B gguf path\n");
        return 77;
    }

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
    if (!encode(model.at_enc, model.cfg.acoustic, audio, &ref_latents, &ref_Tc)) {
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
