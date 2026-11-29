// The speech pipeline's shared steps: the acoustic and semantic encoders'
// long-form forward (single shot, or chunked with a streaming cache), the
// speech connector and the last-token LM head. The ASR, the 1.5B
// (vibevoice_tts_15b.cpp) and the Realtime-0.5B (vibevoice_tts.cpp, the
// connector) call them through vibevoice_speech_helpers.hpp.
#include "vibevoice_speech_helpers.hpp"
#include "backend.hpp"
#include "streaming_graph.hpp"

#include "ggml.h"

#include <algorithm>
#include <string>
#include <vector>

namespace vv::detail {

namespace {

constexpr int kSpeechCompressRatio = 3200;  // samples per latent frame

// Run an encoder graph on a [T, 1, 1] audio buffer.
//
// The encoder produces a tensor with ggml ne = [T_compr, vae_dim, B], i.e.
// T-fastest memory layout. The connector's `ggml_mul_mat(fc1_w, in)` needs
// `in.ne[0]` to equal `fc1_w.ne[0] = vae_dim`, so we permute to swap the
// first two dims (mirrors upstream `latents.permute(0, 2, 1)`).
//
// `single_shot` runs one ggml graph for the whole buffer; `run_encoder_buf`
// dispatches to chunked processing when the audio is too long for a single
// graph to fit in a sane memory pool. Encoder activations grow ~linearly
// with input length (the conv stack has fixed depth) so the pool size is
// sized per-sample with headroom.
bool run_encoder_single_shot(const EncoderWeights& w, const AcousticConfig& cfg,
                             const std::vector<float>& audio,
                             std::vector<float>* latents,
                             int* T_compressed) {
    const int T = static_cast<int>(audio.size());
    // Backend-aware compute: build graph in a no_alloc ctx, allocate the
    // input tensor on the active backend's buffer (intermediates handled
    // by gallocr inside vv::compute_graph), then upload audio + compute
    // + read back via backend tensor APIs.
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 32768
               + ggml_graph_overhead_custom(32768, false);
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);
    if (!ctx) return false;
    struct ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, 1, 1);
    ggml_set_name(x, "audio_in");
    struct ggml_tensor* y_raw = encoder_forward(ctx, x, w, cfg);
    // Permute (T_compr, vae_dim, B) -> (vae_dim, T_compr, B). Mirrors
    // upstream `latents.permute(0, 2, 1)`. Required because the connector's
    // ggml_mul_mat needs ne[0] = vae_dim.
    struct ggml_tensor* y = ggml_cont(ctx, ggml_permute(ctx, y_raw, 1, 0, 2, 3));
    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return false; }
    ggml_backend_tensor_set(x, audio.data(), 0, sizeof(float) * T);

    if (!vv::compute_graph(gf)) {
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        return false;
    }
    const int latent_dim = static_cast<int>(y->ne[0]);
    *T_compressed        = static_cast<int>(y->ne[1]);
    latents->assign(static_cast<size_t>(latent_dim) * (*T_compressed), 0.0f);
    ggml_backend_tensor_get(y, latents->data(), 0, sizeof(float) * latents->size());
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return true;
}

}  // namespace

// One streaming chunk on the encoder graph kept in `cache` (built on its
// first chunk), each conv's input tail kept there for the next call.
bool run_encoder_chunk_streaming(const EncoderWeights& w, const AcousticConfig& cfg,
                                  const std::vector<float>& audio,
                                  StreamingCache&  cache,
                                  std::vector<float>* latents,
                                  int* T_compressed) {
    int64_t out_ne[2] = {0, 0};
    if (!run_streaming_chunk(
            cache, audio.data(), static_cast<int64_t>(audio.size()), 1,
            [&](ggml_context* ctx, ggml_tensor* x) -> ggml_tensor* {
                ggml_tensor* y = encoder_forward_streaming(ctx, x, w, cfg, cache);
                return y ? ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)) : nullptr;
            },
            latents, out_ne)) return false;
    *T_compressed = static_cast<int>(out_ne[1]);  // [latent_dim, T]
    return true;
}

// Long-form encode. Splits the input audio into ≤kSegmentSamples chunks
// aligned to the kSpeechCompressRatio (3200 samples = one output frame),
// runs them through encoder_forward_streaming with a shared StreamingCache
// so each chunk's conv1d layers see the previous chunk's tail as left
// context. Concatenates the per-chunk latents along the time axis. The
// streaming cache makes chunked output bit-exact with single-shot — see
// VibeVoiceTokenizerStreamingCache in upstream
// vibevoice/modular/modular_vibevoice_tokenizer.py.
bool run_encoder_buf(const EncoderWeights& w, const AcousticConfig& cfg,
                     const std::vector<float>& audio,
                     std::vector<float>* latents,
                     int* T_compressed) {
    // Chunk size depends on the active backend:
    //   * CPU:  10 s (240 k samples) — bounded by per-chunk pool memory.
    //   * CUDA:  2 s ( 48 k samples) — bounded by ggml-cuda's IM2COL kernel,
    //            which encodes the stem conv's output time as gridDim.y
    //            (capped at 65535). At 24 kHz, 2.73 s already maxes that
    //            out, so 2 s gives a small safety margin.
    // The streaming cache (entry.prefix + entry.next_view) makes
    // chunk-vs-single-shot output bit-exact regardless of chunk size.
    constexpr int kSampleRate = 24000;
    const ggml_backend_t b = vv::backend();
    const bool is_cuda = b && std::string(ggml_backend_name(b)).find("CUDA") != std::string::npos;
    const int kSecondsPerSegment = is_cuda ? 2 : 10;
    const int kSegmentSamples    = kSecondsPerSegment * kSampleRate;

    const int T = static_cast<int>(audio.size());
    if (T <= kSegmentSamples) {
        return run_encoder_single_shot(w, cfg, audio, latents, T_compressed);
    }

    // Chunk on multiples of the compression ratio so each chunk produces a
    // whole number of latent frames and the concatenation lines up.
    const int chunk_samples = (kSegmentSamples / kSpeechCompressRatio)
                              * kSpeechCompressRatio;

    StreamingCache cache;
    cache.is_first_chunk = true;

    std::vector<float> all;
    int total_frames = 0;
    int latent_dim = 0;

    for (int off = 0; off < T; off += chunk_samples) {
        const int end = std::min(off + chunk_samples, T);
        cache.is_final_chunk = (end == T);
        std::vector<float> seg(audio.begin() + off, audio.begin() + end);
        std::vector<float> seg_lat;
        int seg_T = 0;
        if (!run_encoder_chunk_streaming(w, cfg, seg, cache, &seg_lat, &seg_T))
            return false;
        if (seg_T == 0) continue;
        if (latent_dim == 0)
            latent_dim = static_cast<int>(seg_lat.size() / seg_T);
        all.insert(all.end(), seg_lat.begin(), seg_lat.end());
        total_frames += seg_T;
    }

    if (latent_dim == 0 || total_frames == 0) return false;
    *latents       = std::move(all);
    *T_compressed  = total_frames;
    return true;
}

// Compute lm_head logits for the LAST token only.
std::vector<float> lm_head_logits_last(struct ggml_tensor* lm_head_w,
                                       const std::vector<float>& hidden_last,
                                       int hidden, int vocab) {
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);

    struct ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    ggml_set_name(x, "lm_head_in");
    ggml_set_input(x);
    struct ggml_tensor* logits = ggml_mul_mat(ctx, lm_head_w, x);
    struct ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);

    if (!vv::alloc_graph(gf)) { ggml_free(ctx); return {}; }
    ggml_backend_tensor_set(x, hidden_last.data(), 0, sizeof(float) * hidden);

    std::vector<float> out;
    if (vv::compute_graph_allocated(gf)) {
        out.assign(vocab, 0.0f);
        ggml_backend_tensor_get(logits, out.data(), 0, sizeof(float) * vocab);
    }
    ggml_free(ctx);
    return out;
}

std::vector<float> run_connector(struct ggml_tensor* fc1_w,
                                 struct ggml_tensor* fc1_b,
                                 struct ggml_tensor* norm_w,
                                 struct ggml_tensor* fc2_w,
                                 struct ggml_tensor* fc2_b,
                                 const float* x,
                                 int latent_dim, int T, int hidden) {
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 256
               + ggml_graph_overhead();
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);

    struct ggml_tensor* in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent_dim, T);
    ggml_set_name(in, "connector_in");
    ggml_set_input(in);
    struct ggml_tensor* h = ggml_mul_mat(ctx, fc1_w, in);
    if (fc1_b) h = ggml_add(ctx, h, fc1_b);
    h = ggml_rms_norm(ctx, h, 1e-6f);
    if (norm_w) h = ggml_mul(ctx, h, norm_w);
    h = ggml_mul_mat(ctx, fc2_w, h);
    if (fc2_b) h = ggml_add(ctx, h, fc2_b);

    struct ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, h);

    if (!vv::alloc_graph(gf)) { ggml_free(ctx); return {}; }
    ggml_backend_tensor_set(in, x, 0, sizeof(float) * latent_dim * T);

    std::vector<float> out;
    if (vv::compute_graph_allocated(gf)) {
        out.assign(static_cast<size_t>(hidden) * T, 0.0f);
        ggml_backend_tensor_get(h, out.data(), 0, sizeof(float) * out.size());
    }
    ggml_free(ctx);
    return out;
}

}  // namespace vv::detail
