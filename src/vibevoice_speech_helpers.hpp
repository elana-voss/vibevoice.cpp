#ifndef VIBEVOICE_SPEECH_HELPERS_HPP
#define VIBEVOICE_SPEECH_HELPERS_HPP

// Speech-pipeline helpers the 1.5B (vibevoice_tts_15b.cpp) and the
// Realtime-0.5B (vibevoice_tts.cpp, the connector) share; implemented in
// src/vibevoice_speech_helpers.cpp.

#include "acoustic_tokenizer.hpp"

#include <vector>

struct ggml_tensor;

namespace vv::detail {

// The whole buffer in one encoder graph on the active backend (run_encoder_buf
// calls it for a buffer of one segment or less; the chunked paths' tests
// compare against it). Outputs as run_encoder_buf's.
bool run_encoder_single_shot(const EncoderWeights& w, const AcousticConfig& cfg,
                             const std::vector<float>& audio,
                             std::vector<float>* latents,
                             int* T_compressed);

// Long-form encoder forward, chunked with a streaming cache. Returns false on failure; on success `*latents` holds
// `vae_dim * (*T_compressed)` floats and `*T_compressed` is the number of
// compressed frames (= ceil(samples / 3200)).
bool run_encoder_buf(const EncoderWeights& w, const AcousticConfig& cfg,
                     const std::vector<float>& audio,
                     std::vector<float>* latents,
                     int* T_compressed);

// One chunk of a streaming encode: `cache` carries each conv's left context
// from the chunk before (set cache.is_first_chunk on the first). On success
// `*latents` holds vae_dim * (*T_compressed) floats.
bool run_encoder_chunk_streaming(const EncoderWeights& w, const AcousticConfig& cfg,
                                 const std::vector<float>& audio, StreamingCache& cache,
                                 std::vector<float>* latents, int* T_compressed);

// Speech connector: y = fc2(rmsnorm(fc1(x)) * norm_w), eps 1e-6; the
// biases and norm_w may be null. Empty on a graph failure.
//   x: [latent_dim, T] (column-major / ggml ne[0]=latent_dim, ne[1]=T)
//   y: [hidden,    T]
std::vector<float> run_connector(struct ggml_tensor* fc1_w,
                                 struct ggml_tensor* fc1_b,
                                 struct ggml_tensor* norm_w,
                                 struct ggml_tensor* fc2_w,
                                 struct ggml_tensor* fc2_b,
                                 const float* x,
                                 int latent_dim, int T, int hidden);

// LM head over the final hidden state only. Returns the `vocab_size`-long
// logits vector.
std::vector<float> lm_head_logits_last(struct ggml_tensor* lm_head_w,
                                       const std::vector<float>& hidden_last,
                                       int hidden, int vocab);

}  // namespace vv::detail

#endif  // VIBEVOICE_SPEECH_HELPERS_HPP
