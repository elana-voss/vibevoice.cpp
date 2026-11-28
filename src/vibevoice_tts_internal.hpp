#ifndef VIBEVOICE_TTS_INTERNAL_HPP
#define VIBEVOICE_TTS_INTERNAL_HPP

// What vibevoice_tts.cpp (Realtime-0.5B, loaders, shared runners) and
// vibevoice_tts_15b.cpp (the 1.5B generator) share. Not installed.

#include "vibevoice_tts.hpp"

#include <random>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace vv {

// One forward pass through a Qwen2 stack over `n_new_tokens` input
// embeddings [hidden * n_new_tokens] at absolute position `pos_start`; new
// K/V go into `kvs`. Either output may be null.
bool run_qwen2_stack(struct ggml_context* ctx_ext,
                     const VibeVoiceConfig& cfg,
                     const std::vector<Qwen2LayerWeights>& layers,
                     struct ggml_tensor*  output_norm,
                     int                  pos_start,
                     int                  n_new_tokens,
                     const float*         inputs_embeds,
                     ResidentKV*           kvs,
                     std::vector<float>*   out_hidden,
                     std::vector<float>*   out_hidden_last);

// SpeechConnector: y = fc2(rmsnorm_last_dim(fc1(x))), x [latent, B] to
// [hidden, B].
std::vector<float> run_speech_connector(const VibeVoiceConfig&  cfg,
                                        const VibeVoiceWeights& w,
                                        const float*            x,
                                        int                     B);

// Decodes per-frame latents [latent] (frame-major) to audio in one pass.
std::vector<float> decode_latent_sequence(const VibeVoiceConfig&  cfg,
                                          const VibeVoiceWeights& w,
                                          const float*            latents,
                                          int                     n_frames);

// The 1.5B generator (vibevoice_tts_15b.cpp); `p` has the model defaults
// applied.
int tts_15b_generate(VibeVoiceModel*            model,
                     const std::string&         text,
                     const VibeVoiceTTSParams&  p,
                     std::vector<float>*        samples);

// The 1.5B prompt's script, the lines after " Text input:\n", as Microsoft's
// VibeVoiceProcessor._parse_script makes them: one " Speaker N: <text>\n"
// per "Speaker N:" line, its text trimmed, ids shifted down when the lowest
// is above 0. A line without a tag continues the line before it (a first
// one starts Speaker 0); text without any tag is one Speaker 0 line, its
// line breaks and runs of space one space each.
std::string script_lines_15b(const std::string& text);

// One speaker's prompt voice latents from the acoustic encoder's means, as
// Microsoft's forward_speech_features makes them: the gaussian sample
// mean + (fix_std / 0.8 * n0) * n_i (one n0 per speaker; no noise when
// `rng` is null), then (x + bias) * scaling for the acoustic connector.
void prompt_voice_latents_15b(std::vector<float>* latents, float fix_std,
                              float scaling, float bias, std::mt19937* rng);

// The next token as Microsoft's generate() picks it: the highest logit of
// speech_start, speech_end, speech_diffusion and <|endoftext|> only; -1 when
// the logits do not reach them.
int pick_speech_token_15b(const std::vector<float>& logits);

}  // namespace vv

#endif  // VIBEVOICE_TTS_INTERNAL_HPP
