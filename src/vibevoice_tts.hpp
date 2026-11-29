#ifndef VIBEVOICE_TTS_HPP
#define VIBEVOICE_TTS_HPP

// VibeVoice realtime-TTS orchestrator.
//
// Loads everything from a single model .gguf (huggingface.co/mudler/vibevoice.cpp-models)
// and exposes a `generate(text)` call
// that returns 24 kHz mono audio.
//
// Architecture (mirrors microsoft/VibeVoice-Realtime-0.5B):
//   text_ids
//     -> embed via lm.tok_embd
//     -> language_model (lower 4 layers, no final norm)         [stack 1]
//     -> spliced into TTS LM tail + tts_input_types[1] (text)
//     -> tts_language_model (upper 20 layers, with final norm)  [stack 2]
//     -> last hidden = condition for diffusion head
//     -> DPM-Solver++ samples a 64-D speech latent
//     -> acoustic decoder produces ~1600 samples per latent
//     -> acoustic_connector(latent) becomes next-step input embed
//     -> stack 2 again with type=speech, then EOS classifier check
//     -> repeat until EOS or max_speech_frames
//
// CFG samples the positive and the negative condition side by side; the
// voice file supplies the starting K/V caches (the negative branch's too,
// where it has one). Defaults for both models: 5 steps, cfg 1.5, seed 1234.

#include "acoustic_tokenizer.hpp"
#include "diffusion_head.hpp"
#include "dpm_solver.hpp"
#include "model_loader.hpp"
#include "qwen2.hpp"
#include "tokenizer.hpp"
#include "voice_store.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vv {

struct VibeVoiceConfig {
    // LM (Qwen2)
    int     hidden        = 0;
    int     n_layers_lm   = 0;
    int     n_layers_tlm  = 0;
    int     n_heads       = 0;
    int     n_kv_heads    = 0;
    int     head_dim      = 0;
    int     vocab_size    = 0;
    float   rope_theta    = 1.0e6f;
    float   rms_norm_eps  = 1.0e-6f;
    // The positions the LM was trained for; bounds the speech length.
    int     max_position  = 0;
    // Diffusion head
    int     latent        = 64;
    int     head_layers   = 4;
    float   ffn_ratio     = 3.0f;
    float   head_eps      = 1.0e-5f;  // diffusion_head_config.rms_norm_eps
    int     freq_size     = 256;
    // Acoustic decoder
    int     vae_dim       = 64;
    AcousticConfig acoustic;
    // Audio
    int     sample_rate   = 24000;
    // Speech latent normalization
    float   speech_scaling = 1.0f;
    float   speech_bias    = 0.0f;
};

struct VibeVoiceWeights {
    // ---- LM ----
    struct ggml_tensor*               lm_tok_embd  = nullptr;
    std::vector<Qwen2LayerWeights>    lm_layers;             // size n_layers_lm
    std::vector<Qwen2LayerWeights>    tlm_layers;            // size n_layers_tlm
    struct ggml_tensor*               tlm_output_norm = nullptr;
    struct ggml_tensor*               tts_input_types = nullptr;  // [hidden, 2]

    // ---- connector / EOS ----
    struct ggml_tensor* ac_fc1_w = nullptr, *ac_fc1_b = nullptr;
    struct ggml_tensor* ac_norm  = nullptr;
    struct ggml_tensor* ac_fc2_w = nullptr, *ac_fc2_b = nullptr;
    struct ggml_tensor* eos_fc1_w = nullptr, *eos_fc1_b = nullptr;
    struct ggml_tensor* eos_fc2_w = nullptr, *eos_fc2_b = nullptr;

    // ---- diffusion head ----
    DiffusionHeadWeights dh;

    // ---- acoustic decoder ----
    DecoderWeights at_dec;
};

// Per-layer KV cache stored on the CPU as raw float buffers. Each layer
// holds k, v of shape [head_dim, n_kv_heads, past_len, B=1] in ggml's
// convention. Shared by both the TTS and ASR orchestrators.
struct LayerKV {
    std::vector<float> k;
    std::vector<float> v;
    int                past_len = 0;
};

struct VibeVoiceModel {
    ModelLoader      loader;
    VibeVoiceConfig  cfg;
    VibeVoiceWeights w;
    DPMSolverGraphs  solver_graphs;    // the speech sampler's state on w.dh
    Tokenizer        tokenizer;        // optional, set externally

    // Set during vibevoice_load: "realtime-0.5b", "asr-7b", or "vibepod-1.5b".
    std::string      variant;

    // ---- ASR-specific weights (only populated when variant == "asr-7b") ----
    EncoderWeights   at_enc;
    EncoderWeights   st_enc;
    AcousticConfig   semantic_cfg;
    int              semantic_vae_dim = 128;
    struct ggml_tensor* sc_fc1_w  = nullptr; struct ggml_tensor* sc_fc1_b = nullptr;
    struct ggml_tensor* sc_norm   = nullptr;
    struct ggml_tensor* sc_fc2_w  = nullptr; struct ggml_tensor* sc_fc2_b = nullptr;
    struct ggml_tensor* lm_head   = nullptr;

    // The 1.5B's encoded reference voices, kept while this model is loaded.
    VoiceStore       voice_store;

    VibeVoiceModel() = default;
    VibeVoiceModel(const VibeVoiceModel&) = delete;
    VibeVoiceModel& operator=(const VibeVoiceModel&) = delete;
};

bool vibevoice_load(const std::string& gguf_path, VibeVoiceModel* out);

// The diffusion head's settings from the model's: its RMSNorm takes the
// diffusion_head_config's eps, not the decoder's.
DiffusionHeadConfig diffusion_head_config(const VibeVoiceConfig& cfg);

// A pre-baked voice prompt (system prompt + voice audio prefix) loaded from
// voice .gguf (huggingface.co/mudler/vibevoice.cpp-models). Without this the orchestrator runs
// without speaker context and produces low-amplitude/incoherent audio.
struct VibeVoiceVoice {
    int                  seq_lm  = 0;
    int                  seq_tlm = 0;
    std::vector<LayerKV> kv_lm;
    std::vector<LayerKV> kv_tlm;
    std::vector<float>   tlm_last_hidden;       // [hidden]

    // Negative branch (for classifier-free guidance). Optional — older
    // voice .gguf files won't have these populated.
    bool                 has_neg     = false;
    int                  seq_neg_lm  = 0;
    int                  seq_neg_tlm = 0;
    std::vector<LayerKV> kv_neg_lm;
    std::vector<LayerKV> kv_neg_tlm;
    std::vector<float>   neg_tlm_last_hidden;   // [hidden]
};

bool vibevoice_voice_load(const std::string&     path,
                          const VibeVoiceModel&  model,
                          VibeVoiceVoice*        out);

// The seed used when none is given: the checks of the defaults ran with it.
constexpr uint32_t kDefaultSeed = 1234;

// The most speech frames a render may take, a stop for one whose
// end-of-speech never comes, by the model's own rule:
//   realtime-0.5b: max_position - prompt_len (Microsoft's
//     modeling_vibevoice_streaming_inference.py, generate()), prompt_len the
//     voice prefix plus the text tokens, so no position past the model's;
//   1.5b: min(max_position - prompt_len, 2.0 x prompt_len) (Microsoft's
//     modeling_vibevoice_inference.py, generate(): max_length_times 2;
//     removed from microsoft/VibeVoice, kept at
//     github.com/vibevoice-community/VibeVoice).
// asked > 0 overrides the rule, but never past max_position - prompt_len.
int speech_frame_limit(const std::string& variant, int max_position,
                       int prompt_len, int asked);

struct VibeVoiceTTSParams {
    // realtime-0.5b conditioning: a pre-baked voice gguf wrapped in
    // VibeVoiceVoice (load with vibevoice_voice_load). Ignored when the
    // model is a 1.5b variant.
    const VibeVoiceVoice* voice = nullptr;

    // 1.5b conditioning: one reference WAV per speaker. Each WAV is
    // loaded every render and encoded through at_enc + the acoustic
    // connector (the encoder's means kept in the model's voice_store for
    // the next render with the same samples) and spliced into the prompt's Voice-input block for that
    // speaker. Ignored when the model is a realtime-0.5b variant.
    //
    // Single-speaker: pass a one-element vector. Multi-speaker: pass
    // one entry per distinct Speaker {N}: in the dialog. The user's
    // `text` should then itself contain `Speaker 0: ...`,
    // `Speaker 1: ...` lines (auto-wrapped as Speaker 0 if it doesn't).
    std::vector<std::string> ref_audio_paths;

    // 0: the model's own limit (speech_frame_limit); > 0 overrides it.
    // The 1.5B counts steps (speech frames and its start/end tokens).
    int      max_speech_frames = 0;
    // 0 = the default for both models: cfg 1.5, 5 steps.
    float    cfg_scale         = 0.0f;
    int      n_diffusion_steps = 0;
    // Realtime-0.5B: decode once this many new frames wait (or at the end);
    // 0 = every speech window (6 frames). vibevoice_tts_generate sets 12.
    int      min_decode_frames = 0;
    // kDefaultSeed unless set; 0 asks for a random seed.
    uint32_t seed              = kDefaultSeed;
    bool     verbose           = false;
    // Asked before a render starts and once per speech window (0.5B) or
    // step (1.5B); true stops it with VV_ERR_CANCELLED and no audio. Empty:
    // never. It must read no model state and draw no random number.
    std::function<bool()> cancelled;
};

// Generate audio for `text`. Dispatches on `model->variant`:
//   * realtime-0.5b -> uses `p.voice` (pre-baked voice gguf state).
//   * 1.5b          -> uses `p.ref_audio_path` (raw reference WAV;
//                     runtime voice cloning, no separate voice gguf).
// Output samples are 24 kHz mono float32. Returns 0 on success.
int vibevoice_tts_generate(VibeVoiceModel*           model,
                           const std::string&        text,
                           const VibeVoiceTTSParams& p,
                           std::vector<float>*       samples);

// Callback delivering each decoded audio chunk (24 kHz mono float32) as soon
// as it is produced. Return false to abort generation early and cleanly.
using vv_pcm_chunk_cb = std::function<bool(const float* samples, int n_samples)>;

// Streaming counterpart of vibevoice_tts_generate for the realtime-0.5b model.
// The LM window loop is interleaved with acoustic decode: each completed speech
// window's latents are decoded incrementally (threaded through a shared decoder
// StreamingCache, so concatenating every chunk is bit-exact vs a single-shot
// decode of the whole sequence) and handed to `on_chunk`. If `on_chunk` returns
// false the run stops early and returns 0. Realtime-0.5b only (1.5b is not
// supported here — call vibevoice_tts_generate for that). Returns 0 on success.
int vibevoice_tts_generate_streaming(VibeVoiceModel*           model,
                                     const std::string&        text,
                                     const VibeVoiceTTSParams& p,
                                     const vv_pcm_chunk_cb&    on_chunk);

// Decode a full latent sequence to 24 kHz mono float32 audio in one pass.
// `latents` is per-frame [latent] (frame-major, latent-fastest); the decoder's
// ggml-order packing ([n_frames, vae_dim]) is applied internally. Returns the
// waveform, or empty on failure.
std::vector<float> decode_latent_sequence(const VibeVoiceConfig&  cfg,
                                          const VibeVoiceWeights& w,
                                          const float*            latents,
                                          int                     n_frames);

// The most frames one run_decoder_chunk_streaming call is given, so a
// whole render's latents fit the card.
constexpr int kMaxDecodeFrames = 18;

// Streaming decode of ONE chunk of `n_frames` latent frames (same frame-major
// layout as decode_latent_sequence). Threads `cache` through every decoder
// conv so concatenating each chunk's audio is bit-exact vs a single-shot
// decode_latent_sequence. Set is_first on the first chunk, is_final on the
// last. Fills *audio_out with the chunk's samples. Returns false on failure.
bool run_decoder_chunk_streaming(const VibeVoiceConfig&  cfg,
                                 const VibeVoiceWeights& w,
                                 const float*            scaled_latents,
                                 int                     n_frames,
                                 StreamingCache&         cache,
                                 bool                    is_first,
                                 bool                    is_final,
                                 std::vector<float>*     audio_out);

}  // namespace vv

#endif  // VIBEVOICE_TTS_HPP
