// Text to speech with Realtime-0.5B (whole audio and streamed), the runners
// both models share, and the dispatch to the 1.5B generator
// (vibevoice_tts_15b.cpp). Loading is in vibevoice_tts_load.cpp.
#include "vibevoice_tts.hpp"
#include "vibevoice_tts_internal.hpp"
#include "vibevoice_speech_helpers.hpp"
#include "audio_io.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "rms_norm.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <regex>
#include <string>

namespace vv {

// ============================================================================
//  Inference
// ============================================================================

// Build & run one forward pass through a Qwen2 stack.
// `inputs_embeds`: [hidden, n_new_tokens, B=1]
// `pos_start`:     absolute position of the first new token
// `kvs`:           resident K/V cache; new K/V written via ggml_cpy at
//                  offset kvs.past_len, then kvs.past_len is advanced.
// `out_hidden`:    if non-null, all output hidden states ([hidden * n_new_tokens])
// `out_hidden_last`: if non-null, only the last token's hidden state ([hidden])
bool run_qwen2_stack(struct ggml_context* /*ctx_ext*/,
                     const VibeVoiceConfig& cfg,
                     const std::vector<Qwen2LayerWeights>& layers,
                     struct ggml_tensor*  output_norm,
                     int                  pos_start,
                     int                  n_new_tokens,
                     const float*         inputs_embeds,
                     ResidentKV*           kvs,
                     std::vector<float>*   out_hidden,            // optional
                     std::vector<float>*   out_hidden_last) {     // optional
    const int hidden = cfg.hidden;

    Qwen2Hparams hp;
    hp.hidden_size       = hidden;
    hp.n_heads           = cfg.n_heads;
    hp.n_kv_heads        = cfg.n_kv_heads;
    hp.head_dim          = cfg.head_dim;
    hp.intermediate_size = 0;
    hp.rope_theta        = cfg.rope_theta;
    hp.rms_norm_eps      = cfg.rms_norm_eps;
    hp.use_flash_attn    = vv::backend_supports_flash_attn();

    const int kv_len_old = kvs->past_len;
    const int kv_len_new = kv_len_old + n_new_tokens;

    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 16384
               + ggml_graph_overhead_custom(16384, false);
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);
    if (!ctx) return false;

    struct ggml_tensor* x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, n_new_tokens, 1);
    struct ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_new_tokens);
    struct ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_len_new, n_new_tokens);

    struct ggml_tensor* h = x;
    std::vector<struct ggml_tensor*> k_writes(layers.size()),
                                     v_writes(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        auto out = qwen2_layer_forward_resident(ctx, h, pos, mask,
                                                *kvs, static_cast<int>(li),
                                                layers[li], hp);
        h            = out.y;
        k_writes[li] = out.k_write;
        v_writes[li] = out.v_write;
    }
    if (output_norm) {
        h = rms_norm(ctx, h, output_norm, cfg.rms_norm_eps);
    }

    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 16384, false);
    // Interleave per-layer cpys (cpy_v_li MUST be in the graph before
    // attention_(li+1) is added through k_write[li+1]'s expansion - same
    // ordering rule as the ASR prefill, see test_qwen2_resident chain28
    // one-graph case).
    for (size_t li = 0; li < layers.size(); ++li) {
        ggml_build_forward_expand(gf, k_writes[li]);
        ggml_build_forward_expand(gf, v_writes[li]);
    }
    ggml_build_forward_expand(gf, h);

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return false; }

    ggml_backend_tensor_set(x, inputs_embeds, 0, sizeof(float) * hidden * n_new_tokens);
    std::vector<int32_t> pos_v(n_new_tokens);
    for (int i = 0; i < n_new_tokens; ++i) pos_v[i] = pos_start + i;
    ggml_backend_tensor_set(pos, pos_v.data(), 0, sizeof(int32_t) * n_new_tokens);
    std::vector<ggml_fp16_t> mask_v(static_cast<size_t>(kv_len_new) * n_new_tokens);
    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < n_new_tokens; ++i) {
        const int qabs = pos_start + i;
        for (int j = 0; j < kv_len_new; ++j) {
            mask_v[i * kv_len_new + j] = (j > qabs) ? f16_ninf : f16_zero;
        }
    }
    ggml_backend_tensor_set(mask, mask_v.data(), 0, sizeof(ggml_fp16_t) * mask_v.size());

    if (!vv::compute_graph(gf)) {
        ggml_backend_buffer_free(in_buf); ggml_free(ctx); return false;
    }

    if (out_hidden) {
        out_hidden->resize(static_cast<size_t>(hidden) * n_new_tokens);
        ggml_backend_tensor_get(h, out_hidden->data(), 0,
                                sizeof(float) * hidden * n_new_tokens);
    }
    if (out_hidden_last) {
        out_hidden_last->resize(hidden);
        ggml_backend_tensor_get(h, out_hidden_last->data(),
                                sizeof(float) * hidden * (n_new_tokens - 1),
                                sizeof(float) * hidden);
    }

    kvs->past_len = kv_len_new;

    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return true;
}

// SpeechConnector: y = fc2(rmsnorm_last_dim(fc1(x)))
// `x` is [latent, B], output is [hidden, B].
std::vector<float> run_speech_connector(const VibeVoiceConfig&  cfg,
                                        const VibeVoiceWeights& w,
                                        const float*            x,
                                        int                     batch) {
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 256 + ggml_graph_overhead();
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);

    const int latent = cfg.latent;
    const int hidden = cfg.hidden;
    struct ggml_tensor* in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, batch);

    struct ggml_tensor* h = ggml_mul_mat(ctx, w.ac_fc1_w, in);
    if (w.ac_fc1_b) h = ggml_add(ctx, h, w.ac_fc1_b);
    h = ggml_rms_norm(ctx, h, 1e-6f);
    h = ggml_mul(ctx, h, w.ac_norm);
    h = ggml_mul_mat(ctx, w.ac_fc2_w, h);
    if (w.ac_fc2_b) h = ggml_add(ctx, h, w.ac_fc2_b);

    struct ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, h);

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return {}; }
    ggml_backend_tensor_set(in, x, 0, sizeof(float) * latent * batch);

    std::vector<float> out;
    if (vv::compute_graph(gf)) {
        out.assign(static_cast<size_t>(hidden) * batch, 0.0f);
        ggml_backend_tensor_get(h, out.data(), 0, sizeof(float) * out.size());
    }
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return out;
}

namespace {

// EOS classifier: sigmoid(fc2(relu(fc1(x))))
float run_eos_classifier(const VibeVoiceConfig&  /*cfg*/,
                         const VibeVoiceWeights& w,
                         const float*            x_hidden) {
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);

    const int hidden = w.eos_fc1_w->ne[0];
    struct ggml_tensor* in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);

    struct ggml_tensor* h = ggml_mul_mat(ctx, w.eos_fc1_w, in);
    if (w.eos_fc1_b) h = ggml_add(ctx, h, w.eos_fc1_b);
    h = ggml_relu(ctx, h);
    h = ggml_mul_mat(ctx, w.eos_fc2_w, h);
    if (w.eos_fc2_b) h = ggml_add(ctx, h, w.eos_fc2_b);

    struct ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, h);

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return 0.0f; }
    ggml_backend_tensor_set(in, x_hidden, 0, sizeof(float) * hidden);

    float logit = 0.0f;
    if (vv::compute_graph(gf)) {
        ggml_backend_tensor_get(h, &logit, 0, sizeof(float));
    }
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return 1.0f / (1.0f + std::exp(-logit));
}

// Look up the tts_input_types embedding for a given mask (0=speech, 1=text)
// and add it (broadcast across n_tokens) into x [hidden * n_tokens].
void add_input_type_embedding(const VibeVoiceConfig& cfg,
                              const VibeVoiceWeights& w,
                              int n_tokens,
                              int type_id,                // 0 or 1
                              float* x) {
    const int hidden = cfg.hidden;
    // tts_input_types lives on the active backend's buffer; pull the row
    // once via ggml_backend_tensor_get into a CPU staging buffer.
    const size_t row_bytes = (w.tts_input_types->type == GGML_TYPE_F32)
                             ? sizeof(float) * hidden
                             : sizeof(ggml_fp16_t) * hidden;
    std::vector<uint8_t> row(row_bytes);
    ggml_backend_tensor_get(w.tts_input_types, row.data(),
                            row_bytes * static_cast<size_t>(type_id),
                            row_bytes);
    if (w.tts_input_types->type == GGML_TYPE_F32) {
        const float* emb = reinterpret_cast<const float*>(row.data());
        for (int t = 0; t < n_tokens; ++t)
            for (int i = 0; i < hidden; ++i)
                x[t * hidden + i] += emb[i];
    } else if (w.tts_input_types->type == GGML_TYPE_F16) {
        const ggml_fp16_t* emb = reinterpret_cast<const ggml_fp16_t*>(row.data());
        for (int t = 0; t < n_tokens; ++t)
            for (int i = 0; i < hidden; ++i)
                x[t * hidden + i] += ggml_fp16_to_fp32(emb[i]);
    }
}

// Repack per-frame [latent] latents (frame-major, latent-fastest) into the
// acoustic decoder's ggml order [n_frames, vae_dim] (frame-fastest, ne[0] =
// n_frames contiguous). Shared by the single-shot decode_latent_sequence and
// the streaming run_decoder_chunk_streaming so both feed the decoder
// byte-identically regardless of chunking.
std::vector<float> pack_latents_ggml_order(const float* latents,
                                           int n_frames, int latent) {
    std::vector<float> packed(static_cast<size_t>(latent) * n_frames);
    for (int t = 0; t < n_frames; ++t)
        for (int d = 0; d < latent; ++d)
            packed[static_cast<size_t>(d) * n_frames + t] =
                latents[static_cast<size_t>(t) * latent + d];
    return packed;
}

}  // namespace

// Decode a SEQUENCE of N speech latents into audio samples in a single
// decoder pass. The decoder is causal — its convolutions need to see the
// full latent trajectory to produce coherent audio. Decoding frame-by-frame
// independently zeros out the receptive field across frames and yields
// "lyric"-style noise instead of intelligible speech.
//
// `latents` is per-frame [latent] (frame-major, latent-fastest); the decoder's
// ggml order [n_frames, vae_dim] is produced internally by pack_latents_ggml_order
// so callers (and the streaming path) hand off the same frame-major layout.
std::vector<float> decode_latent_sequence(const VibeVoiceConfig&  cfg,
                                          const VibeVoiceWeights& w,
                                          const float*            latents,
                                          int                     n_frames) {
    if (n_frames <= 0) return {};
    std::vector<float> packed = pack_latents_ggml_order(latents, n_frames, cfg.latent);

    // Backend-aware compute: build the graph in a no_alloc ctx, allocate
    // leaf tensors on the active backend's buffer, upload input via
    // ggml_backend_tensor_set, and let vv::compute_graph allocate the
    // intermediates and dispatch.
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false);
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);

    struct ggml_tensor* z = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_frames, cfg.vae_dim, 1);
    ggml_set_name(z, "decode_z");

    struct ggml_tensor* y = decoder_forward(ctx, z, w.at_dec, cfg.acoustic);
    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return {}; }
    ggml_backend_tensor_set(z, packed.data(), 0,
                            sizeof(float) * cfg.vae_dim * n_frames);

    if (!vv::compute_graph(gf)) {
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        return {};
    }
    const int T_full = static_cast<int>(y->ne[0]);
    std::vector<float> samples(T_full);
    ggml_backend_tensor_get(y, samples.data(), 0, sizeof(float) * T_full);
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return samples;
}

std::vector<float> decode_latents(const VibeVoiceConfig&  cfg,
                                  const VibeVoiceWeights& w,
                                  const float*            latents,
                                  int                     n_frames) {
    std::vector<float> audio;
    StreamingCache cache;
    for (int done = 0; done < n_frames;) {
        const int n = std::min(kMaxDecodeFrames, n_frames - done);
        std::vector<float> piece;
        if (!run_decoder_chunk_streaming(cfg, w, latents + static_cast<size_t>(done) * cfg.latent,
                                         n, cache, done == 0, done + n == n_frames, &piece))
            return {};
        audio.insert(audio.end(), piece.begin(), piece.end());
        done += n;
    }
    return audio;
}

// One streaming chunk: builds the decoder graph against `cache`, runs it,
// and pulls each conv's "next view" (its input tail) into the cache for the
// next call. `scaled_latents` is this chunk's per-frame [latent] latents
// (frame-major, latent-fastest); pack_latents_ggml_order applies the identical
// transform decode_latent_sequence uses, so concatenating each chunk's audio
// is bit-exact vs a single-shot decode of the whole sequence.
bool run_decoder_chunk_streaming(const VibeVoiceConfig&  cfg,
                                 const VibeVoiceWeights& w,
                                 const float*            scaled_latents,
                                 int                     n_frames,
                                 StreamingCache&         cache,
                                 bool                    is_first,
                                 bool                    is_final,
                                 std::vector<float>*     audio_out) {
    if (!audio_out || n_frames <= 0) return false;
    cache.is_first_chunk = is_first;
    cache.is_final_chunk = is_final;

    std::vector<float> packed = pack_latents_ggml_order(scaled_latents, n_frames, cfg.latent);

    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 32768
               + ggml_graph_overhead_custom(32768, false);
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);
    if (!ctx) return false;

    struct ggml_tensor* z = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_frames, cfg.vae_dim, 1);
    ggml_set_name(z, "decode_chunk_z");
    struct ggml_tensor* y = decoder_forward_streaming(ctx, z, w.at_dec, cfg.acoustic, cache);
    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(gf, y);
    // Make the per-conv "last context" views part of the forward graph so
    // ggml computes them and their memory lives until we read it back.
    for (auto& kv : cache) {
        if (kv.second.next_view) ggml_build_forward_expand(gf, kv.second.next_view);
    }

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return false; }
    ggml_backend_tensor_set(z, packed.data(), 0,
                            sizeof(float) * cfg.vae_dim * n_frames);
    // Populate per-conv cache prefixes — zeros on the first chunk, the
    // previous chunk's tail thereafter. .data was null until the alloc above,
    // so we couldn't memcpy them inside the streaming convs.
    for (auto& kv : cache) {
        StreamingCacheEntry& e = kv.second;
        if (!e.prefix || e.T == 0) continue;
        const size_t need = static_cast<size_t>(e.T) * e.C;
        if (cache.is_first_chunk || e.data.size() != need) {
            std::vector<float> zeros(need, 0.0f);
            ggml_backend_tensor_set(e.prefix, zeros.data(), 0, sizeof(float) * need);
        } else {
            ggml_backend_tensor_set(e.prefix, e.data.data(), 0, sizeof(float) * need);
        }
    }

    if (!vv::compute_graph(gf)) {
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx); return false;
    }
    const int T_full = static_cast<int>(y->ne[0]);
    audio_out->assign(T_full, 0.0f);
    ggml_backend_tensor_get(y, audio_out->data(), 0, sizeof(float) * T_full);
    // Pull each conv's last-context view back into the cache entry's flat CPU
    // buffer for the next chunk to prepend.
    for (auto& kv : cache) {
        StreamingCacheEntry& e = kv.second;
        if (!e.next_view || e.T == 0) continue;
        const size_t n = static_cast<size_t>(e.T) * e.C;
        e.data.assign(n, 0.0f);
        ggml_backend_tensor_get(e.next_view, e.data.data(), 0, sizeof(float) * n);
        e.next_view = nullptr;
        e.prefix    = nullptr;
    }
    cache.is_first_chunk = false;
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return true;
}

namespace {
// Steps and cfg 0 take the default, 5 steps at cfg 1.5 for both models
// (Realtime-0.5B as Microsoft's realtime demo, 20 steps garbled numbers on
// small cfg changes; 1.5B read the numbers at least as often at 5/1.5 as at
// upstream's 20/1.3).
VibeVoiceTTSParams with_model_defaults(const VibeVoiceModel& m,
                                       const VibeVoiceTTSParams& p) {
    (void)m;  // one default for both variants
    VibeVoiceTTSParams r = p;
    if (r.n_diffusion_steps <= 0) r.n_diffusion_steps = 5;
    if (r.cfg_scale <= 0.0f)      r.cfg_scale         = 1.5f;
    return r;
}
}

int speech_frame_limit(const std::string& variant, int max_position,
                       int prompt_len, int asked) {
    const int by_position = std::max(0, max_position - prompt_len);
    if (asked > 0) return std::min(asked, by_position);
    if (variant == "1.5b") {
        const int by_ratio = static_cast<int>(2.0f * static_cast<float>(prompt_len));
        return std::min(by_position, by_ratio);
    }
    return by_position;
}

int vibevoice_tts_generate(VibeVoiceModel*           model,
                           const std::string&        text,
                           const VibeVoiceTTSParams& p_in,
                           std::vector<float>*       samples) {
    if (!model || !samples) return -1;
    VibeVoiceTTSParams p = with_model_defaults(*model, p_in);

    // Variant dispatch — the gguf already knows which path it wants;
    // callers don't need a separate entry point per model family.
    if (model->variant == "1.5b") {
        if (p.ref_audio_paths.empty()) {
            VV_LOG_ERROR("vibevoice_tts_generate: 1.5b model requires "
                         "at least one VibeVoiceTTSParams::ref_audio_paths "
                         "entry (single-speaker: pass a one-element vector)");
            return -1;
        }
        return tts_15b_generate(model, text, p, samples);
    }

    // realtime-0.5b: a thin wrapper over the streaming path. One loop, two
    // entry points — batch generate just accumulates every emitted chunk.
    // Nobody hears the pieces before the end, so the decoder waits for 12
    // frames per call instead of 6 (fewer, larger decoder calls).
    if (p.min_decode_frames <= 0) p.min_decode_frames = 12;
    samples->clear();
    return vibevoice_tts_generate_streaming(
        model, text, p,
        [samples](const float* s, int n) {
            samples->insert(samples->end(), s, s + n);
            return true;
        });
}

int vibevoice_tts_generate_streaming(VibeVoiceModel*           model,
                                     const std::string&        text,
                                     const VibeVoiceTTSParams& p_in,
                                     const vv_pcm_chunk_cb&    on_chunk) {
    if (!model || !on_chunk) return -1;
    const VibeVoiceTTSParams p = with_model_defaults(*model, p_in);
    if (model->variant == "1.5b") {
        VV_LOG_ERROR("vibevoice_tts_generate_streaming: streaming is only "
                     "supported for realtime-0.5b models");
        return -1;
    }

    const auto& cfg = model->cfg;
    const auto& w   = model->w;

    // ---- 1. tokenize ----
    if (!model->tokenizer.vocab_size()) {
        VV_LOG_ERROR("vibevoice_tts_generate: tokenizer not loaded");
        return -2;
    }
    // mlx-audio convention: append "\n" to terminate the user turn so the
    // model knows the input is complete and starts the speech reply. The
    // upstream voice prefix ends mid-conversation; without a separator, the
    // model treats the new text as a continuation of the prior turn.
    std::string text_with_sep = text;
    while (!text_with_sep.empty() &&
           (text_with_sep.back() == ' ' || text_with_sep.back() == '\t' ||
            text_with_sep.back() == '\r' || text_with_sep.back() == '\n')) {
        text_with_sep.pop_back();
    }
    text_with_sep += "\n";
    const auto text_ids = model->tokenizer.encode(text_with_sep);
    if (text_ids.empty()) {
        VV_LOG_ERROR("tokenizer produced no tokens");
        return -3;
    }
    if (p.verbose) {
        std::fprintf(stderr, "[tts] %zu input text tokens\n", text_ids.size());
    }

    // ---- 2. embed text via lm.tok_embd ----
    // tok_embd is [hidden, vocab_size] in ggml after gguf load. May be fp32
    // or fp16 depending on the converter --dtype. Lives on the active
    // backend's buffer, so each row is fetched via ggml_backend_tensor_get
    // (a memcpy on CPU; a DtoH transfer on CUDA / Metal / Vulkan).
    const int hidden = cfg.hidden;
    const int n_text = static_cast<int>(text_ids.size());
    std::vector<float> text_embeds(static_cast<size_t>(hidden) * n_text);

    if (w.lm_tok_embd->type == GGML_TYPE_F32) {
        const size_t row = sizeof(float) * hidden;
        for (int t = 0; t < n_text; ++t) {
            const int id = text_ids[t];
            if (id < 0 || id >= cfg.vocab_size) {
                VV_LOG_ERROR("token id out of range: %d", id);
                return -5;
            }
            ggml_backend_tensor_get(w.lm_tok_embd, &text_embeds[hidden * t],
                                    row * static_cast<size_t>(id), row);
        }
    } else if (w.lm_tok_embd->type == GGML_TYPE_F16) {
        const size_t row = sizeof(ggml_fp16_t) * hidden;
        std::vector<ggml_fp16_t> staged(hidden);
        for (int t = 0; t < n_text; ++t) {
            const int id = text_ids[t];
            if (id < 0 || id >= cfg.vocab_size) {
                VV_LOG_ERROR("token id out of range: %d", id);
                return -5;
            }
            ggml_backend_tensor_get(w.lm_tok_embd, staged.data(),
                                    row * static_cast<size_t>(id), row);
            for (int i = 0; i < hidden; ++i) {
                text_embeds[hidden * t + i] = ggml_fp16_to_fp32(staged[i]);
            }
        }
    } else {
        VV_LOG_ERROR("vibevoice_tts_generate: lm.tok_embd unsupported dtype %d",
                     static_cast<int>(w.lm_tok_embd->type));
        return -4;
    }

    // CFG parallel state probe (reads from voice prompt).
    const bool use_cfg = p.voice && p.voice->has_neg && p.cfg_scale > 1.0f;

    // Resident K/V caches. lm and tlm grow with text + (tlm only) speech
    // frames. neg_tlm starts at the negative voice's seq_neg_tlm and
    // grows by the same speech-frame count as tlm. We size for the
    // pessimistic upper bound: voice prefix + n_text + max_frames, at most
    // the model's positions (about 170 MB of F16 K/V at 8192).
    const int max_frames = speech_frame_limit(
        model->variant, cfg.max_position,
        (p.voice ? p.voice->seq_tlm : 0) + n_text, p.max_speech_frames);
    if (max_frames <= 0) {
        VV_LOG_ERROR("tts: the voice prompt and text fill the model's %d positions",
                     cfg.max_position);
        return -5;
    }
    const int hd   = cfg.head_dim;
    const int n_kv = cfg.n_kv_heads;
    const int max_lm_seq      = (p.voice ? p.voice->seq_lm     : 0) + n_text                       + 32;
    const int max_tlm_seq     = (p.voice ? p.voice->seq_tlm    : 0) + n_text + max_frames + 32;
    const int max_neg_tlm_seq = (use_cfg ? p.voice->seq_neg_tlm : 0)         + max_frames + 32;

    // The cache is F16 where flash attention (run_qwen2_stack's own test)
    // reads K/V as F16 anyway; F32 otherwise.
    const ggml_type kv_type = vv::backend_supports_flash_attn()
                              ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ResidentKV kv_lm, kv_tlm, kv_neg_tlm;
    if (!kv_lm.init (cfg.n_layers_lm,  hd, n_kv, max_lm_seq, kv_type))  return -5;
    if (!kv_tlm.init(cfg.n_layers_tlm, hd, n_kv, max_tlm_seq, kv_type)) return -5;
    if (use_cfg && !kv_neg_tlm.init(cfg.n_layers_tlm, hd, n_kv, max_neg_tlm_seq,
                                    kv_type)) return -5;

    // Upload voice-prompt KV into the resident buffers. After this the
    // host-side voice->kv_* vectors are no longer touched - the resident
    // tensors are the source of truth for the rest of the call.
    auto upload_kv = [hd, n_kv](ResidentKV& dst,
                                const std::vector<LayerKV>& src,
                                int seq_len) {
        for (size_t li = 0; li < src.size(); ++li) {
            const size_t per = static_cast<size_t>(hd) * n_kv * seq_len;
            if (dst.k[li]->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> h(per);
                ggml_fp32_to_fp16_row(src[li].k.data(), h.data(), static_cast<int64_t>(per));
                ggml_backend_tensor_set(dst.k[li], h.data(), 0, sizeof(ggml_fp16_t) * per);
                ggml_fp32_to_fp16_row(src[li].v.data(), h.data(), static_cast<int64_t>(per));
                ggml_backend_tensor_set(dst.v[li], h.data(), 0, sizeof(ggml_fp16_t) * per);
                continue;
            }
            ggml_backend_tensor_set(dst.k[li], src[li].k.data(), 0, sizeof(float) * per);
            ggml_backend_tensor_set(dst.v[li], src[li].v.data(), 0, sizeof(float) * per);
        }
        dst.past_len = seq_len;
    };
    if (p.voice) {
        upload_kv(kv_lm,  p.voice->kv_lm,  p.voice->seq_lm);
        upload_kv(kv_tlm, p.voice->kv_tlm, p.voice->seq_tlm);
        if (use_cfg) upload_kv(kv_neg_tlm, p.voice->kv_neg_tlm, p.voice->seq_neg_tlm);
    }

    int                  lm_pos  = p.voice ? p.voice->seq_lm  : 0;
    int                  tlm_pos = p.voice ? p.voice->seq_tlm : 0;
    std::vector<float>   tlm_hidden_last = p.voice ? p.voice->tlm_last_hidden
                                                   : std::vector<float>(hidden, 0.0f);
    int                  neg_tlm_pos = use_cfg ? p.voice->seq_neg_tlm : 0;
    std::vector<float>   neg_tlm_hidden_last = use_cfg ? p.voice->neg_tlm_last_hidden
                                                       : std::vector<float>{};
    if (p.verbose) std::fprintf(stderr, "[tts] cfg=%s (scale=%.2f)\n",
                                use_cfg ? "on" : "off",
                                static_cast<double>(p.cfg_scale));

    // mlx-audio + upstream alternate text windows (5 tokens) with speech
    // windows (6 frames). The model is trained on this pattern; processing
    // all text up front then generating all speech misleads it.
    constexpr int kTextWindow   = 5;
    constexpr int kSpeechWindow = 6;

    // ---- diffusion + RNG setup ----
    DPMSolverConfig solver_cfg;
    solver_cfg.num_train_timesteps = 1000;
    solver_cfg.num_inference_steps = p.n_diffusion_steps;
    solver_cfg.solver_order        = 2;
    solver_cfg.lower_order_final   = true;
    DPMSolverState solver_state;
    dpm_solver_init(solver_cfg, &solver_state);

    DiffusionHeadConfig dh_cfg;
    dh_cfg.hidden      = hidden;
    dh_cfg.latent      = cfg.latent;
    dh_cfg.head_layers = cfg.head_layers;
    dh_cfg.ffn_ratio   = cfg.ffn_ratio;
    dh_cfg.eps         = cfg.rms_norm_eps;
    dh_cfg.freq_size   = 256;

    std::mt19937 rng(p.seed ? p.seed : std::random_device{}());
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> all_latents;
    all_latents.reserve(static_cast<size_t>(max_frames) * cfg.latent);

    // Shared decoder streaming state: each completed speech window is decoded
    // through this cache so concatenating the emitted chunks is bit-exact vs a
    // single-shot decode_latent_sequence over the full latent trajectory.
    StreamingCache dec_cache;
    int  decoded_frames  = 0;   // latent frames already decoded + emitted
    int  emitted_windows = 0;   // chunks handed to on_chunk so far

    int  text_pos = 0;
    bool finished = false;
    int  total_frames = 0;

    while (!finished && total_frames < max_frames) {
        // ---- text window (up to 5 tokens) ----
        if (text_pos < n_text) {
            const int win = std::min(kTextWindow, n_text - text_pos);
            // Slice the text embeddings for this window.
            std::vector<float> emb_win(static_cast<size_t>(hidden) * win);
            std::memcpy(emb_win.data(),
                        text_embeds.data() + static_cast<size_t>(hidden) * text_pos,
                        sizeof(float) * hidden * win);

            // LM forward
            std::vector<float> lm_hidden;
            if (!run_qwen2_stack(nullptr, cfg, w.lm_layers, /*output_norm=*/nullptr,
                                 lm_pos, win, emb_win.data(), &kv_lm,
                                 &lm_hidden, nullptr)) return -6;
            lm_pos += win;

            // TTS-LM input = LM hidden + text-type embedding
            std::vector<float> tlm_in = lm_hidden;
            add_input_type_embedding(cfg, w, win, /*type=*/1, tlm_in.data());

            if (!run_qwen2_stack(nullptr, cfg, w.tlm_layers,
                                 /*output_norm=*/w.tlm_output_norm,
                                 tlm_pos, win, tlm_in.data(), &kv_tlm,
                                 nullptr, &tlm_hidden_last)) return -8;
            tlm_pos += win;

            text_pos += win;
            if (p.verbose) std::fprintf(stderr,
                "[tts] text window: %d/%d tokens consumed\n", text_pos, n_text);
        }

        // ---- speech window (up to 6 frames or until EOS) ----
        const int sp_budget = std::min(kSpeechWindow, max_frames - total_frames);
        for (int sp = 0; sp < sp_budget; ++sp) {
            const int frame = total_frames;
        // 5a. Sample one speech latent from the diffusion head.
        std::vector<float> z(cfg.latent);
        for (auto& v : z) v = norm(rng);

        std::vector<float> cond(static_cast<size_t>(hidden));
        std::memcpy(cond.data(), tlm_hidden_last.data(), sizeof(float) * hidden);

        // dpm_solver_sample expects shape [latent * frames * batch] with
        // frames=1, B=1 here. cond shape: [hidden * 1 * 1].
        std::vector<float> cond_neg;
        if (use_cfg) {
            cond_neg.assign(neg_tlm_hidden_last.begin(), neg_tlm_hidden_last.end());
        }
        if (dpm_solver_sample(z, cfg.latent, /*frames=*/1, /*batch=*/1,
                              cond, hidden,
                              w.dh, dh_cfg, solver_cfg, solver_state,
                              cond_neg, p.cfg_scale) != 0) {
            VV_LOG_ERROR("dpm_solver_sample failed at frame %d", frame);
            return -9;
        }

        // 5b. Buffer this latent (decoder runs on the full sequence later).
        all_latents.insert(all_latents.end(), z.begin(), z.end());

        // 5c. Project latent through connector → next-step embedding.
        auto ac_embed = run_speech_connector(cfg, w, z.data(), /*batch=*/1);
        // Add tts_input_types[0] (speech type)
        add_input_type_embedding(cfg, w, /*n_tokens=*/1, /*type=*/0, ac_embed.data());

        // 5d. Step TTS-LM by one position (positive branch).
            if (!run_qwen2_stack(nullptr, cfg, w.tlm_layers, /*output_norm=*/w.tlm_output_norm,
                                 tlm_pos, /*n_new=*/1, ac_embed.data(), &kv_tlm,
                                 nullptr, &tlm_hidden_last)) {
                VV_LOG_ERROR("TTS-LM speech step failed at frame %d", frame);
                return -10;
            }
            tlm_pos += 1;

            if (use_cfg) {
                std::vector<float> ac_embed_neg(ac_embed);
                if (!run_qwen2_stack(nullptr, cfg, w.tlm_layers,
                                     /*output_norm=*/w.tlm_output_norm,
                                     neg_tlm_pos, /*n_new=*/1, ac_embed_neg.data(),
                                     &kv_neg_tlm, nullptr, &neg_tlm_hidden_last)) {
                    VV_LOG_ERROR("neg TTS-LM speech step failed at frame %d", frame);
                    return -10;
                }
                neg_tlm_pos += 1;
            }

            const float eos = run_eos_classifier(cfg, w, tlm_hidden_last.data());
            if (p.verbose && (total_frames % 4 == 0 || eos > 0.5f)) {
                std::fprintf(stderr, "[tts] frame %d: eos=%.3f, %d latents\n",
                             total_frames, eos,
                             static_cast<int>(all_latents.size() / cfg.latent));
            }
            ++total_frames;
            if (eos > 0.5f) {
                if (p.verbose) std::fprintf(stderr, "[tts] EOS at frame %d\n", frame);
                finished = true;
                break;
            }
        }

        // ---- decode this speech window and emit it incrementally ----
        // The LM loop above buffered `new_frames` fresh latents into
        // all_latents. Decode exactly those through the shared cache so the
        // caller hears audio as it's generated. is_final is set on the window
        // that ends the run (EOS or frame cap) — the outer while exits right
        // after, so this is the last chunk that reaches the decoder and gets
        // the closing right-pad, matching the single-shot decode.
        const int new_frames = total_frames - decoded_frames;
        // p.min_decode_frames = N decodes only once N new frames are waiting
        // (or at the end); 0 = every speech window.
        const int min_decode = p.min_decode_frames;
        const bool run_ends = finished || (total_frames >= max_frames);
        // The decoder fails on a piece of 24 frames (and N = 19..23 waits for
        // 24, since frames arrive 6 per window), so waiting frames are decoded
        // in slices of at most kMaxDecodeFrames.
        while (new_frames > 0 && decoded_frames < total_frames &&
               (run_ends || new_frames >= min_decode)) {
            const int n_slice = std::min(kMaxDecodeFrames, total_frames - decoded_frames);
            const size_t base = static_cast<size_t>(decoded_frames) * cfg.latent;
            // scaled = latent / speech_scaling - speech_bias  (mlx-audio order);
            // identical scaling to the former single-shot path, applied per
            // window. Frame-major [n_slice * latent]; run_decoder_chunk_streaming
            // applies the ggml-order packing internally.
            std::vector<float> scaled(static_cast<size_t>(n_slice) * cfg.latent);
            for (size_t i = 0; i < scaled.size(); ++i) {
                scaled[i] = all_latents[base + i] / cfg.speech_scaling - cfg.speech_bias;
            }
            const bool is_first = (emitted_windows == 0);
            const bool is_final = run_ends && (decoded_frames + n_slice == total_frames);
            std::vector<float> win_audio;
            if (!run_decoder_chunk_streaming(cfg, w, scaled.data(), n_slice,
                                             dec_cache, is_first, is_final,
                                             &win_audio)) {
                VV_LOG_ERROR("run_decoder_chunk_streaming failed at frame %d",
                             total_frames);
                return -11;
            }
            ++emitted_windows;
            decoded_frames += n_slice;
            if (p.verbose) std::fprintf(stderr,
                "[tts] window %d: decoded %d frames -> %zu samples (final=%d)\n",
                emitted_windows, n_slice, win_audio.size(), is_final ? 1 : 0);
            if (!on_chunk(win_audio.data(), static_cast<int>(win_audio.size()))) {
                if (p.verbose) std::fprintf(stderr,
                    "[tts] on_chunk requested abort after %d frames\n", total_frames);
                return 0;
            }
        }

        // If we've consumed all text AND not finished, the outer loop will
        // continue with empty-text iterations (just speech) until EOS or cap.
        if (text_pos >= n_text && !finished) {
            // No more text — keep generating speech until EOS or budget.
        }
    }

    if (p.verbose) std::fprintf(stderr,
        "[tts] streaming done: %d frames in %d windows\n",
        total_frames, emitted_windows);
    return 0;
}

}  // namespace vv
