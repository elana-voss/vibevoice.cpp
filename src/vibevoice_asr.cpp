// Speech to text with the ASR-7B: audio through both encoders and their
// connectors into the Qwen2 stack, decoded greedily to a transcript. The
// encoder, connector and LM-head steps it shares with the speech models are
// in vibevoice_speech_helpers.cpp.
// Each fault returns its own vv_status code (vibevoice.h).
#include "vibevoice_asr.hpp"
#include "vibevoice_speech_helpers.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "rms_norm.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <unordered_map>

namespace vv {

namespace {

constexpr int kImStartId   = 151644;
constexpr int kImEndId     = 151645;
constexpr int kEndOfTextId = 151643;
constexpr int kSpeechStartId = 151646;  // <|object_ref_start|>
constexpr int kSpeechEndId   = 151647;  // <|object_ref_end|>
constexpr int kSpeechPadId   = 151648;  // <|box_start|>

// Build the ASR prompt as a literal string; the byte-level BPE tokenizer's
// special-token matching emits the right IDs for the bracketed markers.
std::string build_prompt(int vae_tok_len, double audio_seconds) {
    std::string speech_marker = "<|object_ref_start|>";
    speech_marker.reserve(speech_marker.size() + vae_tok_len * 13);
    for (int i = 0; i < vae_tok_len; ++i) speech_marker += "<|box_start|>";
    speech_marker += "<|object_ref_end|>";

    char suffix[256];
    std::snprintf(suffix, sizeof(suffix),
                  "\nThis is a %.2f seconds audio, please transcribe it "
                  "with these keys: Start time, End time, Speaker ID, Content",
                  audio_seconds);

    std::ostringstream os;
    os << "<|im_start|>system\n"
       << "You are a helpful assistant that transcribes audio input into text output in JSON format."
       << "<|im_end|>\n"
       << "<|im_start|>user\n"
       << speech_marker << suffix
       << "<|im_end|>\n"
       << "<|im_start|>assistant\n";
    return os.str();
}

}  // namespace

int vibevoice_asr_transcribe(VibeVoiceModel*           model,
                             const std::vector<float>& audio,
                             const VibeVoiceASRParams& p,
                             std::string*              transcript) {
    if (!model || !transcript) return VV_ERR_INVALID_ARG;
    if (model->variant != "asr-7b") {
        VV_LOG_ERROR("asr_transcribe: model is variant=%s, expected asr-7b",
                     model->variant.c_str());
        return VV_ERR_WRONG_VARIANT;
    }
    if (!model->tokenizer.vocab_size()) {
        VV_LOG_ERROR("asr_transcribe: tokenizer not loaded");
        return VV_ERR_TOKENIZER_MISSING;
    }
    if (audio.empty()) return VV_ERR_AUDIO;

    const auto& cfg = model->cfg;
    const auto& w   = model->w;
    const int   hidden = cfg.hidden;

    // ---- 0. RMS-normalize to -25 dBFS + avoid clipping (mirrors upstream AudioNormalizer) ----
    std::vector<float> audio_norm = audio;
    {
        const float target_dB_FS = -25.0f;
        const float eps          = 1e-6f;
        double sq = 0.0;
        for (float v : audio_norm) sq += static_cast<double>(v) * v;
        const float rms = static_cast<float>(std::sqrt(sq / std::max<size_t>(audio_norm.size(), 1)));
        const float target_lin = std::pow(10.0f, target_dB_FS / 20.0f);
        const float scalar = target_lin / (rms + eps);
        for (auto& v : audio_norm) v *= scalar;
        // avoid_clipping: if any |v|>1, divide by (max_abs + eps)
        float maxabs = 0.0f;
        for (float v : audio_norm) maxabs = std::max(maxabs, std::fabs(v));
        if (maxabs > 1.0f) {
            const float clip_div = maxabs + eps;
            for (auto& v : audio_norm) v /= clip_div;
        }
        if (p.verbose) {
            std::fprintf(stderr, "[asr] rms-normalize: in_rms=%.4f scalar=%.4f maxabs=%.4f -> target=%.4f\n",
                         static_cast<double>(rms), static_cast<double>(scalar),
                         static_cast<double>(maxabs), static_cast<double>(target_lin));
        }
    }

    // ---- 1. encoders ----
    std::vector<float> ac_latents, sm_latents;
    int Tc_a = 0, Tc_s = 0;
    if (!detail::run_encoder_buf(model->at_enc, cfg.acoustic, audio_norm, &ac_latents, &Tc_a))
        return VV_ERR_ACOUSTIC_ENCODER;
    if (!detail::run_encoder_buf(model->st_enc, model->semantic_cfg, audio_norm, &sm_latents, &Tc_s))
        return VV_ERR_SEMANTIC_ENCODER;
    if (Tc_a != Tc_s) {
        VV_LOG_ERROR("asr: encoder frame mismatch %d vs %d", Tc_a, Tc_s);
        return VV_ERR_ENCODER_MISMATCH;
    }
    const int Tc = Tc_a;
    if (p.verbose) {
        // Quick stats so we can see latent magnitudes / distribution.
        auto stats = [](const std::vector<float>& v) {
            double sum = 0, sq = 0;
            for (float x : v) { sum += x; sq += x*x; }
            const double mean = sum / std::max<size_t>(v.size(), 1);
            const double std  = std::sqrt(sq / v.size() - mean * mean);
            return std::pair<double, double>{mean, std};
        };
        auto [a_mu, a_std] = stats(ac_latents);
        auto [s_mu, s_std] = stats(sm_latents);
        std::fprintf(stderr,
                     "[asr] %d frames  acoustic[mu=%.3f std=%.3f]  "
                     "semantic[mu=%.3f std=%.3f]\n",
                     Tc, a_mu, a_std, s_mu, s_std);
    }

    // NOTE: mlx-audio's ASR pipeline does NOT add posterior noise — it just
    // uses the encoder mean directly. The official PyTorch path samples with
    // `dist_type='gaussian'` (mean + std/0.8 * randn(B,) * randn_like(mean))
    // but adding inference-time noise at scale ~0.5 onto features that are
    // mostly mean-driven made our outputs unstable. Match mlx-audio: skip
    // sampling entirely. (semantic also uses mean — std_dist_type='none'.)

    // ---- 3. connectors ----
    auto ac_embed = detail::run_connector(w.ac_fc1_w, w.ac_fc1_b, w.ac_norm,
                                          w.ac_fc2_w, w.ac_fc2_b,
                                          ac_latents.data(), cfg.vae_dim, Tc, hidden);
    auto sm_embed = detail::run_connector(model->sc_fc1_w, model->sc_fc1_b, model->sc_norm,
                                          model->sc_fc2_w, model->sc_fc2_b,
                                          sm_latents.data(), model->semantic_vae_dim, Tc, hidden);

    // ---- 4. sum into speech_features[Tc, hidden] ----
    std::vector<float> speech_features(static_cast<size_t>(hidden) * Tc);
    if (ac_embed.size() != speech_features.size() || sm_embed.size() != speech_features.size()) {
        VV_LOG_ERROR("asr: connectors failed");
        return VV_ERR_CONNECTOR;
    }
    for (size_t i = 0; i < speech_features.size(); ++i)
        speech_features[i] = ac_embed[i] + sm_embed[i];

    if (p.verbose) {
        auto stats = [](const std::vector<float>& v) {
            double sum = 0, sq = 0;
            for (float x : v) { sum += x; sq += x*x; }
            const double m = sum / std::max<size_t>(v.size(), 1);
            return std::pair<double,double>{m, std::sqrt(sq / v.size() - m*m)};
        };
        auto [a_mu, a_std] = stats(ac_embed);
        auto [s_mu, s_std] = stats(sm_embed);
        auto [c_mu, c_std] = stats(speech_features);
        std::fprintf(stderr,
                     "[asr] connector ac[mu=%.3f std=%.3f]  sm[mu=%.3f std=%.3f]  "
                     "sum[mu=%.3f std=%.3f]\n",
                     a_mu, a_std, s_mu, s_std, c_mu, c_std);
    }

    // ---- 5. build & tokenize prompt ----
    const double audio_seconds = static_cast<double>(audio.size()) / cfg.sample_rate;
    std::string prompt = build_prompt(Tc, audio_seconds);
    auto input_ids = model->tokenizer.encode(prompt);
    if (input_ids.empty()) return VV_ERR_NO_TOKENS;
    const int N = static_cast<int>(input_ids.size());

    // Find the speech_pad positions (must be exactly Tc of them).
    std::vector<int> pad_positions;
    pad_positions.reserve(Tc);
    for (int i = 0; i < N; ++i) if (input_ids[i] == kSpeechPadId) pad_positions.push_back(i);
    if (static_cast<int>(pad_positions.size()) != Tc) {
        VV_LOG_ERROR("asr: pad count %zu != %d compressed frames",
                     pad_positions.size(), Tc);
        return VV_ERR_PAD_COUNT;
    }

    // ---- 6. embed input_ids and splice speech features ----
    std::vector<float> text_embeds(static_cast<size_t>(hidden) * N);
    for (int i = 0; i < N; ++i) {
        if (!read_tensor_row(w.lm_tok_embd, input_ids[i], hidden, &text_embeds[hidden * i])) {
            VV_LOG_ERROR("asr: no F32/F16 embedding row for token %d", input_ids[i]);
            return VV_ERR_EMBED_ROW;
        }
    }
    // Overwrite at speech_pad positions with the connector outputs.
    for (int k = 0; k < Tc; ++k) {
        std::memcpy(&text_embeds[hidden * pad_positions[k]],
                    &speech_features[hidden * k],
                    sizeof(float) * hidden);
    }

    // ---- 7. LM prefill ----
    // Two memory optimizations layered together (see docs/long-form-asr.md):
    //   * Flash-attention path in qwen2_layer_forward_resident (when the active
    //     backend supports it). FA never materializes the [seq_kv, seq_q,
    //     n_h] scores tensor, so peak activation memory becomes O(seq*hd)
    //     per layer instead of O(seq^2 * n_h) - 6 GB FP32 per layer at
    //     N=7500 in eager mode.
    //   * Chunked prefill: process the prompt+audio prefix in batches of
    //     kPrefillBatch tokens, accumulating each layer's K/V cache as we
    //     go. This bounds the K/V tensor staging memory to O(K * past)
    //     and keeps the activation pool size constant across chunks.
    // Both fall back gracefully: FA -> eager (set VIBEVOICE_FLASH_ATTN=0
    // or just run on a backend that doesn't advertise the op), chunked ->
    // single-shot (set VIBEVOICE_PREFILL_BATCH >= N).
    // Resident K/V cache lives on the active backend's buffer for the
    // whole transcribe() call - prefill and decode both write into it
    // via ggml_cpy, no host round-trip. Sized to fit the prefix plus the
    // entire decode budget. See tests/test_qwen2_resident.cpp for the
    // parity proof (one-graph 28-layer is bit-exact between classic
    // and resident on eager, and within fp16 noise on FA).
    ResidentKV kv_lm;
    {
        const int max_seq_total = N + p.max_new_tokens + 32;
        if (!kv_lm.init(cfg.n_layers_lm, cfg.head_dim, cfg.n_kv_heads,
                              max_seq_total)) {
            VV_LOG_ERROR("asr: failed to allocate resident K/V cache "
                         "(layers=%d max_seq=%d)",
                         cfg.n_layers_lm, max_seq_total);
            return VV_ERR_KV_ALLOC;
        }
    }
    std::vector<float> hidden_last(hidden);

    {
        Qwen2Hparams hp;
        hp.hidden_size    = hidden;
        hp.n_heads        = cfg.n_heads;
        hp.n_kv_heads     = cfg.n_kv_heads;
        hp.head_dim       = cfg.head_dim;
        hp.rope_theta     = cfg.rope_theta;
        hp.rms_norm_eps   = cfg.rms_norm_eps;
        hp.use_flash_attn = vv::backend_supports_flash_attn();

        const char* env_batch = std::getenv("VIBEVOICE_PREFILL_BATCH");
        int kPrefillBatch = (env_batch && std::atoi(env_batch) > 0)
                            ? std::atoi(env_batch) : 512;
        if (kPrefillBatch > N) kPrefillBatch = N;

        if (p.verbose) {
            std::fprintf(stderr,
                         "[asr] prefill: N=%d batch=%d flash_attn=%s "
                         "(resident KV)\n",
                         N, kPrefillBatch, hp.use_flash_attn ? "yes" : "no");
        }

        for (int chunk_start = 0; chunk_start < N; chunk_start += kPrefillBatch) {
            const int chunk_K = std::min(kPrefillBatch, N - chunk_start);
            const int kv_new  = chunk_start + chunk_K;

            struct ggml_init_params ip {};
            ip.mem_size = ggml_tensor_overhead() * 32768
                        + ggml_graph_overhead_custom(32768, false);
            ip.no_alloc = true;
            struct ggml_context* ctx = ggml_init(ip);

            struct ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                                                       hidden, chunk_K, 1);
            ggml_set_name(x, "prefill_x");
            struct ggml_tensor* posv = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, chunk_K);
            ggml_set_name(posv, "prefill_pos");
            struct ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16,
                                                          kv_new, chunk_K);
            ggml_set_name(mask, "prefill_mask");

            kv_lm.past_len = chunk_start;

            struct ggml_tensor* h = x;
            std::vector<struct ggml_tensor*> k_writes(w.lm_layers.size()),
                                             v_writes(w.lm_layers.size());
            for (size_t li = 0; li < w.lm_layers.size(); ++li) {
                auto out = qwen2_layer_forward_resident(ctx, h, posv, mask,
                                                        kv_lm,
                                                        static_cast<int>(li),
                                                        w.lm_layers[li], hp);
                h = out.y;
                k_writes[li] = out.k_write;
                v_writes[li] = out.v_write;
            }
            if (w.tlm_output_norm) {
                h = rms_norm(ctx, h, w.tlm_output_norm, cfg.rms_norm_eps);
            }
            struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32768, false);
            // Interleave k/v cpys per layer (NOT all k_writes then all
            // v_writes). Expanding k_writes[li+1] transitively pulls in
            // layer-li's attention chain, which reads v_full_li - so
            // cpy_v_li must already be in the graph by then or the read
            // gets stale V. Verified by tests/test_qwen2_resident
            // chain28 one-graph case: bit-exact 0.000e+00 with
            // interleaving, ~28 max_abs (catastrophic) without.
            for (size_t li = 0; li < w.lm_layers.size(); ++li) {
                ggml_build_forward_expand(gf, k_writes[li]);
                ggml_build_forward_expand(gf, v_writes[li]);
            }
            ggml_build_forward_expand(gf, h);

            ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
            if (!in_buf) { ggml_free(ctx); return VV_ERR_GRAPH_ALLOC; }

            ggml_backend_tensor_set(x,
                text_embeds.data() + static_cast<size_t>(hidden) * chunk_start,
                0, sizeof(float) * hidden * chunk_K);

            std::vector<int32_t> pos_v(chunk_K);
            for (int i = 0; i < chunk_K; ++i) pos_v[i] = chunk_start + i;
            ggml_backend_tensor_set(posv, pos_v.data(), 0,
                                    sizeof(int32_t) * chunk_K);

            std::vector<ggml_fp16_t> mask_v(static_cast<size_t>(kv_new) * chunk_K);
            const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
            for (int q = 0; q < chunk_K; ++q) {
                const int q_abs = chunk_start + q;
                for (int k = 0; k < kv_new; ++k) {
                    mask_v[static_cast<size_t>(q) * kv_new + k] =
                        (k > q_abs) ? f16_ninf : f16_zero;
                }
            }
            ggml_backend_tensor_set(mask, mask_v.data(), 0,
                                    sizeof(ggml_fp16_t) * mask_v.size());

            if (!vv::compute_graph(gf)) {
                ggml_backend_buffer_free(in_buf);
                ggml_free(ctx);
                return VV_ERR_LM_PROMPT;
            }

            if (chunk_start + chunk_K == N) {
                ggml_backend_tensor_get(h, hidden_last.data(),
                    sizeof(float) * hidden * (chunk_K - 1),
                    sizeof(float) * hidden);
            }

            kv_lm.past_len = kv_new;

            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);

            if (p.verbose) {
                std::fprintf(stderr, "[asr] prefill chunk %d/%d: tokens [%d,%d)\n",
                             (chunk_start / kPrefillBatch) + 1,
                             (N + kPrefillBatch - 1) / kPrefillBatch,
                             chunk_start, kv_new);
            }
        }

    }
    if (p.verbose) std::fprintf(stderr, "[asr] prefill %d tokens done\n", N);

    // ---- 8. greedy decode ----
    std::vector<int> generated;
    int pos = N;

    // Per-token penalty for previously generated ids (incl. prompt).
    std::unordered_map<int, int> seen_count;
    for (int id : input_ids) ++seen_count[id];

    for (int step = 0; step < p.max_new_tokens; ++step) {
        auto logits = detail::lm_head_logits_last(model->lm_head, hidden_last, hidden, cfg.vocab_size);
        if (logits.size() != static_cast<size_t>(cfg.vocab_size)) {
            VV_LOG_ERROR("asr: lm_head failed at step %d", step);
            return VV_ERR_LM_HEAD;
        }

        // Repetition penalty (HF GenerationConfig style):
        //   if logit > 0: logit /= penalty
        //   else:         logit *= penalty
        if (p.repetition_penalty > 1.0f) {
            for (const auto& kv : seen_count) {
                if (kv.first < 0 || kv.first >= cfg.vocab_size) continue;
                float& l = logits[kv.first];
                l = l > 0 ? l / p.repetition_penalty : l * p.repetition_penalty;
            }
        }

        // No-repeat-ngram: ban any id that would close an n-gram already seen.
        if (p.no_repeat_ngram > 1 && static_cast<int>(generated.size()) >= p.no_repeat_ngram - 1) {
            const int n = p.no_repeat_ngram;
            // The (n-1)-token suffix we're about to extend.
            std::vector<int> suffix(generated.end() - (n - 1), generated.end());
            // Search through the prompt + generated tokens for any prior occurrence
            // of `suffix` and ban the token that followed it.
            std::vector<int> all = input_ids;
            all.insert(all.end(), generated.begin(), generated.end());
            for (int s = 0; s + n <= static_cast<int>(all.size()); ++s) {
                bool match = true;
                for (int k = 0; k < n - 1; ++k) {
                    if (all[s + k] != suffix[k]) { match = false; break; }
                }
                if (match) {
                    int banned = all[s + n - 1];
                    if (banned >= 0 && banned < cfg.vocab_size) {
                        logits[banned] = -1e30f;
                    }
                }
            }
        }

        int best_id = 0;
        float best = logits[0];
        for (int v = 1; v < cfg.vocab_size; ++v) {
            if (logits[v] > best) { best = logits[v]; best_id = v; }
        }
        if (p.verbose && (step % 16 == 0 || best_id == kImEndId || best_id == kEndOfTextId))
            std::fprintf(stderr, "[asr] step %d: id=%d (logit=%.2f)\n",
                         step, best_id, static_cast<double>(best));

        if (best_id == kImEndId || best_id == kEndOfTextId) break;
        generated.push_back(best_id);
        ++seen_count[best_id];

        std::vector<float> emb(hidden);
        if (!read_tensor_row(w.lm_tok_embd, best_id, hidden, emb.data())) {
            VV_LOG_ERROR("asr: no F32/F16 embedding row for token %d", best_id);
            return VV_ERR_EMBED_ROW;
        }

        // Single-token decode against the resident K/V cache. Same
        // pattern as the prefill chunk loop, just with chunk_K=1.
        Qwen2Hparams hp;
        hp.hidden_size    = hidden;
        hp.n_heads        = cfg.n_heads;
        hp.n_kv_heads     = cfg.n_kv_heads;
        hp.head_dim       = cfg.head_dim;
        hp.rope_theta     = cfg.rope_theta;
        hp.rms_norm_eps   = cfg.rms_norm_eps;
        hp.use_flash_attn = vv::backend_supports_flash_attn();

        struct ggml_init_params ip {};
        ip.mem_size = ggml_tensor_overhead() * 32768
                    + ggml_graph_overhead_custom(32768, false);
        ip.no_alloc = true;
        struct ggml_context* ctx = ggml_init(ip);

        const int kv_new = kv_lm.past_len + 1;

        struct ggml_tensor* x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, 1, 1);
        struct ggml_tensor* posv = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        struct ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_new, 1);

        struct ggml_tensor* h = x;
        std::vector<struct ggml_tensor*> k_writes(w.lm_layers.size()),
                                         v_writes(w.lm_layers.size());
        for (size_t li = 0; li < w.lm_layers.size(); ++li) {
            auto out = qwen2_layer_forward_resident(ctx, h, posv, mask,
                                                    kv_lm, static_cast<int>(li),
                                                    w.lm_layers[li], hp);
            h = out.y;
            k_writes[li] = out.k_write;
            v_writes[li] = out.v_write;
        }
        if (w.tlm_output_norm) {
            h = rms_norm(ctx, h, w.tlm_output_norm, cfg.rms_norm_eps);
        }
        struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32768, false);
        // Interleave k/v cpys per layer - see the prefill loop comment for
        // the rationale.
        for (size_t li = 0; li < w.lm_layers.size(); ++li) {
            ggml_build_forward_expand(gf, k_writes[li]);
            ggml_build_forward_expand(gf, v_writes[li]);
        }
        ggml_build_forward_expand(gf, h);

        ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
        if (!in_buf) { ggml_free(ctx); return VV_ERR_GRAPH_ALLOC; }
        ggml_backend_tensor_set(x, emb.data(), 0, sizeof(float) * hidden);
        const int32_t pos_v = pos;
        ggml_backend_tensor_set(posv, &pos_v, 0, sizeof(int32_t));
        std::vector<ggml_fp16_t> mask_v(kv_new);
        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int j = 0; j < kv_new; ++j) mask_v[j] = (j > pos) ? f16_ninf : f16_zero;
        ggml_backend_tensor_set(mask, mask_v.data(), 0, sizeof(ggml_fp16_t) * kv_new);

        if (!vv::compute_graph(gf)) {
            ggml_backend_buffer_free(in_buf); ggml_free(ctx); return VV_ERR_LM_STEP;
        }

        ggml_backend_tensor_get(h, hidden_last.data(), 0, sizeof(float) * hidden);
        kv_lm.past_len = kv_new;

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ++pos;
    }

    *transcript = model->tokenizer.decode(generated);
    return 0;
}

}  // namespace vv
