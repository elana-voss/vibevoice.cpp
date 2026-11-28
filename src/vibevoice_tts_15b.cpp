// The VibeVoice 1.5B generator: one Qwen2.5-1.5B stack, voice cloning from
// reference audio, multi-speaker "Speaker N:" scripts. Split from
// vibevoice_tts.cpp, which owns the Realtime-0.5B path and calls
// tts_15b_generate for a 1.5B model.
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
// 1.5B path
// ============================================================================
//
// The 1.5B model is structurally simpler than realtime: a single Qwen2.5-1.5B
// LM stack feeds the diffusion head directly (no `tts_lm` split, no `eos`
// classifier, no `tts.input_types` type embedding). Voice cloning is built
// in: the prompt has placeholder `<|vision_pad|>` tokens whose embeddings are
// replaced inline with features from the reference audio's at_enc + st_enc
// + connectors (summed). The LM emits `<|vision_end|>` when it has finished
// generating speech.
//
// Token IDs (from Qwen/Qwen2.5-1.5B vocab; the `VibeVoiceTextTokenizer`
// repurposes the unused `vision_*` tokens for speech):
//
//   speech_start     = <|vision_start|>     = 151652
//   speech_end       = <|vision_end|>       = 151653
//   speech_diffusion = <|vision_pad|>       = 151654

namespace {

// Spaces, tabs and line breaks trimmed from both ends.
std::string trim_space(const std::string& s) {
    const char* ws = " \t\r\n\f\v";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return {};
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

// Each run of spaces, tabs and line breaks one space, ends trimmed.
std::string collapse_space(const std::string& s) {
    std::string out;
    bool gap = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            gap = true;
            continue;
        }
        if (gap && !out.empty()) out += ' ';
        gap = false;
        out += c;
    }
    return out;
}

}  // namespace

std::string script_lines_15b(const std::string& text) {
    static const std::regex tag(R"(^Speaker\s+(\d+)\s*:\s*([\s\S]*)$)",
                                std::regex::icase);
    struct Line { int id; std::string text; };
    std::vector<Line> lines;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t end = text.find('\n', start);
        const std::string raw = trim_space(text.substr(
            start, end == std::string::npos ? std::string::npos : end - start));
        std::smatch m;
        if (!raw.empty() && std::regex_match(raw, m, tag)) {
            lines.push_back({std::atoi(m[1].str().c_str()), trim_space(m[2].str())});
        } else if (!raw.empty()) {
            if (lines.empty()) lines.push_back({0, raw});
            else lines.back().text += (lines.back().text.empty() ? "" : " ") + raw;
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    if (lines.empty()) lines.push_back({0, std::string()});
    int lowest = lines.front().id;
    for (const auto& l : lines) lowest = std::min(lowest, l.id);
    std::string out;
    for (const auto& l : lines) {
        out += " Speaker " + std::to_string(lowest > 0 ? l.id - 1 : l.id) + ": " +
               collapse_space(l.text) + "\n";
    }
    return out;
}

namespace {

constexpr int kSpeech15bStartId = 151652;  // <|vision_start|>
constexpr int kSpeech15bEndId   = 151653;  // <|vision_end|>
constexpr int kSpeech15bDiffId  = 151654;  // <|vision_pad|>
constexpr int kSpeech15bImgPadId = 151655; // <|image_pad|> — negative branch
constexpr int kSpeech15bCompressRatio = 3200;

// Build the 1.5B prompt as a literal byte-BPE string. The tokenizer's
// special-token matching rewrites the bracketed markers into single token
// IDs (151652 / 151653 / 151654 etc.) while the rest is regular text.
//
// Mirrors `VibeVoiceProcessor._create_voice_prompt` +
// `VibeVoiceProcessor.__call__` from the upstream reference repo —
// each entry in `vae_tok_lens` is one speaker's reference-audio
// length (in compressed frames), inserted as a separate
// "Speaker {i}: <vision_start><vision_pad>×N<vision_end>" block.
std::string build_prompt_15b(const std::vector<int>& vae_tok_lens,
                             const std::string& text) {
    int total_pads = 0;
    for (int t : vae_tok_lens) total_pads += t;

    std::string out;
    out.reserve(2048 + total_pads * 16 + text.size());
    out += " Transform the text provided by various speakers into speech "
           "output, utilizing the distinct voice of each respective speaker.\n";
    out += " Voice input:\n";
    for (size_t i = 0; i < vae_tok_lens.size(); ++i) {
        out += " Speaker " + std::to_string(i) + ":";
        out += "<|vision_start|>";
        for (int j = 0; j < vae_tok_lens[i]; ++j) out += "<|vision_pad|>";
        out += "<|vision_end|>\n";
    }
    out += " Text input:\n";
    out += script_lines_15b(text);
    out += " Speech output:\n";
    out += "<|vision_start|>";
    return out;
}

// Fetch a single row from `tok_embd` (handles fp32 / fp16). Caller passes
// a destination buffer of `hidden` floats.
void embed_row(struct ggml_tensor* tok_embd, int id, int hidden, float* dst) {
    if (tok_embd->type == GGML_TYPE_F32) {
        const size_t row = sizeof(float) * hidden;
        ggml_backend_tensor_get(tok_embd, dst,
                                row * static_cast<size_t>(id), row);
    } else {
        // fp16
        const size_t row = sizeof(ggml_fp16_t) * hidden;
        std::vector<ggml_fp16_t> staged(hidden);
        ggml_backend_tensor_get(tok_embd, staged.data(),
                                row * static_cast<size_t>(id), row);
        for (int i = 0; i < hidden; ++i) {
            dst[i] = ggml_fp16_to_fp32(staged[i]);
        }
    }
}

}  // namespace

int tts_15b_generate(VibeVoiceModel*            model,
                     const std::string&         text,
                     const VibeVoiceTTSParams&  p,
                     std::vector<float>*        samples) {
    if (!model || !samples) return -1;
    if (model->variant != "1.5b") {
        VV_LOG_ERROR("tts_15b: model is variant=%s, expected 1.5b",
                     model->variant.c_str());
        return -1;
    }
    if (!model->tokenizer.vocab_size()) {
        VV_LOG_ERROR("tts_15b: tokenizer not loaded");
        return -2;
    }
    if (p.ref_audio_paths.empty()) {
        VV_LOG_ERROR("tts_15b: ref_audio_paths is empty");
        return -3;
    }

    const auto& cfg = model->cfg;
    const auto& w   = model->w;
    const int hidden = cfg.hidden;

    samples->clear();

    // ---- 1. load + encode each speaker's reference WAV -> features ----
    // Collected back-to-back into one big speech_features buffer in
    // speaker order (speaker 0 first, then speaker 1, ...).
    std::vector<int>   per_speaker_Tc;
    per_speaker_Tc.reserve(p.ref_audio_paths.size());
    std::vector<float> speech_features;
    int                total_Tc = 0;

    for (size_t s = 0; s < p.ref_audio_paths.size(); ++s) {
        const std::string& ref_wav_path = p.ref_audio_paths[s];

        std::vector<float> ref_audio;
        if (load_wav_24k_mono(ref_wav_path.c_str(), &ref_audio) != 0 ||
            ref_audio.empty()) {
            VV_LOG_ERROR("tts_15b: failed to load reference WAV %zu: %s",
                         s, ref_wav_path.c_str());
            return -3;
        }

        // RMS-normalize to -25 dBFS — same convention the ASR encoder
        // was trained against.
        {
            const float target_dB_FS = -25.0f, eps = 1e-6f;
            double sq = 0.0;
            for (float v : ref_audio) sq += static_cast<double>(v) * v;
            const float rms = static_cast<float>(std::sqrt(sq / std::max<size_t>(ref_audio.size(), 1)));
            const float target_lin = std::pow(10.0f, target_dB_FS / 20.0f);
            const float scalar = target_lin / (rms + eps);
            for (auto& v : ref_audio) v *= scalar;
            float maxabs = 0.0f;
            for (float v : ref_audio) maxabs = std::max(maxabs, std::fabs(v));
            if (maxabs > 1.0f) {
                const float clip_div = maxabs + eps;
                for (auto& v : ref_audio) v /= clip_div;
            }
        }

        // Acoustic + semantic encoders.
        std::vector<float> ac_lat, sm_lat;
        int Tc_a = 0, Tc_s = 0;
        if (!detail::run_encoder_buf(model->at_enc, cfg.acoustic, ref_audio,
                                      &ac_lat, &Tc_a)) return -4;
        if (!detail::run_encoder_buf(model->st_enc, model->semantic_cfg, ref_audio,
                                      &sm_lat, &Tc_s)) return -4;
        if (Tc_a != Tc_s) {
            VV_LOG_ERROR("tts_15b: encoder frame mismatch on speaker %zu (%d vs %d)",
                         s, Tc_a, Tc_s);
            return -5;
        }
        const int Tc = Tc_a;

        // Connectors -> per-frame [hidden] speech features.
        auto ac_emb = detail::run_connector(w.ac_fc1_w, w.ac_fc1_b, w.ac_norm,
                                             w.ac_fc2_w, w.ac_fc2_b,
                                             ac_lat, cfg.vae_dim, Tc, hidden);
        auto sm_emb = detail::run_connector(model->sc_fc1_w, model->sc_fc1_b, model->sc_norm,
                                             model->sc_fc2_w, model->sc_fc2_b,
                                             sm_lat, model->semantic_vae_dim, Tc, hidden);
        if (ac_emb.size() != sm_emb.size()
            || ac_emb.size() != static_cast<size_t>(hidden) * Tc) {
            VV_LOG_ERROR("tts_15b: connector output size mismatch on speaker %zu", s);
            return -6;
        }

        const size_t base = speech_features.size();
        speech_features.resize(base + static_cast<size_t>(hidden) * Tc);
        for (size_t i = 0; i < ac_emb.size(); ++i) {
            speech_features[base + i] = ac_emb[i] + sm_emb[i];
        }

        per_speaker_Tc.push_back(Tc);
        total_Tc += Tc;
        if (p.verbose) std::fprintf(stderr,
            "[tts_15b] speaker %zu: ref %zu samples -> %d compressed frames\n",
            s, ref_audio.size(), Tc);
    }

    // ---- 2. build prompt + tokenize ----
    const std::string prompt = build_prompt_15b(per_speaker_Tc, text);
    const auto input_ids = model->tokenizer.encode(prompt);
    if (input_ids.empty()) {
        VV_LOG_ERROR("tts_15b: tokenizer returned no tokens");
        return -7;
    }
    const int N = static_cast<int>(input_ids.size());

    std::vector<int> pad_positions;
    pad_positions.reserve(total_Tc);
    for (int i = 0; i < N; ++i) {
        if (input_ids[i] == kSpeech15bDiffId) pad_positions.push_back(i);
    }
    if (static_cast<int>(pad_positions.size()) != total_Tc) {
        VV_LOG_ERROR("tts_15b: prompt has %zu vision_pad tokens, want %d "
                     "(sum of per-speaker frames; tokenizer mis-decoding?)",
                     pad_positions.size(), total_Tc);
        return -8;
    }
    if (p.verbose) std::fprintf(stderr,
        "[tts_15b] prompt %d tokens, %d are speech-pad across %zu speaker(s)\n",
        N, total_Tc, p.ref_audio_paths.size());

    // ---- 3. embed prompt + splice speech features (in speaker order) ----
    std::vector<float> embeds(static_cast<size_t>(hidden) * N);
    for (int t = 0; t < N; ++t) {
        const int id = input_ids[t];
        if (id < 0 || id >= cfg.vocab_size) {
            VV_LOG_ERROR("tts_15b: token id out of range: %d", id);
            return -9;
        }
        embed_row(w.lm_tok_embd, id, hidden, &embeds[hidden * t]);
    }
    // pad_positions is in document order, which is also speaker order
    // (build_prompt_15b emits all of speaker 0's vision_pads first,
    // then speaker 1's, ...). So the k-th pad gets the k-th feature
    // row from the concatenated speech_features buffer.
    for (int k = 0; k < total_Tc; ++k) {
        const int pos = pad_positions[k];
        std::memcpy(&embeds[static_cast<size_t>(hidden) * pos],
                    &speech_features[static_cast<size_t>(hidden) * k],
                    sizeof(float) * hidden);
    }

    // ---- 6. resident KV cache + LM prefill ----
    const int max_frames = speech_frame_limit(model->variant, cfg.max_position, N,
                                              p.max_speech_frames);
    if (max_frames <= 0) {
        VV_LOG_ERROR("tts_15b: the prompt fills the model's %d positions", cfg.max_position);
        return -10;
    }
    const int max_seq = N + max_frames + 32;
    ResidentKV kv_lm;
    if (!kv_lm.init(cfg.n_layers_lm, cfg.head_dim, cfg.n_kv_heads, max_seq)) {
        VV_LOG_ERROR("tts_15b: resident KV init failed");
        return -10;
    }

    std::vector<float> hidden_last;
    if (!run_qwen2_stack(nullptr, cfg, w.lm_layers, w.tlm_output_norm,
                         /*past_len=*/0, /*n_new=*/N, embeds.data(),
                         &kv_lm, /*all_hidden_out=*/nullptr, &hidden_last)) {
        VV_LOG_ERROR("tts_15b: prefill LM forward failed");
        return -11;
    }
    int lm_pos = N;

    // ---- 6b. negative branch (CFG) ----
    // Build a parallel LM forward over the SAME prompt structure as
    // positive, but with each <|vision_pad|> position embedded as
    // <|image_pad|> instead of as the reference-audio feature. That
    // keeps the negative LM's hidden-state distribution close to
    // positive's (same prompt length, same KV depth at each step) so
    // the diffusion head sees an in-distribution `cond_neg` — just
    // one without the specific voice/text conditioning.
    //
    // (A simpler "single image_pad token" negative — the literal
    // analog of the streaming model's pre-baked neg_tts_lm state —
    // collapses for the 1.5B model: its diffusion head was trained
    // against full-length conditioning hidden states, not the 1-token
    // state the streaming TLM uses. Mixing v predictions from such a
    // low-rank baseline produces noise even at cfg_scale=1.05.)
    //
    // Empirical sweet spot for cfg_scale on the closed-loop word-recall
    // benchmark (1.5B Q8_0, samples/2p_argument 5s ref):
    //   cfg=1.0  -> 100%   (CFG off)
    //   cfg=1.3  -> 88.9%
    //   cfg=2.0  -> 100%
    //   cfg=3.0  -> 100%
    //   cfg>=5   -> noise / [Music] artifact
    const bool use_cfg = (p.cfg_scale > 1.0f);
    ResidentKV         kv_neg;
    std::vector<float> neg_hidden_last;
    int                neg_pos = 0;
    if (use_cfg) {
        if (!kv_neg.init(cfg.n_layers_lm, cfg.head_dim, cfg.n_kv_heads, max_seq)) {
            VV_LOG_ERROR("tts_15b: neg KV init failed");
            return -10;
        }
        // Copy positive embeds, then overwrite every vision_pad
        // position (across all speakers) with the image_pad embedding.
        std::vector<float> neg_embeds(embeds);
        std::vector<float> img_pad_embed(hidden);
        embed_row(w.lm_tok_embd, kSpeech15bImgPadId, hidden, img_pad_embed.data());
        for (int k = 0; k < total_Tc; ++k) {
            const int pos = pad_positions[k];
            std::memcpy(&neg_embeds[static_cast<size_t>(hidden) * pos],
                        img_pad_embed.data(),
                        sizeof(float) * hidden);
        }
        if (!run_qwen2_stack(nullptr, cfg, w.lm_layers, w.tlm_output_norm,
                             /*past_len=*/0, /*n_new=*/N, neg_embeds.data(),
                             &kv_neg, /*all_hidden_out=*/nullptr,
                             &neg_hidden_last)) {
            VV_LOG_ERROR("tts_15b: neg prefill failed");
            return -11;
        }
        neg_pos = N;
        if (p.verbose) std::fprintf(stderr,
            "[tts_15b] CFG on, scale=%.2f (neg branch prefilled %d tokens)\n",
            static_cast<double>(p.cfg_scale), N);
    } else if (p.verbose) {
        std::fprintf(stderr, "[tts_15b] CFG off (cfg_scale=%.2f)\n",
                     static_cast<double>(p.cfg_scale));
    }

    // ---- 7. speech-generation loop ----
    DPMSolverConfig solver_cfg;
    solver_cfg.num_train_timesteps = 1000;
    solver_cfg.num_inference_steps = p.n_diffusion_steps > 0 ? p.n_diffusion_steps : 20;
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

    int  total_frames = 0;
    bool finished     = false;

    while (!finished && total_frames < max_frames) {
        // 7a. sample one speech latent via DPM-Solver, optionally with CFG.
        std::vector<float> z(cfg.latent);
        for (auto& v : z) v = norm(rng);

        std::vector<float> cond(static_cast<size_t>(hidden));
        std::memcpy(cond.data(), hidden_last.data(), sizeof(float) * hidden);

        std::vector<float> cond_neg;
        if (use_cfg) cond_neg.assign(neg_hidden_last.begin(), neg_hidden_last.end());

        if (dpm_solver_sample(z, cfg.latent, /*frames=*/1, /*batch=*/1,
                              cond, hidden,
                              w.dh, dh_cfg, solver_cfg, solver_state,
                              cond_neg, p.cfg_scale) != 0) {
            VV_LOG_ERROR("tts_15b: dpm_solver_sample failed at frame %d", total_frames);
            return -12;
        }
        all_latents.insert(all_latents.end(), z.begin(), z.end());

        // 7b. project latent -> next-step LM input embedding.
        auto step_embed = run_speech_connector(cfg, w, z.data(), /*batch=*/1);

        // 7c. step LM by 1 position with the speech embedding (positive).
        if (!run_qwen2_stack(nullptr, cfg, w.lm_layers, w.tlm_output_norm,
                             lm_pos, /*n_new=*/1, step_embed.data(),
                             &kv_lm, nullptr, &hidden_last)) {
            VV_LOG_ERROR("tts_15b: LM step failed at frame %d", total_frames);
            return -13;
        }
        ++lm_pos;

        // 7c'. negative branch sees the same speech embed.
        if (use_cfg) {
            if (!run_qwen2_stack(nullptr, cfg, w.lm_layers, w.tlm_output_norm,
                                 neg_pos, /*n_new=*/1, step_embed.data(),
                                 &kv_neg, nullptr, &neg_hidden_last)) {
                VV_LOG_ERROR("tts_15b: neg LM step failed at frame %d", total_frames);
                return -13;
            }
            ++neg_pos;
        }
        ++total_frames;

        // 7d. speech-end detection from LM logits.
        auto logits = detail::lm_head_logits_last(model->lm_head, hidden_last,
                                                   hidden, cfg.vocab_size);
        if (static_cast<int>(logits.size()) == cfg.vocab_size) {
            int   best_id = 0;
            float best_v  = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cfg.vocab_size; ++i) {
                if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
            }
            if (p.verbose && (total_frames % 8 == 0 || best_id == kSpeech15bEndId)) {
                std::fprintf(stderr, "[tts_15b] frame %d: argmax=%d (end=%d)\n",
                             total_frames, best_id, kSpeech15bEndId);
            }
            if (best_id == kSpeech15bEndId) {
                if (p.verbose) std::fprintf(stderr,
                    "[tts_15b] speech_end at frame %d\n", total_frames);
                finished = true;
            }
        }
    }

    // ---- 8. decode latents to waveform ----
    const int n_frames = static_cast<int>(all_latents.size() / cfg.latent);
    if (n_frames > 0) {
        std::vector<float> scaled(all_latents.size());
        for (size_t i = 0; i < all_latents.size(); ++i) {
            scaled[i] = all_latents[i] / cfg.speech_scaling - cfg.speech_bias;
        }
        // `scaled` is per-frame [latent] (frame-major); decode_latents
        // decodes it in slices (one graph for a whole render outgrows the card).
        *samples = decode_latents(cfg, w, scaled.data(), n_frames);
    }
    if (p.verbose) std::fprintf(stderr,
        "[tts_15b] %d frames -> %zu samples\n", n_frames, samples->size());
    return 0;
}

}  // namespace vv
