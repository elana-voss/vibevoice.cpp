// The VibeVoice 1.5B generator: one Qwen2.5-1.5B stack, voice cloning from
// reference audio (each voice encoded once per loaded model, voice_store.hpp),
// multi-speaker "Speaker N:" scripts (script_lines_15b, more than one
// reference voice). Multi-speaker: marked for potential removal later (the
// owner, 2026-11-30). Split from
// vibevoice_tts.cpp, which owns the Realtime-0.5B path and calls
// tts_15b_generate for a 1.5B model: the prompt's prefill there, the
// token-by-token speech in generate_speech.
// Each fault returns its own vv_status code (vibevoice.h).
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
constexpr int kSpeech15bEosId   = 151643;  // <|endoftext|>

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

}  // namespace

void prompt_voice_latents_15b(std::vector<float>* latents, float fix_std,
                              float scaling, float bias, std::mt19937* rng) {
    float spread = 0.0f;
    std::normal_distribution<float> norm(0.0f, 1.0f);
    if (rng) spread = fix_std / 0.8f * norm(*rng);
    for (float& v : *latents) {
        const float x = rng ? v + spread * norm(*rng) : v;
        v = (x + bias) * scaling;
    }
}

int pick_speech_token_15b(const std::vector<float>& logits) {
    const int candidates[] = {kSpeech15bStartId, kSpeech15bEndId, kSpeech15bDiffId, kSpeech15bEosId};
    int best = -1;
    for (int id : candidates) {
        if (id >= static_cast<int>(logits.size())) return -1;  // no token; not a status code
        if (best < 0 || logits[id] > logits[best]) best = id;
    }
    return best;
}

namespace {

// RMS-normalised to -25 dBFS, clipped below 1 (Microsoft's processor).
void normalize_voice(std::vector<float>* audio) {
    const float target_dB_FS = -25.0f, eps = 1e-6f;
    double sq = 0.0;
    for (float v : *audio) sq += static_cast<double>(v) * v;
    const float rms = static_cast<float>(std::sqrt(sq / std::max<size_t>(audio->size(), 1)));
    const float scalar = std::pow(10.0f, target_dB_FS / 20.0f) / (rms + eps);
    float maxabs = 0.0f;
    for (auto& v : *audio) { v *= scalar; maxabs = std::max(maxabs, std::fabs(v)); }
    if (maxabs > 1.0f)
        for (auto& v : *audio) v /= maxabs + eps;
}

// Step 1: each speaker's reference WAV to [hidden] rows, speaker 0 first.
// The WAV is loaded and normalized every render; the encoder's means come
// from the model's voice store when these samples were encoded before, and
// the noise is drawn after, from this render's rng.
int encode_voices(VibeVoiceModel& model, const VibeVoiceTTSParams& p,
                  std::mt19937* rng, std::vector<int>* per_speaker_Tc,
                  std::vector<float>* features) {
    const auto& cfg = model.cfg;
    const auto& w   = model.w;
    for (size_t s = 0; s < p.ref_audio_paths.size(); ++s) {
        std::vector<float> ref_audio;
        if (load_wav_24k_mono(p.ref_audio_paths[s].c_str(), &ref_audio) != 0 ||
            ref_audio.empty()) {
            VV_LOG_ERROR("tts_15b: failed to load reference WAV %zu: %s",
                         s, p.ref_audio_paths[s].c_str());
            return VV_ERR_AUDIO;
        }
        normalize_voice(&ref_audio);
        // The acoustic encoder's means, sampled and scaled as Microsoft's
        // forward_speech_features does, through the acoustic connector only
        // (the semantic encoder does not reach the prompt).
        const auto key = VoiceStore::key_of(ref_audio);
        VoiceStore::Entry means;
        const bool stored = model.voice_store.find(key, &means);
        if (!stored) {
            if (!detail::run_encoder_buf(model.at_enc, cfg.acoustic, ref_audio,
                                         &means.ac_lat, &means.Tc))
                return VV_ERR_ACOUSTIC_ENCODER;
            model.voice_store.put(key, means);
        }
        std::vector<float>& ac_lat = means.ac_lat;
        const int Tc = means.Tc;
        prompt_voice_latents_15b(&ac_lat, cfg.acoustic.fix_std, cfg.speech_scaling,
                                 cfg.speech_bias, rng);
        auto ac_emb = detail::run_connector(w.ac_fc1_w, w.ac_fc1_b, w.ac_norm,
                                             w.ac_fc2_w, w.ac_fc2_b,
                                             ac_lat.data(), cfg.vae_dim, Tc, cfg.hidden);
        if (ac_emb.size() != static_cast<size_t>(cfg.hidden) * Tc) {
            VV_LOG_ERROR("tts_15b: connector output size mismatch on speaker %zu", s);
            return VV_ERR_CONNECTOR;
        }
        features->insert(features->end(), ac_emb.begin(), ac_emb.end());
        per_speaker_Tc->push_back(Tc);
        if (p.verbose) std::fprintf(stderr,
            "[tts_15b] speaker %zu: ref %zu samples -> %d compressed frames%s\n",
            s, ref_audio.size(), Tc, stored ? " (voice store)" : "");
    }
    return 0;
}

// Steps 2-3: the prompt's ids and embeddings, the voice rows spliced into
// its <|vision_pad|> positions in document (= speaker) order.
int embed_prompt(const VibeVoiceModel& model, const std::string& text,
                 const std::vector<int>& per_speaker_Tc,
                 const std::vector<float>& features, std::vector<float>* embeds,
                 int* n_tokens) {
    const auto& cfg = model.cfg;
    const int hidden = cfg.hidden;
    const auto input_ids = model.tokenizer.encode(build_prompt_15b(per_speaker_Tc, text));
    if (input_ids.empty()) {
        VV_LOG_ERROR("tts_15b: tokenizer returned no tokens");
        return VV_ERR_NO_TOKENS;
    }
    const int N = static_cast<int>(input_ids.size());
    const int total_Tc = static_cast<int>(features.size() / hidden);
    embeds->assign(static_cast<size_t>(hidden) * N, 0.0f);
    int k = 0;
    for (int t = 0; t < N; ++t) {
        const int id = input_ids[t];
        if (id < 0 || id >= cfg.vocab_size) {
            VV_LOG_ERROR("tts_15b: token id out of range: %d", id);
            return VV_ERR_TOKEN_OUT_OF_RANGE;
        }
        float* row = &(*embeds)[static_cast<size_t>(hidden) * t];
        if (id == kSpeech15bDiffId && k < total_Tc) {
            std::memcpy(row, &features[static_cast<size_t>(hidden) * k++], sizeof(float) * hidden);
        } else if (id == kSpeech15bDiffId) {
            ++k;
        } else if (!read_tensor_row(model.w.lm_tok_embd, id, hidden, row)) {
            VV_LOG_ERROR("tts_15b: lm.tok_embd row %d unreadable (type %d)", id,
                         static_cast<int>(model.w.lm_tok_embd->type));
            return VV_ERR_EMBED_ROW;
        }
    }
    if (k != total_Tc) {
        VV_LOG_ERROR("tts_15b: prompt has %d vision_pad tokens, want %d "
                     "(sum of per-speaker frames; tokenizer mis-decoding?)", k, total_Tc);
        return VV_ERR_PAD_COUNT;
    }
    *n_tokens = N;
    return 0;
}

// One LM stack with its own KV cache: the positive prompt or the negative
// (CFG) branch.
struct Branch {
    ResidentKV         kv;
    std::vector<float> hidden_last;
    int                pos = 0;

    bool feed(const VibeVoiceModel& m, const float* embeds, int n) {
        if (!run_qwen2_stack(m.cfg, m.w.lm_layers, m.w.tlm_output_norm, pos, n,
                             embeds, &kv, nullptr, &hidden_last)) return false;
        pos += n;
        return true;
    }
};

// One speech frame back into the LM, as Microsoft's generate() does: the
// latent decoded to audio through the streaming decoder, that audio through
// the streaming semantic encoder, and the input the acoustic connector of
// the latent plus the semantic connector of those features.
struct SpeechFeedback {
    StreamingCache decoder, semantic;
    bool           decoder_first = true;

    void reset() {
        decoder.clear();
        semantic.clear();
        semantic.is_first_chunk = true;
        decoder_first = true;
    }

    bool step(const VibeVoiceModel& m, const std::vector<float>& z,
              std::vector<float>* audio, std::vector<float>* embed) {
        const auto& cfg = m.cfg;
        std::vector<float> unscaled(z.size());
        for (size_t i = 0; i < z.size(); ++i)
            unscaled[i] = z[i] / cfg.speech_scaling - cfg.speech_bias;
        std::vector<float> chunk;
        if (!run_decoder_chunk_streaming(cfg, m.w, unscaled.data(), 1, decoder,
                                         decoder_first, false, &chunk)) return false;
        decoder_first = false;
        audio->insert(audio->end(), chunk.begin(), chunk.end());
        std::vector<float> sem;
        int frames = 0;
        semantic.is_final_chunk = false;
        if (!detail::run_encoder_chunk_streaming(m.st_enc, m.semantic_cfg, chunk, semantic,
                                                 &sem, &frames) || frames != 1) return false;
        *embed = detail::run_connector(m.w.ac_fc1_w, m.w.ac_fc1_b, m.w.ac_norm, m.w.ac_fc2_w,
                                       m.w.ac_fc2_b, z.data(), cfg.latent, 1, cfg.hidden);
        const auto sem_emb = detail::run_connector(m.sc_fc1_w, m.sc_fc1_b, m.sc_norm,
                                                   m.sc_fc2_w, m.sc_fc2_b, sem.data(),
                                                   m.semantic_vae_dim, 1, cfg.hidden);
        const size_t want = static_cast<size_t>(cfg.hidden);
        if (embed->size() != want || sem_emb.size() != want) return false;
        for (size_t i = 0; i < embed->size(); ++i) (*embed)[i] += sem_emb[i];
        return true;
    }
};

// The negative (CFG) branch is the single speech_start token, prefilled
// again at each speech_start the LM picks (Microsoft's generate()); without
// CFG only its position resets.
bool prefill_neg(const VibeVoiceModel& model, const std::vector<float>& start_embed,
                 bool use_cfg, Branch* neg) {
    neg->pos = 0;
    neg->kv.past_len = 0;
    return !use_cfg || neg->feed(model, start_embed.data(), 1);
}

// The steps after the prefill: per step the LM picks a token; a diffusion
// token becomes a speech frame (appended to samples) fed back to both
// branches, any other its embedding row. Returns 0, or -12/-13 on a failure.
int generate_speech(VibeVoiceModel* model, const VibeVoiceTTSParams& p,
                    const std::vector<float>& start_embed, int max_steps,
                    SpeechSampler* sampler, Branch* pos, Branch* neg,
                    std::vector<float>* samples) {
    const auto& cfg = model->cfg;
    const int hidden = cfg.hidden;
    const bool use_cfg = p.cfg_scale > 1.0f;
    const DiffusionHeadConfig dh_cfg = diffusion_head_config(cfg);

    SpeechFeedback feedback;
    int frames = 0;
    for (int step = 0; step < max_steps; ++step) {
        if (p.cancelled && p.cancelled()) return VV_ERR_CANCELLED;
        const int token = pick_speech_token_15b(
            detail::lm_head_logits_last(model->lm_head, pos->hidden_last, hidden, cfg.vocab_size));
        if (token < 0) {
            VV_LOG_ERROR("tts_15b: no logits at step %d", step);
            return VV_ERR_LM_HEAD;
        }
        if (token == kSpeech15bEosId) break;
        if (token == kSpeech15bStartId && !prefill_neg(*model, start_embed, use_cfg, neg)) {
            VV_LOG_ERROR("tts_15b: negative branch prefill failed at step %d", step);
            return VV_ERR_NEG_PREFILL;
        }
        if (token == kSpeech15bEndId) feedback.reset();
        if (p.verbose && token != kSpeech15bDiffId)
            std::fprintf(stderr, "[tts_15b] step %d: token %d\n", step, token);

        std::vector<float> next(hidden);
        if (token == kSpeech15bDiffId) {
            std::vector<float> z(cfg.latent);
            for (auto& v : z) v = sampler->norm(sampler->rng);
            if (dpm_solver_sample(z, cfg.latent, /*frames=*/1, /*batch=*/1,
                                  pos->hidden_last, hidden, model->w.dh, dh_cfg, sampler->solver,
                                  sampler->state, model->solver_graphs, neg->hidden_last,
                                  p.cfg_scale) != 0) {
                VV_LOG_ERROR("tts_15b: diffusion solver failed at speech frame %d", frames);
                return VV_ERR_SOLVER;
            }
            if (!feedback.step(*model, z, samples, &next)) {
                VV_LOG_ERROR("tts_15b: speech frame %d failed in decode or re-encode", frames);
                return VV_ERR_SPEECH_FEEDBACK;
            }
            ++frames;
            if (use_cfg && !neg->feed(*model, next.data(), 1)) {
                VV_LOG_ERROR("tts_15b: negative branch step failed at step %d", step);
                return VV_ERR_NEG_STEP;
            }
        } else if (!read_tensor_row(model->w.lm_tok_embd, token, hidden, next.data())) {
            VV_LOG_ERROR("tts_15b: embedding row of token %d unreadable at step %d", token, step);
            return VV_ERR_EMBED_ROW;
        }
        if (!pos->feed(*model, next.data(), 1)) {
            VV_LOG_ERROR("tts_15b: LM step failed at step %d", step);
            return VV_ERR_LM_STEP;
        }
    }
    if (p.verbose) std::fprintf(stderr,
        "[tts_15b] %d frames -> %zu samples\n", frames, samples->size());
    return 0;
}

}  // namespace

int tts_15b_generate(VibeVoiceModel*            model,
                     const std::string&         text,
                     const VibeVoiceTTSParams&  p,
                     std::vector<float>*        samples) {
    if (!model || !samples) return VV_ERR_INVALID_ARG;
    if (model->variant != "1.5b") {
        VV_LOG_ERROR("tts_15b: model is variant=%s, expected 1.5b",
                     model->variant.c_str());
        return VV_ERR_WRONG_VARIANT;
    }
    if (!model->tokenizer.vocab_size()) {
        VV_LOG_ERROR("tts_15b: tokenizer not loaded");
        return VV_ERR_TOKENIZER_MISSING;
    }
    if (p.ref_audio_paths.empty()) {
        VV_LOG_ERROR("tts_15b: ref_audio_paths is empty");
        return VV_ERR_NO_REF_AUDIO;
    }
    const auto& cfg = model->cfg;
    const int hidden = cfg.hidden;
    samples->clear();
    SpeechSampler sampler(p);  // its noise draws the voices' first

    std::vector<int>   per_speaker_Tc;
    std::vector<float> features, embeds;
    int N = 0;
    if (int rc = encode_voices(*model, p, &sampler.rng, &per_speaker_Tc, &features)) return rc;
    if (int rc = embed_prompt(*model, text, per_speaker_Tc, features, &embeds, &N)) return rc;

    // Steps (tokens) after the prompt, by the model's rule; both caches hold them.
    const int max_steps = speech_frame_limit(model->variant, cfg.max_position, N,
                                             p.max_speech_frames);
    if (max_steps <= 0) {
        VV_LOG_ERROR("tts_15b: the prompt fills the model's %d positions", cfg.max_position);
        return VV_ERR_CONTEXT_FULL;
    }
    const int max_seq = N + max_steps + 32;
    // The negative (CFG) branch's cache only when CFG is on.
    const bool use_cfg = p.cfg_scale > 1.0f;
    Branch pos, neg;
    const ggml_type kv_type = resident_kv_type();
    if (!pos.kv.init(cfg.n_layers_lm, cfg.head_dim, cfg.n_kv_heads, max_seq, kv_type) ||
        (use_cfg && !neg.kv.init(cfg.n_layers_lm, cfg.head_dim, cfg.n_kv_heads,
                                 max_steps + 32, kv_type))) {
        VV_LOG_ERROR("tts_15b: resident KV init failed");
        return VV_ERR_KV_ALLOC;
    }
    if (!pos.feed(*model, embeds.data(), N)) {
        VV_LOG_ERROR("tts_15b: prefill LM forward failed");
        return VV_ERR_LM_PROMPT;
    }
    // The speech_start token's row: the negative branch's prompt (prefill_neg).
    std::vector<float> start_embed(hidden);
    if (!read_tensor_row(model->w.lm_tok_embd, kSpeech15bStartId, hidden, start_embed.data())) {
        VV_LOG_ERROR("tts_15b: lm.tok_embd unreadable (type %d)",
                     static_cast<int>(model->w.lm_tok_embd->type));
        return VV_ERR_EMBED_ROW;
    }
    if (!prefill_neg(*model, start_embed, use_cfg, &neg)) {
        VV_LOG_ERROR("tts_15b: neg prefill failed");
        return VV_ERR_NEG_PREFILL;
    }
    if (p.verbose) std::fprintf(stderr, "[tts_15b] prompt %d tokens, %zu speaker(s), cfg %.2f\n",
                                N, per_speaker_Tc.size(), static_cast<double>(p.cfg_scale));
    return generate_speech(model, p, start_embed, max_steps, &sampler, &pos, &neg, samples);
}

}  // namespace vv
