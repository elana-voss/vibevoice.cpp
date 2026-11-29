// Loading a VibeVoice GGUF, one loader per variant (Realtime-0.5B, 1.5B,
// ASR-7B) over shared parts, and a Realtime voice file (its cached K/V and
// last hidden states); our files and audio.cpp's alike (ModelLoader
// translates the latter). Split from vibevoice_tts.cpp,
// which runs the generation.
#include "vibevoice_tts.hpp"
#include "backend.hpp"
#include "common.hpp"

#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace vv {

// ============================================================================
//  Loaders
// ============================================================================

namespace {

bool load_qwen2_layer(const ModelLoader& m, const std::string& prefix,
                      Qwen2LayerWeights* out) {
    auto get = [&](const char* n) { return m.tensor(prefix + n); };
    out->attn_norm   = get("attn_norm.weight");
    out->attn_q      = get("attn_q.weight");
    out->attn_q_bias = get("attn_q.bias");
    out->attn_k      = get("attn_k.weight");
    out->attn_k_bias = get("attn_k.bias");
    out->attn_v      = get("attn_v.weight");
    out->attn_v_bias = get("attn_v.bias");
    out->attn_o      = get("attn_o.weight");
    out->ffn_norm    = get("ffn_norm.weight");
    out->ffn_gate    = get("ffn_gate.weight");
    out->ffn_up      = get("ffn_up.weight");
    out->ffn_down    = get("ffn_down.weight");
    return out->attn_norm && out->attn_q && out->attn_k && out->attn_v &&
           out->attn_o && out->ffn_norm && out->ffn_gate && out->ffn_up &&
           out->ffn_down;
}

bool load_qwen2_stack(const ModelLoader& m, const std::string& prefix,
                      int n_layers, std::vector<Qwen2LayerWeights>* out) {
    out->assign(n_layers, {});
    for (int i = 0; i < n_layers; ++i) {
        char buf[64]; std::snprintf(buf, sizeof(buf), "%sblk.%d.", prefix.c_str(), i);
        if (!load_qwen2_layer(m, buf, &(*out)[i])) {
            VV_LOG_ERROR("load_qwen2_stack: layer %d incomplete (prefix %s)", i, prefix.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

DiffusionHeadConfig diffusion_head_config(const VibeVoiceConfig& cfg) {
    DiffusionHeadConfig d;
    d.hidden      = cfg.hidden;
    d.latent      = cfg.latent;
    d.head_layers = cfg.head_layers;
    d.ffn_ratio   = cfg.ffn_ratio;
    d.eps         = cfg.head_eps;
    d.freq_size   = cfg.freq_size;
    return d;
}

namespace {

// The config keys; where our own files lack one, the value Microsoft's
// config.json has for the model.
bool read_config(const ModelLoader& m, bool is_15b, VibeVoiceConfig* out) {
    auto& c = *out;
    c.hidden       = m.get_i32 ("vibevoice.hidden");
    c.n_layers_lm  = m.get_i32 ("vibevoice.n_layers_lm");
    c.n_layers_tlm = m.get_i32 ("vibevoice.n_layers_tlm");
    c.n_heads      = m.get_i32 ("vibevoice.n_heads");
    c.n_kv_heads   = m.get_i32 ("vibevoice.n_kv_heads");
    c.head_dim     = m.get_i32 ("vibevoice.head_dim");
    c.vocab_size   = m.get_i32 ("vibevoice.vocab_size");
    c.rope_theta   = m.get_f32 ("vibevoice.rope_theta",   1.0e6f);
    c.rms_norm_eps = m.get_f32 ("vibevoice.rms_norm_eps", 1.0e-6f);
    // Our own files lack the key: the decoder_config of Microsoft's
    // config.json per model (Realtime 0.5B 8192, 1.5B 65536).
    c.max_position = m.get_i32 ("vibevoice.max_position_embeddings", is_15b ? 65536 : 8192);
    c.latent       = m.get_i32 ("vibevoice.diffusion.latent",      64);
    c.head_layers  = m.get_i32 ("vibevoice.diffusion.head_layers",  4);
    c.ffn_ratio    = m.get_f32 ("vibevoice.diffusion.ffn_ratio",  3.0f);
    // Our own files lack the key: 1e-5 in both models' diffusion_head_config.
    c.head_eps     = m.get_f32 ("vibevoice.diffusion.eps",       1.0e-5f);
    c.vae_dim      = m.get_i32 ("vibevoice.acoustic.vae_dim",      64);
    c.sample_rate  = m.get_i32 ("vibevoice.sample_rate",        24000);

    // Acoustic decoder config (we only use the decoder side here)
    c.acoustic.channels   = 1;
    c.acoustic.vae_dim    = c.vae_dim;
    c.acoustic.eps        = m.get_f32("vibevoice.acoustic.eps", 1e-5f);
    c.acoustic.fix_std    = m.get_f32("vibevoice.acoustic.fix_std", 0.5f);
    auto ratios = m.get_i32_array("vibevoice.acoustic.encoder_ratios");
    auto depths = m.get_i32_array("vibevoice.acoustic.decoder_depths");
    if (ratios.empty() || depths.empty()) {
        VV_LOG_ERROR("vibevoice_load: acoustic ratios/depths missing");
        return false;
    }
    c.acoustic.ratios.assign(ratios.begin(), ratios.end());
    c.acoustic.depths.assign(depths.begin(), depths.end());
    c.acoustic.kernel_stem = 7;
    c.acoustic.kernel_head = 7;
    c.acoustic.ffn_mult    = 4;
    return true;
}

// Every variant's: the token embedding and the (lower) LM stack.
bool load_lm(const ModelLoader& m, const VibeVoiceConfig& c, VibeVoiceWeights* w) {
    w->lm_tok_embd = m.tensor("lm.tok_embd.weight");
    if (!w->lm_tok_embd) {
        VV_LOG_ERROR("vibevoice_load: missing lm.tok_embd.weight");
        return false;
    }
    return load_qwen2_stack(m, "lm.", c.n_layers_lm, &w->lm_layers);
}

// Every variant's: the acoustic connector.
bool load_acoustic_connector(const ModelLoader& m, VibeVoiceWeights* w) {
    w->ac_fc1_w = m.tensor("ac.fc1.weight");
    w->ac_fc1_b = m.tensor("ac.fc1.bias");
    w->ac_norm  = m.tensor("ac.norm.weight");
    w->ac_fc2_w = m.tensor("ac.fc2.weight");
    w->ac_fc2_b = m.tensor("ac.fc2.bias");
    if (!w->ac_fc1_w || !w->ac_fc2_w) {
        VV_LOG_ERROR("vibevoice_load: acoustic connector missing");
        return false;
    }
    return true;
}

// Both speech models': the diffusion head and the acoustic decoder.
bool load_head_and_decoder(const ModelLoader& m, const VibeVoiceConfig& c,
                           VibeVoiceWeights* w) {
    return load_diffusion_head(m, "dh.", diffusion_head_config(c), &w->dh) &&
           load_decoder(m, "at.dec", c.acoustic, &w->at_dec);
}

// The 1.5B's and ASR's: the acoustic and semantic encoders, the semantic
// connector and lm_head; the model's acoustic config takes the encoder depths.
bool load_encoders(const ModelLoader& m, VibeVoiceModel* out) {
    auto& c = out->cfg;
    // Encoder depths are forward order (3,3,3,3,3,3,8) — different from
    // the (reversed) decoder depths the TTS path uses.
    AcousticConfig enc_cfg = c.acoustic;
    auto enc_depths = m.get_i32_array("vibevoice.acoustic.encoder_depths");
    if (!enc_depths.empty()) enc_cfg.depths.assign(enc_depths.begin(), enc_depths.end());

    if (!load_encoder(m, "at.enc", enc_cfg, &out->at_enc)) {
        VV_LOG_ERROR("vibevoice_load: acoustic encoder load failed");
        return false;
    }
    // Update the model's acoustic config so callers (e.g. the test) get the
    // right depths when running encoder_forward.
    c.acoustic = enc_cfg;
    // Semantic config (separate ratios/depths possible, but in practice same)
    out->semantic_vae_dim = m.get_i32("vibevoice.semantic.vae_dim", 128);
    out->semantic_cfg.channels = 1;
    out->semantic_cfg.vae_dim  = out->semantic_vae_dim;
    out->semantic_cfg.eps      = m.get_f32("vibevoice.acoustic.eps", 1e-5f);
    auto sm_ratios = m.get_i32_array("vibevoice.semantic.encoder_ratios");
    auto sm_depths = m.get_i32_array("vibevoice.semantic.encoder_depths");
    if (sm_ratios.empty()) sm_ratios = m.get_i32_array("vibevoice.acoustic.encoder_ratios");
    if (sm_depths.empty()) sm_depths.assign(c.acoustic.depths.begin(), c.acoustic.depths.end());
    out->semantic_cfg.ratios.assign(sm_ratios.begin(), sm_ratios.end());
    out->semantic_cfg.depths.assign(sm_depths.begin(), sm_depths.end());
    out->semantic_cfg.kernel_stem = 7;
    out->semantic_cfg.kernel_head = 7;
    out->semantic_cfg.ffn_mult    = 4;
    if (!load_encoder(m, "st.enc", out->semantic_cfg, &out->st_enc)) {
        VV_LOG_ERROR("vibevoice_load: semantic encoder load failed");
        return false;
    }
    out->sc_fc1_w = m.tensor("sc.fc1.weight");
    out->sc_fc1_b = m.tensor("sc.fc1.bias");
    out->sc_norm  = m.tensor("sc.norm.weight");
    out->sc_fc2_w = m.tensor("sc.fc2.weight");
    out->sc_fc2_b = m.tensor("sc.fc2.bias");
    out->lm_head  = m.tensor("lm_head.weight");
    if (!out->sc_fc1_w || !out->sc_fc2_w || !out->lm_head) {
        VV_LOG_ERROR("vibevoice_load: semantic connector or lm_head missing");
        return false;
    }
    return true;
}

// Realtime-0.5B: two LM stacks, the EOS classifier, head and decoder.
bool load_realtime(const ModelLoader& m, VibeVoiceModel* out) {
    const auto& c = out->cfg;
    auto& w = out->w;
    if (!load_lm(m, c, &w)) return false;
    if (!load_qwen2_stack(m, "tlm.", c.n_layers_tlm, &w.tlm_layers)) return false;
    w.tlm_output_norm = m.tensor("tlm.output_norm.weight");
    w.tts_input_types = m.tensor("tts.input_types.weight");
    if (!w.tlm_output_norm || !w.tts_input_types) {
        VV_LOG_ERROR("vibevoice_load: missing tlm.output_norm or tts.input_types");
        return false;
    }
    if (!load_acoustic_connector(m, &w)) return false;
    w.eos_fc1_w = m.tensor("eos.fc1.weight");
    w.eos_fc1_b = m.tensor("eos.fc1.bias");
    w.eos_fc2_w = m.tensor("eos.fc2.weight");
    w.eos_fc2_b = m.tensor("eos.fc2.bias");
    if (!w.eos_fc1_w || !w.eos_fc2_w) {
        VV_LOG_ERROR("vibevoice_load: eos classifier missing");
        return false;
    }
    return load_head_and_decoder(m, c, &w);
}

// 1.5B: one LM stack, head and decoder, lm_head, the encoders. No EOS
// classifier (the LM's logits pick the speech_end token instead).
bool load_15b(const ModelLoader& m, VibeVoiceModel* out) {
    auto& w = out->w;
    if (!load_lm(m, out->cfg, &w) || !load_acoustic_connector(m, &w) ||
        !load_head_and_decoder(m, out->cfg, &w)) return false;
    // The single stack's final RMSNorm sits in tlm_output_norm, the hook
    // run_qwen2_stack's callers use for the Realtime model's upper stack.
    w.tlm_output_norm = m.tensor("lm.output_norm.weight");
    if (!w.tlm_output_norm) {
        VV_LOG_ERROR("vibevoice_load: missing lm.output_norm.weight");
        return false;
    }
    out->lm_head = m.tensor("lm_head.weight");
    if (!out->lm_head) {
        VV_LOG_ERROR("vibevoice_load: missing lm_head.weight");
        return false;
    }
    return load_encoders(m, out);
}

// ASR-7B: one LM stack, the encoders, the final norm (no head or decoder).
bool load_asr(const ModelLoader& m, VibeVoiceModel* out) {
    auto& w = out->w;
    if (!load_lm(m, out->cfg, &w) || !load_acoustic_connector(m, &w) ||
        !load_encoders(m, out)) return false;
    w.tlm_output_norm = m.tensor("lm.output_norm.weight");
    return true;
}

// The first scalar of a speech scaling buffer (fp32 or fp16; the loader
// retyped any BF16), read from the backend (memcpy on CPU, DtoH on GPU).
float load_scalar(struct ggml_tensor* t) {
    float v = 0.0f;
    // A missing tensor or another type leaves 0, as it always did.
    if (t) (void)read_tensor_row(t, 0, 1, &v);
    return v;
}

}  // namespace

bool vibevoice_load(const std::string& path, VibeVoiceModel* out) {
    if (!out->loader.load(path)) return false;
    auto& m = out->loader;
    // ggml's element-wise ops don't accept mixed f32/f16; promote all small
    // tensors up front so RMSNorm scales, biases, gammas, scaling buffers and
    // tiny embeddings work in fp32 even when the gguf is fp16. Matmul weights
    // (large 2-D tensors) stay f16.
    m.promote_small_f16_to_f32();

    out->variant = m.get_str("vibevoice.variant", "realtime-0.5b");
    if (!read_config(m, out->variant == "1.5b", &out->cfg)) return false;
    bool ok;
    if (out->variant == "realtime-0.5b") ok = load_realtime(m, out);
    else if (out->variant == "1.5b")     ok = load_15b(m, out);
    else if (out->variant == "asr-7b")   ok = load_asr(m, out);
    // Any other variant: what every variant has.
    else ok = load_lm(m, out->cfg, &out->w) && load_acoustic_connector(m, &out->w);
    if (!ok) return false;

    auto& c = out->cfg;
    c.speech_scaling = load_scalar(m.tensor("speech.scaling"));
    c.speech_bias    = load_scalar(m.tensor("speech.bias"));
    VV_LOG_INFO("vibevoice_load: hidden=%d  layers=%d+%d  vocab=%d  scaling=%.4f bias=%.4f",
                c.hidden, c.n_layers_lm, c.n_layers_tlm, c.vocab_size,
                static_cast<double>(c.speech_scaling),
                static_cast<double>(c.speech_bias));
    return true;
}

bool vibevoice_voice_load(const std::string&    path,
                          const VibeVoiceModel& model,
                          VibeVoiceVoice*       out) {
    if (!out) return false;
    // One loader per call: a loader takes one file in its life, and the voice
    // changes between calls. Nothing below keeps a pointer into it; the data
    // leaves by assign and ggml_backend_tensor_get.
    ModelLoader v_loader;
    if (!v_loader.load(path)) {
        VV_LOG_ERROR("voice_load: failed to open %s", path.c_str());
        return false;
    }
    auto& m = v_loader;

    const int hidden    = m.get_i32("voice.hidden");
    const int head_dim  = m.get_i32("voice.head_dim");
    const int n_kv      = m.get_i32("voice.n_kv_heads");
    const int n_lm_l    = m.get_i32("voice.lm.n_layers");
    const int n_tlm_l   = m.get_i32("voice.tts_lm.n_layers");
    out->seq_lm  = m.get_i32("voice.lm.seq_len");
    out->seq_tlm = m.get_i32("voice.tts_lm.seq_len");

    if (hidden != model.cfg.hidden || head_dim != model.cfg.head_dim ||
        n_kv   != model.cfg.n_kv_heads ||
        n_lm_l  != model.cfg.n_layers_lm ||
        n_tlm_l != model.cfg.n_layers_tlm) {
        VV_LOG_ERROR("voice_load: shape mismatch with model "
                     "(hidden %d/%d head_dim %d/%d n_kv %d/%d "
                     "lm_layers %d/%d tlm_layers %d/%d)",
                     hidden, model.cfg.hidden, head_dim, model.cfg.head_dim,
                     n_kv, model.cfg.n_kv_heads,
                     n_lm_l, model.cfg.n_layers_lm,
                     n_tlm_l, model.cfg.n_layers_tlm);
        return false;
    }

    auto load_stack = [&](const char* prefix, int n_layers, int seq_len,
                          std::vector<LayerKV>* dst) {
        dst->assign(n_layers, {});
        const size_t n = static_cast<size_t>(head_dim) * n_kv * seq_len;
        for (int i = 0; i < n_layers; ++i) {
            char nk[64], nv[64];
            std::snprintf(nk, sizeof(nk), "%s.k.%d", prefix, i);
            std::snprintf(nv, sizeof(nv), "%s.v.%d", prefix, i);
            struct ggml_tensor* k = m.tensor(nk);
            struct ggml_tensor* v = m.tensor(nv);
            if (!k || !v) {
                VV_LOG_ERROR("voice_load: missing %s or %s", nk, nv);
                return false;
            }
            (*dst)[i].k.assign(n, 0.0f);
            (*dst)[i].v.assign(n, 0.0f);
            ggml_backend_tensor_get(k, (*dst)[i].k.data(), 0, sizeof(float) * n);
            ggml_backend_tensor_get(v, (*dst)[i].v.data(), 0, sizeof(float) * n);
            (*dst)[i].past_len = seq_len;
        }
        return true;
    };
    if (!load_stack("voice.lm",     n_lm_l,  out->seq_lm,  &out->kv_lm))  return false;
    if (!load_stack("voice.tts_lm", n_tlm_l, out->seq_tlm, &out->kv_tlm)) return false;

    struct ggml_tensor* tlm_h = m.tensor("voice.tts_lm.last_hidden");
    if (!tlm_h) {
        VV_LOG_ERROR("voice_load: missing voice.tts_lm.last_hidden");
        return false;
    }
    auto last_col = [&](struct ggml_tensor* t, int seq, std::vector<float>* dst) {
        dst->resize(hidden);
        ggml_backend_tensor_get(t, dst->data(),
                                sizeof(float) * static_cast<size_t>(hidden) * (seq - 1),
                                sizeof(float) * hidden);
    };
    last_col(tlm_h, out->seq_tlm, &out->tlm_last_hidden);

    // Optional negative branch (CFG).
    out->has_neg = m.get_bool("voice.has_neg", false);
    if (out->has_neg) {
        out->seq_neg_lm  = m.get_i32("voice.neg_lm.seq_len");
        out->seq_neg_tlm = m.get_i32("voice.neg_tts_lm.seq_len");
        if (!load_stack("voice.neg_lm",     n_lm_l,  out->seq_neg_lm,  &out->kv_neg_lm))  out->has_neg = false;
        if (!load_stack("voice.neg_tts_lm", n_tlm_l, out->seq_neg_tlm, &out->kv_neg_tlm)) out->has_neg = false;
        struct ggml_tensor* nh = m.tensor("voice.neg_tts_lm.last_hidden");
        if (out->has_neg && nh) {
            last_col(nh, out->seq_neg_tlm, &out->neg_tlm_last_hidden);
        }
    }

    VV_LOG_INFO("voice_load: %s  lm=%dx%d  tlm=%dx%d  neg=%s",
                path.c_str(), n_lm_l, out->seq_lm, n_tlm_l, out->seq_tlm,
                out->has_neg ? "on" : "off");
    return true;
}

}  // namespace vv
