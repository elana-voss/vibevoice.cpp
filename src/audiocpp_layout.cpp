// Translating an audio.cpp VibeVoice GGUF into our layout: tensor names by
// the removed converter's REWRITES table, settings from the embedded
// config.json by its config block. nlohmann/json reads the config; it is
// named only here.
#include "audiocpp_layout.hpp"
#include "common.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace vv {

namespace {

using json = nlohmann::json;

bool eat(std::string_view& s, std::string_view p) {
    if (s.substr(0, p.size()) != p) return false;
    s.remove_prefix(p.size());
    return true;
}

// Reads "<digits>." off the front of s.
bool eat_index(std::string_view& s, std::string* idx) {
    size_t n = 0;
    while (n < s.size() && std::isdigit(static_cast<unsigned char>(s[n]))) ++n;
    if (n == 0 || n >= s.size() || s[n] != '.') return false;
    idx->assign(s.substr(0, n));
    s.remove_prefix(n + 1);
    return true;
}

bool weight_or_bias(std::string_view s) { return s == "weight" || s == "bias"; }

// After "model.language_model." / "model.tts_language_model.".
std::string qwen2_name(std::string_view s) {
    if (s == "embed_tokens.weight") return "tok_embd.weight";
    if (s == "norm.weight")         return "output_norm.weight";
    std::string i;
    if (!eat(s, "layers.") || !eat_index(s, &i)) return "";
    const std::string b = "blk." + i + ".";
    if (eat(s, "self_attn.")) {
        if (s.size() < 7 || s.substr(1, 6) != "_proj.") return "";
        const char p = s[0];
        const std::string_view x = s.substr(7);
        if ((p == 'q' || p == 'k' || p == 'v') && weight_or_bias(x))
            return b + "attn_" + p + "." + std::string(x);
        if (p == 'o' && x == "weight") return b + "attn_o.weight";
        return "";
    }
    if (s == "input_layernorm.weight")          return b + "attn_norm.weight";
    if (s == "post_attention_layernorm.weight") return b + "ffn_norm.weight";
    for (const char* p : {"gate", "up", "down"})
        if (s == "mlp." + std::string(p) + "_proj.weight") return b + "ffn_" + p + ".weight";
    return "";
}

// Connectors (fc1, norm, fc2) and the EOS classifier (fc1, fc2).
std::string fc_name(const char* out, std::string_view s, bool has_norm) {
    if (has_norm && s == "norm.weight") return std::string(out) + ".norm.weight";
    for (const char* fc : {"fc1.", "fc2."}) {
        std::string_view r = s;
        if (eat(r, fc) && weight_or_bias(r)) return std::string(out) + "." + fc + std::string(r);
    }
    return "";
}

// After "model.prediction_head.".
std::string head_name(std::string_view s) {
    if (s == "noisy_images_proj.weight")              return "dh.noisy_proj";
    if (s == "cond_proj.weight")                      return "dh.cond_proj";
    if (s == "t_embedder.mlp.0.weight")               return "dh.t_embed_lin1";
    if (s == "t_embedder.mlp.2.weight")               return "dh.t_embed_lin2";
    if (s == "final_layer.linear.weight")             return "dh.final.proj";
    if (s == "final_layer.adaLN_modulation.1.weight") return "dh.final.adaln";
    std::string i;
    if (!eat(s, "layers.") || !eat_index(s, &i)) return "";
    const std::string b = "dh.layer_" + i + ".";
    if (s == "norm.weight")               return b + "norm";
    if (s == "adaLN_modulation.1.weight") return b + "adaln";
    for (const char* p : {"gate", "up", "down"})
        if (s == "ffn." + std::string(p) + "_proj.weight") return b + "ffn_" + p;
    return "";
}

// After "model.<acoustic|semantic>_tokenizer.<encoder|decoder>.".
std::string coder_name(std::string_view s, const std::string& out, bool decoder) {
    std::string i, j;
    {
        std::string_view r = s;
        if (eat(r, "head.conv.conv.") && weight_or_bias(r)) return out + ".head." + std::string(r);
    }
    if (!decoder && eat(s, "downsample_layers.")) {
        if (!eat_index(s, &i) || !eat(s, "0.conv.conv.") || !weight_or_bias(s)) return "";
        return out + (i == "0" ? ".stem." : ".down_" + i + ".") + std::string(s);
    }
    if (decoder && eat(s, "upsample_layers.")) {
        if (!eat_index(s, &i)) return "";
        if (i == "0") {
            if (eat(s, "0.conv.conv.") && weight_or_bias(s)) return out + ".stem." + std::string(s);
            return "";
        }
        if (eat(s, "0.convtr.convtr.") && weight_or_bias(s)) return out + ".up_" + i + "." + std::string(s);
        return "";
    }
    if (!eat(s, "stages.") || !eat_index(s, &i) || !eat_index(s, &j)) return "";
    const std::string b = out + ".stage_" + i + "_block_" + j + ".weight.";
    if (s == "norm.weight")     return b + "norm";
    if (s == "ffn_norm.weight") return b + "ffn_norm";
    if (s == "gamma")           return b + "gamma";
    if (s == "ffn_gamma")       return b + "ffn_gamma";
    if (eat(s, "mixer.conv.conv.conv.")) return weight_or_bias(s) ? b + "mixer_" + std::string(s) : "";
    for (const char* l : {"linear1", "linear2"}) {
        std::string_view r = s;
        if (eat(r, "ffn.") && eat(r, l) && eat(r, ".") && weight_or_bias(r))
            return b + "ffn_" + l + (r == "weight" ? "" : "_bias");
    }
    return "";
}

// Integer array of any integer element type, widened.
bool int_array(struct gguf_context* g, const char* key, std::vector<int64_t>* out) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY) return false;
    const enum gguf_type t = gguf_get_arr_type(g, k);
    // gguf_get_arr_data aborts on a string array: the type is checked first.
    if (t != GGUF_TYPE_UINT8 && t != GGUF_TYPE_INT32 && t != GGUF_TYPE_UINT32 &&
        t != GGUF_TYPE_INT64 && t != GGUF_TYPE_UINT64) return false;
    const size_t n = gguf_get_arr_n(g, k);
    const void* d  = gguf_get_arr_data(g, k);
    out->resize(n);
    for (size_t i = 0; i < n; ++i) {
        switch (t) {
            case GGUF_TYPE_UINT8:  (*out)[i] = static_cast<const uint8_t*>(d)[i];  break;
            case GGUF_TYPE_INT32:  (*out)[i] = static_cast<const int32_t*>(d)[i];  break;
            case GGUF_TYPE_UINT32: (*out)[i] = static_cast<const uint32_t*>(d)[i]; break;
            case GGUF_TYPE_INT64:  (*out)[i] = static_cast<const int64_t*>(d)[i];  break;
            case GGUF_TYPE_UINT64: (*out)[i] = static_cast<int64_t>(static_cast<const uint64_t*>(d)[i]); break;
            default: return false;
        }
    }
    return true;
}

bool str_array(struct gguf_context* g, const char* key, std::vector<std::string>* out) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(g, k) != GGUF_TYPE_STRING) return false;
    const size_t n = gguf_get_arr_n(g, k);
    out->resize(n);
    for (size_t i = 0; i < n; ++i) {
        const char* s = gguf_get_arr_str(g, k, i);
        (*out)[i] = s ? s : "";
    }
    return true;
}

std::string str_value(struct gguf_context* g, const char* key) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_STRING) return "";
    const char* s = gguf_get_val_str(g, k);
    return s ? s : "";
}

// One embedded file's bytes, "" when absent.
std::string embedded_file(struct gguf_context* g, const std::string& name) {
    std::vector<std::string> names;
    std::vector<int64_t> offsets;
    const int64_t kd = gguf_find_key(g, "audiocpp.embedded_files.data");
    if (!str_array(g, "audiocpp.embedded_files.names", &names) ||
        !int_array(g, "audiocpp.embedded_files.offsets", &offsets) || kd < 0 ||
        gguf_get_kv_type(g, kd) != GGUF_TYPE_ARRAY) return "";
    const enum gguf_type dt = gguf_get_arr_type(g, kd);
    if (dt != GGUF_TYPE_UINT8 && dt != GGUF_TYPE_INT8) return "";
    const int64_t size = static_cast<int64_t>(gguf_get_arr_n(g, kd));
    const auto* data = static_cast<const char*>(gguf_get_arr_data(g, kd));
    for (size_t i = 0; i < names.size() && i < offsets.size(); ++i) {
        if (names[i] != name) continue;
        const int64_t from = offsets[i];
        const int64_t to   = i + 1 < offsets.size() ? offsets[i + 1] : size;
        if (from < 0 || to < from || to > size) return "";
        return std::string(data + from, data + to);
    }
    return "";
}

// "3-3-3-8" or [3, 3, 3, 8].
std::vector<int32_t> depths_of(const json& v) {
    std::vector<int32_t> out;
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        size_t from = 0;
        while (from <= s.size()) {
            const size_t dash = s.find('-', from);
            const size_t to = dash == std::string::npos ? s.size() : dash;
            out.push_back(std::stoi(s.substr(from, to - from)));
            from = to + 1;
        }
    } else if (v.is_array()) {
        for (const auto& x : v) out.push_back(x.get<int32_t>());
    }
    return out;
}

const json& object_at(const json& j, const char* key) {
    static const json empty = json::object();
    auto it = j.find(key);
    return (it != j.end() && it->is_object()) ? *it : empty;
}

bool has_prefix(const std::vector<std::string>& names, const char* p) {
    const size_t n = std::strlen(p);
    return std::any_of(names.begin(), names.end(),
                       [&](const std::string& s) { return s.compare(0, n, p) == 0; });
}

// The converter's config block (converter lines 286-360).
void settings_from_config(const json& cfg, ForeignLayout* out) {
    const json& dec = cfg.at("decoder_config");
    const json& ac  = cfg.at("acoustic_tokenizer_config");
    const json& sm  = object_at(cfg, "semantic_tokenizer_config");
    const json& dh  = object_at(cfg, "diffusion_head_config");

    std::string arch;
    if (cfg.contains("architectures") && cfg["architectures"].is_array() &&
        !cfg["architectures"].empty())
        arch = cfg["architectures"][0].get<std::string>();
    const json tts_layers_v = cfg.value("tts_backbone_num_hidden_layers", json());
    const int n_tts = tts_layers_v.is_number_integer() ? tts_layers_v.get<int>() : 0;

    const auto& names = out->names;
    const bool has_lm_head = has_prefix(names, "lm_head");
    std::string variant;
    if (arch.find("Streaming") != std::string::npos || n_tts > 0) variant = "realtime-0.5b";
    else if (arch.find("ASR") != std::string::npos)                variant = "asr-7b";
    else if (has_prefix(names, "dh.") && has_prefix(names, "at.dec.")) variant = "1.5b";
    else if (has_lm_head)                                          variant = "asr-7b";
    else variant = cfg.value("model_type", std::string("vibevoice"));
    out->str["vibevoice.variant"] = variant;

    if (variant == "1.5b" && dec.value("tie_word_embeddings", false) && !has_lm_head)
        out->aliases.emplace_back("lm_head.weight", "lm.tok_embd.weight");

    const int hidden  = dec.at("hidden_size").get<int>();
    const int heads   = dec.at("num_attention_heads").get<int>();
    const int n_total = dec.at("num_hidden_layers").get<int>();
    if (heads <= 0) throw std::runtime_error("num_attention_heads is not positive");
    out->i32["vibevoice.hidden"]       = hidden;
    out->i32["vibevoice.n_layers_lm"]  = n_tts > 0 ? n_total - n_tts : n_total;
    out->i32["vibevoice.n_layers_tlm"] = n_tts;
    out->i32["vibevoice.n_heads"]      = heads;
    out->i32["vibevoice.n_kv_heads"]   = dec.at("num_key_value_heads").get<int>();
    out->i32["vibevoice.head_dim"]     = hidden / heads;
    out->i32["vibevoice.vocab_size"]   = dec.at("vocab_size").get<int>();
    out->f32["vibevoice.rope_theta"]   = dec.at("rope_theta").get<float>();
    out->f32["vibevoice.rms_norm_eps"] = dec.at("rms_norm_eps").get<float>();
    out->i32["vibevoice.max_position_embeddings"] = dec.at("max_position_embeddings").get<int>();

    out->i32["vibevoice.acoustic.vae_dim"] = ac.at("vae_dim").get<int>();
    out->f32["vibevoice.acoustic.fix_std"] = ac.value("fix_std", 0.5f);
    out->i32_arr["vibevoice.acoustic.encoder_ratios"] = ac.at("encoder_ratios").get<std::vector<int32_t>>();
    const std::vector<int32_t> enc_d = depths_of(ac.at("encoder_depths"));
    out->i32_arr["vibevoice.acoustic.encoder_depths"] = enc_d;
    std::vector<int32_t> dec_d = depths_of(ac.value("decoder_depths", json()));
    if (dec_d.empty()) dec_d.assign(enc_d.rbegin(), enc_d.rend());
    out->i32_arr["vibevoice.acoustic.decoder_depths"] = dec_d;

    if (!sm.empty()) {
        out->i32["vibevoice.semantic.vae_dim"] =
            sm.value("vae_dim", cfg.value("semantic_vae_dim", 128));
        out->i32_arr["vibevoice.semantic.encoder_ratios"] = sm.at("encoder_ratios").get<std::vector<int32_t>>();
        out->i32_arr["vibevoice.semantic.encoder_depths"] = depths_of(sm.at("encoder_depths"));
    }
    if (!dh.empty()) {
        out->i32["vibevoice.diffusion.head_layers"] = dh.value("head_layers", 4);
        out->f32["vibevoice.diffusion.ffn_ratio"]   = dh.value("head_ffn_ratio", 3.0f);
        out->i32["vibevoice.diffusion.latent"]      = dh.value("latent_size", 64);
        out->f32["vibevoice.diffusion.eps"]         = dh.value("rms_norm_eps", 1.0e-5f);
    }
    out->i32["vibevoice.sample_rate"] = 24000;
}

}  // namespace

std::string audiocpp_tensor_name(const std::string& hf) {
    std::string_view s = hf;
    if (s == "lm_head.weight") return hf;
    if (eat(s, "tts_eos_classifier.")) return fc_name("eos", s, false);
    if (!eat(s, "model.")) return "";
    if (eat(s, "language_model.")) {
        const std::string n = qwen2_name(s);
        return n.empty() ? n : "lm." + n;
    }
    if (eat(s, "tts_language_model.")) {
        const std::string n = qwen2_name(s);
        return n.empty() ? n : "tlm." + n;
    }
    if (s == "tts_input_types.weight") return "tts.input_types.weight";
    if (s == "speech_scaling_factor")  return "speech.scaling";
    if (s == "speech_bias_factor")     return "speech.bias";
    if (eat(s, "acoustic_connector."))          return fc_name("ac", s, true);
    if (eat(s, "semantic_connector."))          return fc_name("sc", s, true);
    if (eat(s, "prediction_head."))             return head_name(s);
    if (eat(s, "acoustic_tokenizer.encoder."))  return coder_name(s, "at.enc", false);
    if (eat(s, "acoustic_tokenizer.decoder."))  return coder_name(s, "at.dec", true);
    if (eat(s, "semantic_tokenizer.encoder."))  return coder_name(s, "st.enc", false);
    return "";
}

LayoutKind read_audiocpp_layout(struct gguf_context* g, ForeignLayout* out) {
    if (str_value(g, "general.architecture") != "audiocpp") return LayoutKind::Native;
    const std::string family = str_value(g, "audiocpp.model_spec.family");
    if (family != "vibevoice") {
        VV_LOG_ERROR("audio.cpp file of family '%s', not VibeVoice", family.c_str());
        return LayoutKind::Error;
    }

    const int64_t n = gguf_get_n_tensors(g);
    std::vector<std::string> real;
    if (!str_array(g, "audiocpp.tensor_names", &real) || static_cast<int64_t>(real.size()) != n) {
        VV_LOG_ERROR("audio.cpp file: audiocpp.tensor_names missing or not one per tensor");
        return LayoutKind::Error;
    }
    out->names.assign(static_cast<size_t>(n), "");
    int unmapped = 0;
    for (int64_t i = 0; i < n; ++i) {
        const std::string stored = gguf_get_tensor_name(g, i);
        // A long name is stored as _audiocpp.<index>; the others must agree
        // with the array, which shows the array is indexed by position.
        if (stored.rfind("_audiocpp.", 0) != 0 && stored != real[i]) {
            VV_LOG_ERROR("audio.cpp file: tensor %lld is %s, audiocpp.tensor_names says %s",
                         static_cast<long long>(i), stored.c_str(), real[i].c_str());
            return LayoutKind::Error;
        }
        out->names[i] = audiocpp_tensor_name(real[i]);
        if (out->names[i].empty()) ++unmapped;
    }
    if (unmapped > 0) VV_LOG_WARN("audio.cpp file: %d tensors have no use here", unmapped);

    const std::string text = embedded_file(g, "config.json");
    if (text.empty()) {
        VV_LOG_ERROR("audio.cpp file: no embedded config.json");
        return LayoutKind::Error;
    }
    try {
        settings_from_config(json::parse(text), out);
    } catch (const std::exception& e) {
        VV_LOG_ERROR("audio.cpp file: config.json unreadable: %s", e.what());
        return LayoutKind::Error;
    }
    return LayoutKind::AudioCpp;
}

}  // namespace vv
