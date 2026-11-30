// Decoder chunked-vs-single-shot parity. Gated: needs a realtime-0.5b gguf via
// VIBEVOICE_TTS_MODEL. Proves run_decoder_chunk_streaming == decode_latent_sequence
// within float rounding, on random latents at the model's scale (latent /
// speech_scaling - speech_bias, as generation feeds the decoder; unscaled N(0,1)
// latents decode to near silence, where rounding dominates). Prints the error
// per 6-frame window.
#include "vibevoice.h"
#include "vibevoice_tts.hpp"
#include "acoustic_tokenizer.hpp"
#include "test_util.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    std::vector<const char*> env;
    if (!need_files("test_decoder_chunked_parity", {"VIBEVOICE_TTS_MODEL"}, &env)) return 77;
    const char* model_env = env[0];
    vv::VibeVoiceModel model;
    if (!vv::vibevoice_load(model_env, &model)) { std::fprintf(stderr, "FAIL: load\n"); return 1; }
    if (model.variant != "realtime-0.5b") { std::fprintf(stderr, "FAIL: want realtime-0.5b got %s\n", model.variant.c_str()); return 2; }

    const int latent = model.cfg.latent;
    const int N = 48;  // frames (~6.4 s), multiple of the 6-frame window
    std::mt19937 rng(1234); std::normal_distribution<float> nd(0.f,1.f);
    std::vector<float> scaled((size_t)latent*N);
    for (auto& v : scaled) v = nd(rng) / model.cfg.speech_scaling - model.cfg.speech_bias;

    // Reference: single-shot decode. decode_latent_sequence takes per-frame
    // [latent] latents (frame-major, latent-fastest) and applies the ggml-order
    // packing internally (see vibevoice_tts.cpp) — the same packing the streaming
    // path applies per chunk. We feed the identical buffer to both paths so the
    // packing is applied consistently downstream.
    std::vector<float> ref = vv::decode_latent_sequence(model.cfg, model.w, scaled.data(), N);
    if (ref.empty()) { std::fprintf(stderr, "FAIL: single-shot decode empty\n"); return 3; }

    // Streaming: 6-frame windows, shared cache.
    std::vector<float> got; got.reserve(ref.size());
    vv::StreamingCache cache; cache.is_first_chunk = true;
    const int W = 6;
    for (int off = 0; off < N; off += W) {
        const int fn = std::min(W, N - off);
        std::vector<float> win_audio;
        const bool first = (off == 0), final = (off + fn >= N);
        if (!vv::run_decoder_chunk_streaming(model.cfg, model.w, scaled.data() + (size_t)off*latent,
                                             fn, cache, first, final, &win_audio)) {
            std::fprintf(stderr, "FAIL: stream chunk at %d\n", off); return 4;
        }
        got.insert(got.end(), win_audio.begin(), win_audio.end());
    }

    // One graph for the seven equal windows, one for the final (padded) one.
    if (cache.graph_builds != 2) { std::fprintf(stderr, "FAIL: graph built %d times, want 2\n", cache.graph_builds); return 7; }
    if (got.size() != ref.size()) { std::fprintf(stderr, "FAIL: len stream=%zu single=%zu\n", got.size(), ref.size()); return 5; }
    double sd=0, sr=0, maxabs=0;
    for (size_t i=0;i<ref.size();++i){ double d=(double)ref[i]-got[i]; sd+=d*d; sr+=(double)ref[i]*ref[i]; maxabs=std::max(maxabs,std::fabs(d)); }
    const double rmse=std::sqrt(sd/ref.size()), rref=std::sqrt(sr/ref.size());
    const size_t per_win = ref.size() / (N / W);
    for (size_t w0 = 0; w0 < ref.size(); w0 += per_win) {
        double a=0, b=0;
        for (size_t i=w0;i<std::min(ref.size(),w0+per_win);++i){ double d=(double)ref[i]-got[i]; a+=d*d; b+=(double)ref[i]*ref[i]; }
        std::printf("window %zu: rmse/rms=%.4f rms=%.3g\n", w0/per_win, std::sqrt(a/std::max(b,1e-30)), std::sqrt(b/per_win));
    }
    std::printf("decoder parity: max_abs=%.4f rmse/rms=%.4f\n", maxabs, rmse/std::max(rref,1e-12));
    if (rmse/std::max(rref,1e-12) > 0.01) { std::fprintf(stderr,"FAIL: decoder streaming diverges\n"); return 6; }
    return 0;
}
