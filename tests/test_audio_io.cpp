// Resampler test: a 16 kHz sine resampled to 24 kHz keeps its frequency and
// has no alias (no energy above the source's 8 kHz Nyquist). Then a WAV
// roundtrip: synthesize a sine, save WAV, reload, verify samples.

#include "audio_io.hpp"
#include "vibevoice.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr float kPi = 3.14159265358979323846f;

// Power of x[0..n) at frequency f (Hz) for sample rate sr: |DFT bin|^2 / n.
double power_at(const float* x, size_t n, double f, int sr) {
    double re = 0, im = 0;
    for (size_t i = 0; i < n; ++i) {
        const double ph = 2.0 * 3.14159265358979323846 * f * i / sr;
        re += x[i] * std::cos(ph);
        im -= x[i] * std::sin(ph);
    }
    return (re * re + im * im) / n;
}
}  // namespace

int main() {
    const int   sr   = 16000;
    const float freq = 3000.0f;
    const int   n    = sr;  // 1 second
    std::vector<float> sine(n);
    for (int i = 0; i < n; ++i) {
        sine[i] = 0.5f * std::sin(2.0f * kPi * freq * i / sr);
    }

    // 16 kHz -> 24 kHz. A window of 0.5 s in the middle (whole periods of
    // 3 kHz, bins every 2 Hz), away from the filter's edges: the 3 kHz bin
    // holds nearly all the power and the band 8..12 kHz none (linear
    // interpolation leaves the image at 16 - 3 = 13 kHz, folded to 11 kHz).
    std::vector<float> up;
    if (vv::resample(sine, sr, 24000, &up) != VV_OK) {
        std::fprintf(stderr, "FAIL: resample returned an error\n");
        return 1;
    }
    if (up.size() != 24000) {
        std::fprintf(stderr, "FAIL: %zu samples, want 24000\n", up.size());
        return 2;
    }
    const size_t off = 6000, win = 12000;
    double total = 0;
    for (size_t i = off; i < off + win; ++i) total += double(up[i]) * up[i];
    const double at_f = 2.0 * power_at(up.data() + off, win, freq, 24000);
    double alias = 0;
    for (int f = 8000; f < 12000; f += 2) {
        alias += 2.0 * power_at(up.data() + off, win, f, 24000);
    }
    const double keep     = at_f / total;
    const double alias_db = 10.0 * std::log10(alias / total + 1e-30);
    if (keep < 0.999 || alias_db > -60.0) {
        std::fprintf(stderr, "FAIL: 3 kHz holds %.5f of the power, 8-12 kHz %.1f dB\n",
                     keep, alias_db);
        return 3;
    }

    // WAV roundtrip.
    const std::string path = "vibevoice_audio_io_test.wav";
    vv_audio out{};
    out.samples     = sine.data();
    out.n_samples   = sine.size();
    out.sample_rate = sr;
    out.channels    = 1;
    if (vv_save_wav(path.c_str(), &out) != VV_OK) {
        std::fprintf(stderr, "save_wav failed\n");
        return 4;
    }

    vv_audio loaded{};
    if (vv_load_wav(path.c_str(), &loaded) != VV_OK) {
        std::fprintf(stderr, "load_wav failed\n");
        return 5;
    }
    if (loaded.sample_rate != sr) {
        std::fprintf(stderr, "rate mismatch: %d vs %d\n", loaded.sample_rate, sr);
        vv_audio_free(&loaded);
        return 6;
    }
    if (loaded.n_samples != sine.size()) {
        std::fprintf(stderr, "length mismatch: %zu vs %zu\n", loaded.n_samples, sine.size());
        vv_audio_free(&loaded);
        return 7;
    }
    // 16-bit PCM quantization: max-abs error <= ~3e-5 expected.
    float max_err = 0;
    for (size_t i = 0; i < loaded.n_samples; ++i) {
        max_err = std::max(max_err, std::fabs(loaded.samples[i] - sine[i]));
    }
    vv_audio_free(&loaded);
    if (max_err > 1e-3f) {
        std::fprintf(stderr, "wav roundtrip max-err too high: %f\n", max_err);
        return 8;
    }

    std::printf("audio_io ok: 3 kHz keeps %.5f, alias %.1f dB, wav max-err=%.6f\n",
                keep, alias_db, max_err);
    return 0;
}
