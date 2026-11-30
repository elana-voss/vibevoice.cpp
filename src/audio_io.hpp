#ifndef VIBEVOICE_AUDIO_IO_HPP
#define VIBEVOICE_AUDIO_IO_HPP

// Minimal WAV I/O + a resampler (libsoxr). The runtime works at 24 kHz mono
// internally; this header is the single converging point for audio I/O.

#include "vibevoice.h"

#include <cstddef>
#include <string>
#include <vector>

namespace vv {

constexpr int kVibeVoiceSampleRate = 24000;

// Load a WAV file into a vv_audio (mono float32). Multi-channel input is
// downmixed to mono. Caller owns vv_audio_free(out).
int load_wav_mono_f32(const std::string& path, vv_audio* out);

// A float32 vv_audio as the bytes of a 16-bit PCM WAV file (each sample
// clamped to [-1, 1], times 32767, rounded).
int encode_wav_pcm16(const vv_audio& a, std::vector<unsigned char>* out);

// Writes encode_wav_pcm16's bytes to `path`.
int save_wav_pcm16(const std::string& path, const vv_audio& a);

// Resample mono float32 from src_rate to dst_rate (libsoxr, high quality, as
// librosa's default in Microsoft's processor); ceil(n * dst / src) samples.
// Only at I/O boundaries, never inside the model graph.
int resample(const std::vector<float>& in, int src_rate, int dst_rate,
             std::vector<float>* out);

// Convenience: read a WAV from disk and produce a 24 kHz mono float32 buffer.
int load_wav_24k_mono(const std::string& path, std::vector<float>* out);

}  // namespace vv

#endif  // VIBEVOICE_AUDIO_IO_HPP
