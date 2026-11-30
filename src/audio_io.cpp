// WAV reading and writing (dr_wav) and resampling (soxr), each fault its own
// vv_status code (vibevoice.h).
#include "audio_io.hpp"
#include "common.hpp"

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

#include <soxr.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace vv {

int load_wav_mono_f32(const std::string& path, vv_audio* out) {
    if (!out) return VV_ERR_INVALID_ARG;

    drwav wav;
    if (!drwav_init_file(&wav, path.c_str(), nullptr)) {
        VV_LOG_ERROR("load_wav: failed to open %s", path.c_str());
        return VV_ERR_FILE_NOT_FOUND;
    }

    const size_t total = static_cast<size_t>(wav.totalPCMFrameCount);
    const int    ch    = static_cast<int>(wav.channels);
    const int    sr    = static_cast<int>(wav.sampleRate);

    std::vector<float> interleaved(total * ch);
    drwav_read_pcm_frames_f32(&wav, total, interleaved.data());
    drwav_uninit(&wav);

    auto* mono = static_cast<float*>(std::malloc(sizeof(float) * total));
    if (!mono) return VV_ERR_OUT_OF_MEMORY;

    if (ch == 1) {
        std::memcpy(mono, interleaved.data(), sizeof(float) * total);
    } else {
        const float inv = 1.0f / static_cast<float>(ch);
        for (size_t i = 0; i < total; ++i) {
            float s = 0.f;
            for (int c = 0; c < ch; ++c) s += interleaved[i * ch + c];
            mono[i] = s * inv;
        }
    }

    out->samples     = mono;
    out->n_samples   = total;
    out->sample_rate = sr;
    out->channels    = 1;
    return VV_OK;
}

int encode_wav_pcm16(const vv_audio& a, std::vector<unsigned char>* out) {
    if (!out || !a.samples || a.n_samples == 0) return VV_ERR_INVALID_ARG;

    drwav_data_format fmt{};
    fmt.container     = drwav_container_riff;
    fmt.format        = DR_WAVE_FORMAT_PCM;
    fmt.channels      = static_cast<drwav_uint32>(a.channels > 0 ? a.channels : 1);
    fmt.sampleRate    = static_cast<drwav_uint32>(a.sample_rate);
    fmt.bitsPerSample = 16;

    const size_t n = a.n_samples * fmt.channels;
    std::vector<int16_t> pcm(n);
    for (size_t i = 0; i < n; ++i) {
        float s = a.samples[i];
        s = std::max(-1.0f, std::min(1.0f, s));
        pcm[i] = static_cast<int16_t>(std::lround(s * 32767.0f));
    }

    void*  data = nullptr;
    size_t size = 0;
    drwav  wav;
    if (!drwav_init_memory_write(&wav, &data, &size, &fmt, nullptr)) {
        VV_LOG_ERROR("encode_wav: out of memory");
        return VV_ERR_WAV_WRITE;
    }
    const drwav_uint64 written = drwav_write_pcm_frames(&wav, a.n_samples, pcm.data());
    drwav_uninit(&wav);  // writes the final sizes into the header
    const bool whole = written == a.n_samples && data;
    if (whole) {
        const auto* b = static_cast<const unsigned char*>(data);
        out->assign(b, b + size);
    }
    drwav_free(data, nullptr);
    if (!whole) {
        VV_LOG_ERROR("encode_wav: out of memory after %llu of %zu frames",
                     static_cast<unsigned long long>(written), a.n_samples);
        return VV_ERR_WAV_WRITE;
    }
    return VV_OK;
}

int save_wav_pcm16(const std::string& path, const vv_audio& a) {
    std::vector<unsigned char> bytes;
    if (const int rc = encode_wav_pcm16(a, &bytes); rc != VV_OK) return rc;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        VV_LOG_ERROR("save_wav: failed to open %s for write", path.c_str());
        return VV_ERR_WAV_WRITE;
    }
    const bool whole = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (std::fclose(f) != 0 || !whole) {
        VV_LOG_ERROR("save_wav: failed to write %s", path.c_str());
        return VV_ERR_WAV_WRITE;
    }
    return VV_OK;
}

int resample(const std::vector<float>& in, int src_rate, int dst_rate,
             std::vector<float>* out) {
    if (!out || src_rate <= 0 || dst_rate <= 0) return VV_ERR_INVALID_ARG;
    if (in.empty() || src_rate == dst_rate) {
        *out = in;
        return VV_OK;
    }
    // librosa's resample(res_type="soxr_hq") through python-soxr: one shot,
    // float32 in and out, SOXR_HQ, ceil(n * dst / src) samples.
    const size_t olen = (in.size() * static_cast<size_t>(dst_rate) + src_rate - 1) /
                        static_cast<size_t>(src_rate);
    out->assign(olen, 0.0f);
    const soxr_io_spec_t      io = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
    const soxr_quality_spec_t q  = soxr_quality_spec(SOXR_HQ, 0);
    size_t odone = 0;
    const soxr_error_t err = soxr_oneshot(src_rate, dst_rate, 1,
                                          in.data(), in.size(), nullptr,
                                          out->data(), olen, &odone,
                                          &io, &q, nullptr);
    if (err) {
        VV_LOG_ERROR("soxr resampling %d -> %d Hz failed: %s", src_rate, dst_rate, err);
        out->clear();
        return VV_ERR_RESAMPLE;
    }
    out->resize(odone);
    return VV_OK;
}

int load_wav_24k_mono(const std::string& path, std::vector<float>* out) {
    if (!out) return VV_ERR_INVALID_ARG;

    vv_audio a{};
    int rc = load_wav_mono_f32(path, &a);
    if (rc != VV_OK) return rc;

    std::vector<float> samples(a.samples, a.samples + a.n_samples);
    const int src_sr = a.sample_rate;
    vv_audio_free(&a);

    if (src_sr == kVibeVoiceSampleRate) {
        *out = std::move(samples);
    } else {
        return resample(samples, src_sr, kVibeVoiceSampleRate, out);
    }
    return VV_OK;
}

}  // namespace vv

extern "C" {

int vv_load_wav(const char* path, vv_audio* out) {
    if (!path || !out) return VV_ERR_INVALID_ARG;
    return vv::load_wav_mono_f32(path, out);
}

int vv_save_wav(const char* path, const vv_audio* in) {
    if (!path || !in) return VV_ERR_INVALID_ARG;
    return vv::save_wav_pcm16(path, *in);
}

}  // extern "C"
