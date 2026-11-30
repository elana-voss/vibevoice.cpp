// vibevoice_capi.h - flat C ABI for dlopen / purego callers.
//
// This is a *separate* header from vibevoice.h on purpose: a stateless,
// file-path-oriented surface a caller binds by symbol name (dlsym, Go's
// purego). Its shape began as a copy of LocalAI's qwen3-tts-cpp backend;
// the signatures are this library's own (vv_capi_load takes this engine's
// paths; the cancel and WAV-buffer calls have no counterpart there).
//
// Lifetime: a single global engine. vv_capi_load loads it (again: replaces
// it), any number of renders follow, vv_capi_unload frees it.
//
// Why a separate flat ABI instead of the existing vibevoice.h:
//   * No opaque pointers — purego pinning lifetimes is fiddly.
//   * No callee-allocated buffers — output via a WAV path or a callback
//     that gets the samples or WAV bytes for the length of the call.
//   * Each call that can fail returns an int: 0 on success, else a
//     vv_status code (vibevoice.h).

#ifndef VIBEVOICE_CAPI_H
#define VIBEVOICE_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Loads the engine:
//   tts_model_path  - realtime-0.5b or 1.5b gguf, required.
//   tokenizer_path  - tokenizer gguf,     required.
//   voice_path      - voice gguf (realtime-0.5b), may be NULL.
//                     Multiple voices: re-call with a different path,
//                     or pass NULL here and a per-call voice path to
//                     vv_capi_tts.
//   n_threads       - 0 → auto-detect.
// Returns 0 on success, non-zero error code otherwise. Idempotent —
// calling twice replaces the engine.
int vv_capi_load(const char* tts_model_path,
                 const char* tokenizer_path,
                 const char* voice_path,
                 int         n_threads);

// Synthesize `text` into a 24 kHz mono WAV at `dst_wav_path`. The TTS
// path is selected by the loaded model's variant:
//
//   * realtime-0.5b -> uses `voice_path` (a pre-baked voice gguf).
//                      `ref_audio_paths` must be NULL / n_ref_audio == 0.
//   * 1.5b          -> uses `ref_audio_paths` — one WAV per speaker,
//                      24 kHz mono. `n_ref_audio_paths` is the number
//                      of distinct speakers (>= 1; the dialog in `text`
//                      can reference Speaker 0 .. n-1). `voice_path`
//                      must be NULL.
//
// `text` is either a plain sentence (single-speaker convenience —
// auto-wrapped as "Speaker 0: ...") or speaker-tagged dialog with one
// "Speaker N:" line per turn (passed through verbatim).
//
// `voice_path` may be NULL if already supplied to vv_capi_load.
// n_diffusion_steps == 0 and cfg_scale == 0 -> the default for both models
// (5 steps, cfg 1.5; cfg 1.0 disables CFG), max_speech_frames == 0 -> the model's own limit
// (the 1.5B counts steps: speech frames and its start/end tokens),
// seed == 0 -> 1234 (the default; a caller wanting a random seed passes one).
int vv_capi_tts(const char*        text,
                const char*        voice_path,
                const char* const* ref_audio_paths,
                int                n_ref_audio_paths,
                const char*        dst_wav_path,
                int                n_diffusion_steps,
                float              cfg_scale,
                int                max_speech_frames,
                uint32_t           seed);

// Asked by a render about once per speech window (0.5B) or step (1.5B), and
// once before it starts: non-zero stops it. It reads no model state and
// draws no random number, so a render it never stops equals vv_capi_tts's.
typedef int (*vv_cancel_cb)(void* user);

// vv_capi_tts with a cancel callback (NULL: never cancelled). A cancelled
// render returns VV_ERR_CANCELLED (-21, vibevoice.h) and writes no WAV; the
// next render is unaffected. The 1.5B's voice encoding and prefill run
// uncancelled. vv_capi_tts calls this with NULL.
int vv_capi_tts_cancellable(const char*        text,
                            const char*        voice_path,
                            const char* const* ref_audio_paths,
                            int                n_ref_audio_paths,
                            const char*        dst_wav_path,
                            int                n_diffusion_steps,
                            float              cfg_scale,
                            int                max_speech_frames,
                            uint32_t           seed,
                            vv_cancel_cb       cancelled,
                            void*              user);

// Gets a render's WAV file in memory: `n_bytes` bytes, valid only during the
// call (copy them to keep them).
typedef void (*vv_wav_cb)(const unsigned char* bytes, size_t n_bytes, void* user);

// vv_capi_tts_cancellable without a file: on success `on_wav` is called once
// with the bytes vv_capi_tts_cancellable writes to `dst_wav_path` for the same
// arguments. Return codes and the cancel as there; a failed or cancelled
// render does not call `on_wav`.
int vv_capi_tts_wav_buffer(const char*        text,
                           const char*        voice_path,
                           const char* const* ref_audio_paths,
                           int                n_ref_audio_paths,
                           int                n_diffusion_steps,
                           float              cfg_scale,
                           int                max_speech_frames,
                           uint32_t           seed,
                           vv_cancel_cb       cancelled,
                           void*              cancel_user,
                           vv_wav_cb          on_wav,
                           void*              wav_user);

// Streaming counterpart of vv_capi_tts for the realtime-0.5B model. Each
// decoded audio window is converted to 24 kHz mono signed-16-bit PCM and handed
// to `on_pcm` as soon as it is produced. Concatenating every callback's samples
// yields as many samples as vv_capi_tts writes to a WAV for the same
// text/voice/seed, each within a few int16 steps of it: vv_capi_tts decodes
// in 12-frame pieces, the stream one window at a time.
//
//   text              - sentence or speaker-tagged dialog (see vv_capi_tts).
//   voice_path        - voice gguf; may be NULL if supplied to vv_capi_load.
//   n_diffusion_steps - 0 → 5. cfg_scale 0 → 1.5. max_speech_frames 0 → the model's own limit.
//   seed              - 0 → 1234.
//   on_pcm            - called per window; return non-zero to abort cleanly.
//   user              - opaque pointer forwarded to on_pcm.
//
// Realtime-0.5B only: returns VV_ERR_STREAM_UNSUPPORTED (-20) if a 1.5B model is loaded.
// Returns 0 on success, non-zero error code otherwise.
typedef int (*vv_pcm_cb)(const int16_t* samples, int n_samples, void* user);
int vv_capi_tts_stream(const char* text,
                       const char* voice_path,
                       int         n_diffusion_steps,
                       float       cfg_scale,
                       int         max_speech_frames,
                       uint32_t    seed,
                       vv_pcm_cb   on_pcm,
                       void*       user);

// Free engine state. Optional — process exit also frees it.
void vv_capi_unload(void);

// Build / version info. Returns a pointer to a static string; do not free.
const char* vv_capi_version(void);

// Deprecated: voice-cloning via the realtime-0.5B is not supported; the
// public realtime weights ship without encoders. Load
// a 1.5B gguf and call vv_capi_tts with `ref_audio_path` instead.
int vv_capi_voice_clone(const char* src_wav_path,
                        const char* dst_voice_gguf_path,
                        int         with_cfg);

#ifdef __cplusplus
}
#endif

#endif  // VIBEVOICE_CAPI_H
