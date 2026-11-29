#ifndef VIBEVOICE_H
#define VIBEVOICE_H

/* The library's status codes, logging, version and WAV audio buffers;
   synthesis and transcription are in vibevoice_capi.h. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(VIBEVOICE_SHARED)
#  ifdef VIBEVOICE_BUILD
#    define VV_API __declspec(dllexport)
#  else
#    define VV_API __declspec(dllimport)
#  endif
#else
#  define VV_API
#endif

/* ---------- status codes ---------- */
/* Every return of the library is one of these: one code per fault, each value
   once (tests/test_status_codes.cpp checks the list). The error logged before
   the return says where the fault happened. */
#define VV_STATUS_LIST(X)                                                        \
    X(VV_OK,                       0) /* success */                             \
    X(VV_ERR_GENERIC,             -1) /* unspecified; no path returns it */     \
    X(VV_ERR_INVALID_ARG,         -2) /* a required argument is null or empty */\
    X(VV_ERR_FILE_NOT_FOUND,      -3) /* a WAV file could not be opened */      \
    X(VV_ERR_FILE_FORMAT,         -4) /* unused, kept for callers */            \
    X(VV_ERR_OUT_OF_MEMORY,       -5) /* a host allocation failed */            \
    X(VV_ERR_NOT_IMPLEMENTED,     -6) /* voice cloning to a voice file */       \
    X(VV_ERR_TOKENIZER,           -7) /* the tokenizer file failed to load */   \
    X(VV_ERR_AUDIO,               -8) /* an input WAV unreadable or empty */    \
    X(VV_ERR_MODEL_LOAD,          -9) /* a model file failed to load */         \
    X(VV_ERR_VOICE_LOAD,         -10) /* a voice file failed to load */         \
    X(VV_ERR_NO_TTS_MODEL,       -11) /* no speech model loaded */              \
    X(VV_ERR_NO_ASR_MODEL,       -12) /* no ASR model loaded */                 \
    X(VV_ERR_NO_VOICE,           -13) /* the 0.5B was given no voice */         \
    X(VV_ERR_NO_REF_AUDIO,       -14) /* the 1.5B was given no reference WAV */ \
    X(VV_ERR_WRONG_VARIANT,      -15) /* the model is not of the needed kind */ \
    X(VV_ERR_TOKENIZER_MISSING,  -16) /* the model has no tokenizer loaded */   \
    X(VV_ERR_NO_TOKENS,          -17) /* the text tokenized to nothing */       \
    X(VV_ERR_TOKEN_OUT_OF_RANGE, -18) /* a token id outside the vocabulary */   \
    X(VV_ERR_EMBED_ROW,          -19) /* a token's embedding row unreadable */  \
    X(VV_ERR_STREAM_UNSUPPORTED, -20) /* streaming asked of the 1.5B */         \
    X(VV_ERR_CANCELLED,          -21) /* the cancel callback stopped it; no audio written */ \
    X(VV_ERR_EMBED_DTYPE,        -22) /* the embedding table's type unsupported */ \
    X(VV_ERR_CONTEXT_FULL,       -23) /* the prompt fills the model's positions */ \
    X(VV_ERR_KV_ALLOC,           -24) /* the K/V cache could not be allocated */ \
    X(VV_ERR_GRAPH_ALLOC,        -25) /* a compute graph's buffer not allocated */ \
    X(VV_ERR_LM_PROMPT,          -26) /* the language model failed on the prompt */ \
    X(VV_ERR_TLM_PROMPT,         -27) /* the 0.5B's TTS-LM failed on the text */ \
    X(VV_ERR_LM_STEP,            -28) /* a generation step of the LM failed */  \
    X(VV_ERR_NEG_PREFILL,        -29) /* the 1.5B's negative branch prefill failed */ \
    X(VV_ERR_NEG_STEP,           -30) /* a negative (CFG) branch step failed */ \
    X(VV_ERR_LM_HEAD,            -31) /* the LM head gave no logits */          \
    X(VV_ERR_EOS_CLASSIFIER,     -32) /* the 0.5B's end-of-speech classifier failed */ \
    X(VV_ERR_SOLVER,             -33) /* the diffusion solver failed */         \
    X(VV_ERR_SPEECH_FEEDBACK,    -34) /* the 1.5B's decode and re-encode of a frame failed */ \
    X(VV_ERR_CONNECTOR,          -35) /* a speech connector gave the wrong size */ \
    X(VV_ERR_DECODER,            -36) /* the acoustic decoder failed */         \
    X(VV_ERR_ACOUSTIC_ENCODER,   -37) /* the acoustic encoder failed */         \
    X(VV_ERR_SEMANTIC_ENCODER,   -38) /* the semantic encoder failed */         \
    X(VV_ERR_ENCODER_MISMATCH,   -39) /* the two encoders' frame counts differ */ \
    X(VV_ERR_PAD_COUNT,          -40) /* the prompt's pad tokens differ from the frames */ \
    X(VV_ERR_WAV_WRITE,          -41) /* a WAV file could not be written */     \
    X(VV_ERR_RESAMPLE,           -42) /* resampling failed */

typedef enum {
#define VV_STATUS_ENUM(name, value) name = value,
    VV_STATUS_LIST(VV_STATUS_ENUM)
#undef VV_STATUS_ENUM
} vv_status;

/* ---------- logging ---------- */
typedef enum {
    VV_LOG_ERROR = 0,
    VV_LOG_WARN  = 1,
    VV_LOG_INFO  = 2,
    VV_LOG_DEBUG = 3
} vv_log_level;

typedef void (*vv_log_cb)(vv_log_level lvl, const char* msg, void* user_data);

VV_API void        vv_set_log_callback(vv_log_cb cb, void* user_data);
VV_API const char* vv_version(void);

/* ---------- audio buffer ---------- */
typedef struct {
    float*  samples;
    size_t  n_samples;
    int     sample_rate;
    int     channels;
} vv_audio;

VV_API void vv_audio_free(vv_audio* a);

VV_API int vv_load_wav(const char* path, vv_audio* out);
VV_API int vv_save_wav(const char* path, const vv_audio* in);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* VIBEVOICE_H */
