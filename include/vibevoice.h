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
typedef enum {
    VV_OK                  =  0,
    VV_ERR_GENERIC         = -1,
    VV_ERR_INVALID_ARG     = -2,
    VV_ERR_FILE_NOT_FOUND  = -3,
    VV_ERR_FILE_FORMAT     = -4,
    VV_ERR_OUT_OF_MEMORY   = -5,
    VV_ERR_NOT_IMPLEMENTED = -6,
    VV_ERR_TOKENIZER       = -7,
    VV_ERR_AUDIO           = -8,
    /* the caller's cancel callback asked to stop; no audio written */
    VV_ERR_CANCELLED       = -21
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
