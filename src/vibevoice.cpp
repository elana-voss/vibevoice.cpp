// include/vibevoice.h: the free of an audio buffer;
// synthesis and transcription go through include/vibevoice_capi.h.

#include "common.hpp"
#include "vibevoice.h"

#include <cstdlib>
#include <cstring>

extern "C" {

void vv_audio_free(vv_audio* a) {
    if (!a) return;
    if (a->samples) std::free(a->samples);
    a->samples     = nullptr;
    a->n_samples   = 0;
    a->sample_rate = 0;
    a->channels    = 0;
}

}  // extern "C"
