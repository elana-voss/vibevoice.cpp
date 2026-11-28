// The speech length limit follows each model's own rule (no model needed):
//   realtime-0.5b: max_position_embeddings - prompt (Microsoft's
//     modeling_vibevoice_streaming_inference.py, generate());
//   1.5b: min(max_position_embeddings - prompt, 2.0 x prompt) (Microsoft's
//     modeling_vibevoice_inference.py, generate(), max_length_times 2).
// A frame count asked for overrides it, never past the model's positions.

#include "vibevoice_tts.hpp"

#include <cstdio>

static int fails = 0;
static void expect(const char* what, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: %d, want %d\n", what, got, want);
        ++fails;
    }
}

int main() {
    using vv::speech_frame_limit;
    expect("0.5b rule",          speech_frame_limit("realtime-0.5b", 8192, 300, 0), 7892);
    expect("1.5b short prompt",  speech_frame_limit("1.5b", 65536, 500, 0), 1000);
    expect("1.5b long prompt",   speech_frame_limit("1.5b", 65536, 30000, 0), 35536);
    expect("override",           speech_frame_limit("1.5b", 65536, 500, 1500), 1500);
    expect("override capped",    speech_frame_limit("realtime-0.5b", 8192, 300, 9000), 7892);
    expect("prompt fills model", speech_frame_limit("realtime-0.5b", 8192, 8192, 0), 0);
    if (fails) return 1;
    std::printf("frame limit ok\n");
    return 0;
}
