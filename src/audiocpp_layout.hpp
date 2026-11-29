#ifndef VIBEVOICE_AUDIOCPP_LAYOUT_HPP
#define VIBEVOICE_AUDIOCPP_LAYOUT_HPP

// Reading a VibeVoice GGUF written by audio.cpp (general.architecture
// "audiocpp": Hugging Face tensor names, some stored as `_audiocpp.<index>`
// with the real name in audiocpp.tensor_names, and the model's config.json
// embedded as audiocpp.embedded_files.*). It is translated into the layout
// our own files have: the short tensor names and the vibevoice.* settings,
// by the rules of the converter this repo used to ship
// (scripts/convert_vibevoice_to_gguf.py, removed; in git history). The
// gguf's keys are read through ModelLoader, which keeps the result.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vv {

class ModelLoader;

struct ForeignLayout {
    // Per gguf tensor index: our name, or "" for a tensor no rule maps.
    std::vector<std::string> names;
    // vibevoice.* settings read from the embedded config.json.
    std::unordered_map<std::string, int32_t>              i32;
    std::unordered_map<std::string, float>                f32;
    std::unordered_map<std::string, std::string>          str;
    std::unordered_map<std::string, std::vector<int32_t>> i32_arr;
    // (alias, existing name): a second name for a tensor already loaded
    // (1.5B's lm_head tied to the token embedding).
    std::vector<std::pair<std::string, std::string>> aliases;
};

enum class LayoutKind { Native, AudioCpp, Error };

// Native: not an audio.cpp file, `out` untouched. AudioCpp: `out` filled.
// Error: an audio.cpp file this reader cannot translate (logged).
LayoutKind read_audiocpp_layout(const ModelLoader& kv, ForeignLayout* out);

// Our name for one Hugging Face tensor name, or "" when no rule matches.
std::string audiocpp_tensor_name(const std::string& hf);

}  // namespace vv

#endif  // VIBEVOICE_AUDIOCPP_LAYOUT_HPP
