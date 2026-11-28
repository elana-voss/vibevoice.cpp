// The 1.5B script lines follow Microsoft's processor (no model needed): a
// text file's line breaks never reach the prompt, each speaker line is
// " Speaker N: <trimmed text>\n", ids start at 0.

#include "vibevoice_tts_internal.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
static void expect(const char* what, const std::string& got, const std::string& want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: [%s], want [%s]\n", what, got.c_str(), want.c_str());
        ++fails;
    }
}

int main() {
    using vv::script_lines_15b;
    expect("untagged, CRLF wrapped",
           script_lines_15b("Dr. Okonkwo met\r\nhim at 10:45 a.m.\r\n"),
           " Speaker 0: Dr. Okonkwo met him at 10:45 a.m.\n");
    expect("tagged, ids from 1",
           script_lines_15b("Speaker 1:  Hello.\r\nSpeaker 2:Hi.\n"),
           " Speaker 0: Hello.\n Speaker 1: Hi.\n");
    expect("tagged, leading space and a continuation",
           script_lines_15b(" Speaker 0: One\ntwo.\n Speaker 1: Three."),
           " Speaker 0: One two.\n Speaker 1: Three.\n");
    if (fails) return 1;
    std::printf("script lines ok\n");
    return 0;
}
