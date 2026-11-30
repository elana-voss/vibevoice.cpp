# The layer rule: each library is named only in the module that wraps it.
# ctest runs it as test_layers (tests/CMakeLists.txt); it fails naming each
# file and line that breaks a rule. Run by hand from the repo root:
#   cmake -DROOT=. -P tests/layers.cmake
# Scanned: src/, include/, examples/ (tests build their fixtures freely).
# ggml is named throughout src/ by design (see the ggml rule below).
# A -P script inherits no policies: the project's minimum sets them here, so
# if(IN_LIST) (CMP0057) works under CMake 3.x as under 4.x.

cmake_minimum_required(VERSION 3.18)
if(NOT ROOT)
    message(FATAL_ERROR "layers.cmake: -DROOT=<repo> not given")
endif()
# A relative ROOT is taken from the current folder (file(RELATIVE_PATH) needs
# a full path).
get_filename_component(ROOT "${ROOT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
file(GLOB_RECURSE files
     "${ROOT}/src/*.[ch]" "${ROOT}/src/*.[ch]pp"
     "${ROOT}/include/*.[ch]" "${ROOT}/include/*.[ch]pp"
     "${ROOT}/examples/*.[ch]" "${ROOT}/examples/*.[ch]pp")
if(NOT files)
    message(FATAL_ERROR "layers.cmake: no sources under ${ROOT}")
endif()
set(breaches 0)

# only(<what> <regex> <allowed file>...): a line matching <regex> only there.
function(only what regex)
    foreach(f IN LISTS files)
        file(RELATIVE_PATH rel "${ROOT}" "${f}")
        if(rel IN_LIST ARGN)
            continue()
        endif()
        file(STRINGS "${f}" hits REGEX "${regex}")
        foreach(h IN LISTS hits)
            message(STATUS "breach: ${what} outside ${ARGN}: ${rel}: ${h}")
            math(EXPR breaches "${breaches} + 1")
        endforeach()
    endforeach()
    set(breaches ${breaches} PARENT_SCOPE)
endfunction()

only(nlohmann "nlohmann" src/audiocpp_layout.cpp)
only(soxr "soxr\\.h|soxr_[a-z]" src/audio_io.cpp)
only(dr_wav "dr_wav|drwav" src/audio_io.cpp)
# gguf's API and types, not a name like gguf_path. The quantizer writes gguf
# files, which the loader does not; it is the other gguf module.
only(gguf_ "gguf\\.h|(^|[^A-Za-z0-9_])gguf_(init|free|get|set|find|add|write|remove|context|type|kv|buf)"
     src/model_loader.cpp src/model_loader.hpp examples/quantize/main.cpp)
# ggml is the exception: it is the graph language every model file speaks, so
# its ops stand throughout src/. What it says about the machine does not: the
# backend's name and the limits that follow from it stay in the backend module.
only(ggml_backend_name "ggml_backend_name" src/backend.cpp)

if(breaches GREATER 0)
    message(FATAL_ERROR "layers.cmake: ${breaches} line(s) break the layer rule")
endif()
message(STATUS "layers.cmake: ${ROOT} holds the layer rule")
