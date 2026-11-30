# Unit / integration tests. Each test_*.cpp becomes an executable + ctest entry.
# Large or weight-dependent tests are gated by VIBEVOICE_TEST_LARGE; a model
# test whose files or Whisper are missing skips by name (exit 77, test_util.hpp).

set(VV_FIXTURES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/fixtures)

function(vv_add_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE vibevoice)
    target_include_directories(${name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../third_party
    )
    target_compile_definitions(${name} PRIVATE
        VV_FIXTURES_DIR="${VV_FIXTURES_DIR}"
    )
    add_test(NAME ${name} COMMAND ${name})
    if(WIN32)
        # Windows has no rpath: the tests find ggml's DLLs in build/bin by PATH
        # (ENVIRONMENT_MODIFICATION needs CMake 3.22; older ones ignore it).
        set_tests_properties(${name} PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CMAKE_BINARY_DIR}/bin")
    endif()
endfunction()

# Tests are added by later milestones; a placeholder smoke test
# proves the test machinery is wired up.
vv_add_test(test_smoke)
vv_add_test(test_status_codes)
vv_add_test(test_audio_io)
vv_add_test(test_frame_limit)
vv_add_test(test_timesteps)
vv_add_test(test_tensor_row)
vv_add_test(test_alloc_failure)
vv_add_test(test_script_15b)
vv_add_test(test_tokenizer)
vv_add_test(test_sconvt_streaming)
vv_add_test(test_load_realtime)
vv_add_test(test_load_15b)
vv_add_test(test_load_audiocpp)
vv_add_test(test_audiocpp_layout)
vv_add_test(test_load_variant)
# The layer rule (layers.cmake): each library named only in its wrapper.
add_test(NAME test_layers COMMAND ${CMAKE_COMMAND}
         -DROOT=${CMAKE_CURRENT_SOURCE_DIR}/.. -P ${CMAKE_CURRENT_SOURCE_DIR}/layers.cmake)
# The same, run by hand from the repo root with a relative ROOT.
add_test(NAME test_layers_relative COMMAND ${CMAKE_COMMAND}
         -DROOT=. -P tests/layers.cmake
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
# A comment naming "the gguf header" is no breach (a regex dot once matched it).
add_test(NAME test_layers_prose COMMAND ${CMAKE_COMMAND}
         -DROOT=${VV_FIXTURES_DIR}/layers_prose -P ${CMAKE_CURRENT_SOURCE_DIR}/layers.cmake)
vv_add_test(test_e2e_tts)
# Large tests need the model gguf files, so they are gated by VIBEVOICE_TEST_LARGE. When the env vars are missing the
# test exits 77 (= ctest skip) so it stays green for everyone else.
if(VIBEVOICE_TEST_LARGE)
    vv_add_test(test_encoder_chunked_parity)
    vv_add_test(test_decoder_chunked_parity)
    vv_add_test(test_generate_stream_parity)
    vv_add_test(test_capi_stream)
    vv_add_test(test_15b_smoke)
    vv_add_test(test_15b_multispeaker)
    vv_add_test(test_voice_switch)
    vv_add_test(test_capi_cancel)
    vv_add_test(test_capi_wav_buffer)
    vv_add_test(test_15b_voice_store)
    # test_15b_multispeaker hears its render by tools/hear.py (whisper-server
    # at VIBEVOICE_WHISPER_URL); without Python 3 it skips by name.
    # (Python3_EXECUTABLE is "..-NOTFOUND", not empty, when none is found.)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        target_compile_definitions(test_15b_multispeaker PRIVATE
            VV_PYTHON="${Python3_EXECUTABLE}"
            VV_HEAR_PY="${CMAKE_CURRENT_SOURCE_DIR}/../tools/hear.py")
        # hear.py's own test: a fake whisper-server, no model.
        add_test(NAME test_hear COMMAND ${Python3_EXECUTABLE}
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_hear.py)
    endif()
    set_tests_properties(test_encoder_chunked_parity test_decoder_chunked_parity
                         test_generate_stream_parity test_capi_stream
                         test_15b_smoke test_15b_multispeaker
                         test_15b_voice_store test_voice_switch test_capi_cancel
                         test_capi_wav_buffer
                         PROPERTIES SKIP_RETURN_CODE 77)
endif()
set_tests_properties(test_tokenizer test_sconvt_streaming test_load_realtime test_load_15b
                     test_e2e_tts test_load_audiocpp test_alloc_failure
                     PROPERTIES SKIP_RETURN_CODE 77)
