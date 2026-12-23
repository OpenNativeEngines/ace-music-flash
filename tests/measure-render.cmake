cmake_minimum_required(VERSION 3.25)

set(selection)
if(LANGUAGE_MODEL)
    set(selection --language-model "${LANGUAGE_MODEL}")
else()
    set(LANGUAGE_MODEL lm)
endif()
set(request "gpu-request-${LANGUAGE_MODEL}.json")
file(WRITE "${request}" [=[{"caption":"Hi!","duration_seconds":0.08,"seed":5,"steps":1}]=])
execute_process(COMMAND "${TOOL}" --draft --device "${DEVICE}" --request "${request}" ${selection}
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE diagnostics)
file(REMOVE "${request}")
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Measurement failed: ${status} ${output} ${diagnostics}")
endif()

foreach(key status workload language_model device adapter renders sample_frames render_seconds seed steps music_tokens)
    string(JSON ${key} GET "${output}" ${key})
endforeach()
if(NOT status STREQUAL "draft" OR NOT workload STREQUAL "synthetic" OR NOT device STREQUAL DEVICE
        OR NOT language_model STREQUAL LANGUAGE_MODEL
        OR renders LESS 1 OR NOT sample_frames EQUAL 3840 OR NOT render_seconds GREATER 0
        OR NOT seed EQUAL 5 OR NOT steps EQUAL 1 OR NOT music_tokens EQUAL 2)
    message(FATAL_ERROR "Unexpected Flash render: ${output}")
endif()

if(DEVICE STREQUAL "CPU" OR adapter MATCHES "llvmpipe")
    string(JSON available GET "${output}" gpu_usage available)
    string(JSON reason GET "${output}" gpu_usage reason)
    string(JSON samples GET "${output}" gpu_usage samples)
    if(available OR NOT reason STREQUAL "software_adapter" OR NOT samples EQUAL 0 OR NOT renders EQUAL 1
            OR output MATCHES "mean_percent|max_percent" OR NOT diagnostics MATCHES "GPU usage unavailable")
        message(FATAL_ERROR "Software execution was mistaken for a GPU measurement: ${output}")
    endif()
elseif(WIN32)
    string(JSON available GET "${output}" gpu_usage available)
    if(available AND (render_seconds LESS 6 OR NOT diagnostics MATCHES "busiest engine"))
        message(FATAL_ERROR "Expected a sustained sample and human summary: ${output}")
    endif()
endif()

execute_process(COMMAND "${TOOL}" --draft --device "${DEVICE}" --request "${CMAKE_CURRENT_LIST_DIR}/../examples/replay.json"
    OUTPUT_VARIABLE replay COMMAND_ERROR_IS_FATAL ANY)
string(JSON mode GET "${replay}" mode)
string(JSON frames GET "${replay}" sample_frames)
if(NOT mode STREQUAL "replay" OR NOT frames EQUAL 7680)
    message(FATAL_ERROR "Unexpected synthetic replay: ${replay}")
endif()
