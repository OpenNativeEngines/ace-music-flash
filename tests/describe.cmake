cmake_minimum_required(VERSION 3.25)

execute_process(COMMAND "${CLI}" describe
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE diagnostics)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "describe must work without drivers or models: ${status} ${diagnostics}")
endif()

string(JSON engine GET "${output}" engine)
string(JSON api GET "${output}" operations generate_audio status)
string(JSON draft GET "${output}" operations generate_audio opt_in)
string(JSON rate GET "${output}" operations generate_audio output sample_rate_hz)
string(JSON channels GET "${output}" operations generate_audio output channels)
string(JSON mode GET "${output}" operations generate_audio defaults mode)
string(JSON frames GET "${output}" operations generate_audio limits max_frames)
string(JSON flag GET "${output}" operations generate_audio opt_in_flag)
string(JSON max_steps GET "${output}" operations generate_audio limits max_steps)
string(JSON language GET "${output}" operations generate_audio language_models)
string(JSON ready GET "${output}" vulkan_compiled)
if(NOT engine STREQUAL "ace-music-flash" OR NOT api STREQUAL "draft" OR NOT draft
        OR NOT mode STREQUAL "text" OR NOT frames EQUAL 768
        OR NOT flag STREQUAL "--draft" OR NOT max_steps EQUAL 64
        OR NOT language MATCHES "\"lm\".*\"lm-int8\".*\"lm-int4\""
        OR NOT rate EQUAL 48000 OR NOT channels EQUAL 2)
    message(FATAL_ERROR "Incorrect Flash contract: ${output}")
endif()
if((TEST_CPU_ONLY AND ready) OR (NOT TEST_CPU_ONLY AND NOT ready))
    message(FATAL_ERROR "Vulkan build status does not match the binary")
endif()

foreach(scope device model request)
    string(JSON status GET "${output}" checks ${scope})
    if(NOT status STREQUAL "draft")
        message(FATAL_ERROR "Missing draft check: ${scope}")
    endif()
endforeach()
string(JSON device GET "${output}" default_device)
string(JSON options GET "${output}" operations generate_audio options)
string(JSON count LENGTH "${options}")
string(JSON lm GET "${options}" language_model_quantization)
string(JSON default TYPE "${lm}" default)
string(JSON status GET "${lm}" status)
string(JSON values GET "${lm}" values)
if(NOT device STREQUAL "Vulkan0" OR NOT count EQUAL 1 OR NOT default STREQUAL "NULL"
        OR NOT status STREQUAL "draft" OR NOT values MATCHES "8-bit.*4-bit")
    message(FATAL_ERROR "Wrong draft options: ${output}")
endif()
