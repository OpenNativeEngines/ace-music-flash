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
if(NOT engine STREQUAL "ace-music-flash" OR NOT api STREQUAL "draft" OR NOT draft
        OR NOT rate EQUAL 48000 OR NOT channels EQUAL 2)
    message(FATAL_ERROR "Incorrect Flash contract: ${output}")
endif()
