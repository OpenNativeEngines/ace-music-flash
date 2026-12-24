cmake_minimum_required(VERSION 3.25)
project(one_ace_flash VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
option(ONE_TEST_CPU_ONLY "Build graph tests without the Vulkan SDK. Disables inference in the CLI." OFF)
if(ONE_TEST_CPU_ONLY AND NOT BUILD_TESTING)
    message(FATAL_ERROR "CPU-only builds are for tests only")
endif()
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
    # ggml throws through its C interface. CMake's default /EHsc assumes that C functions never throw.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/EHc->)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()

include(cmake/inference.cmake)

add_library(one-flash STATIC
    src/describe.cpp src/device.cpp src/tensors.cpp src/model.cpp src/request.cpp src/request_file.cpp src/output.cpp
    src/weights.cpp src/tower.cpp src/denoise.cpp src/decode.cpp src/kernels.cpp src/generate.cpp
    src/vocabulary.cpp src/language.cpp src/language_weights.cpp src/packed_matrix.cpp src/music.cpp src/condition.cpp)
target_compile_features(one-flash PUBLIC cxx_std_20)
target_include_directories(one-flash PUBLIC include)
target_include_directories(one-flash SYSTEM PRIVATE "${ace_SOURCE_DIR}/src/cpp/src"
    "${llama_SOURCE_DIR}/vendor" "${llama_SOURCE_DIR}/ggml/src")
target_link_libraries(one-flash PRIVATE llama ggml one-hash)
if(WIN32)
    target_link_libraries(one-flash PRIVATE psapi)
endif()
if(ONE_TEST_CPU_ONLY)
    target_compile_definitions(one-flash PRIVATE ONE_TEST_CPU_ONLY)
endif()

add_executable(one-ace-flash src/main.cpp)
target_link_libraries(one-ace-flash PRIVATE one-flash)
target_include_directories(one-ace-flash SYSTEM PRIVATE "${llama_SOURCE_DIR}/vendor"
    "${llama_SOURCE_DIR}/include" "${llama_SOURCE_DIR}/ggml/include")
if(MSVC AND NOT ONE_TEST_CPU_ONLY)
    target_link_libraries(one-flash PUBLIC delayimp)
    target_link_options(one-flash PUBLIC /DELAYLOAD:vulkan-1.dll)
endif()

if(NOT ONE_TEST_CPU_ONLY)
    install(TARGETS one-ace-flash RUNTIME DESTINATION . COMPONENT one)
    install(FILES LICENSE NOTICE README.md DESTINATION . COMPONENT one)
    install(DIRECTORY licenses docs examples DESTINATION . COMPONENT one)
endif()

if(BUILD_TESTING)
    option(ONE_REQUIRE_VULKAN "Require a working compute device in integration tests" OFF)
    add_subdirectory(tests)
    add_test(NAME cli COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:one-ace-flash>
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake")
    add_test(NAME check COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:one-ace-flash>
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check.cmake")
    if(ONE_REQUIRE_VULKAN)
        add_test(NAME check-vulkan COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:one-ace-flash>
            -DREQUIRE_VULKAN=ON -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check.cmake")
    endif()
    add_test(NAME describe COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:one-ace-flash>
        -DTEST_CPU_ONLY=${ONE_TEST_CPU_ONLY} -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/describe.cmake")
endif()
