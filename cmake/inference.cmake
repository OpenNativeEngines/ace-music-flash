include(FetchContent)
find_package(Git REQUIRED)

# ACE Music 0.3.3 provides the audio graphs and its matching looped Qwen patch.
FetchContent_Declare(ace
    URL https://codeload.github.com/ACE-Music/ACE-Music-V1-Flash/tar.gz/140c0cda374d6a6ee5a8cd4b4236b0d2875268b6
    URL_HASH SHA256=7565dfc710caa6075b68d80f0809b786ee863df7bacb1ffac03669f10d248f70
    PATCH_COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=<SOURCE_DIR>/..
        "${GIT_EXECUTABLE}" apply "${CMAKE_CURRENT_LIST_DIR}/ace-errors.patch")
FetchContent_MakeAvailable(ace)

set(BUILD_SHARED_LIBS OFF)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
if(ONE_TEST_CPU_ONLY)
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
endif()
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
FetchContent_Declare(llama
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/ed2153e708de813c35559102aed43b3085179c27
    URL_HASH SHA256=6f8b8d144bbbfca47c5c0e9b3b636d6b320f84b2978ba507dc275d155479ae06
    PATCH_COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=<SOURCE_DIR>/..
        "${GIT_EXECUTABLE}" apply "${ace_SOURCE_DIR}/src/cpp/llama.patch"
        "${CMAKE_CURRENT_LIST_DIR}/ggml-features.patch")
FetchContent_MakeAvailable(llama)

set(hash_dir "${llama_SOURCE_DIR}/vendor/hash")
set_source_files_properties("${hash_dir}/sha1/sha1.c" PROPERTIES LANGUAGE CXX)
add_library(one-hash STATIC "${hash_dir}/sha1/sha1.c" "${hash_dir}/sha256/sha256.c")
target_include_directories(one-hash PRIVATE "${hash_dir}")
