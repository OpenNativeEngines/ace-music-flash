# ACE Music v1 Flash · Open Native Engines

**Draft** · Independent native C++ engine for [ACE Music](https://acemusic.ai) on Windows x64 with Vulkan.

The first milestone is a single 30.72-second window. A synthetic test loads a reduced
Flash network from safetensors, runs both text encoders, predicts 768 latent frames
and decodes 48 kHz stereo. The CLI exposes the proposed
[ONE](https://github.com/OpenNativeEngines/spec) contract and checks a Vulkan matrix product.
Model inference in the CLI and hardware validation on Radeon and GeForce are pending.

## Build and check

Use an x64 Visual Studio 2022 developer prompt with CMake 3.25+, Ninja, Git and the Vulkan SDK
(CI uses 1.4.357.0). Configuration downloads two source archives and checks their SHA-256 digests.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
.\build\one-ace-flash.exe describe
.\build\one-ace-flash.exe check --device Vulkan0
```

`describe` needs no model or driver. `check` requires a working Vulkan adapter and returns
exit code 3 when unavailable. The test-only configuration `-DONE_TEST_CPU_ONLY=ON` leaves
the production CLI's Vulkan operations disabled.

## Licensing

Source code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream credits.
[Model terms](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
apply separately. No checkpoints, model configurations or prebuilt workers are distributed here.
