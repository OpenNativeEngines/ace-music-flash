# ACE Music v1 Flash · Open Native Engines

**Draft** · Independent C++ engine for [ACE Music](https://acemusic.ai) on Windows x64 with Vulkan.
One request produces one stereo WAV of up to 30.72 seconds. No Python runtime, prebuilt ACE
worker, background service or network connection is needed at inference time.

**Validation so far** covers reduced synthetic networks in CI on Windows and Linux, plus local
runs with the released checkpoint on an Apple M5 Pro through MoltenVK. Given the same music
tokens, the latents of two songs differed from an independent MLX implementation by about 1%.
The language model was compared separately with given tokens. Latency, VRAM use and
compatibility with Radeon and GeForce are unverified. This is an engineering preview. There is
no signed binary release.

## Build

In an x64 Visual Studio 2022 developer prompt, with CMake 3.25+, Ninja, Git and the Vulkan SDK
(CI uses 1.4.357.0), run the following commands. Configuration downloads two source archives
and checks their SHA-256 digests.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
cmake --install build --prefix out --component one
$engine = ".\out\one-ace-flash.exe"
& $engine describe
& $engine check --device Vulkan0
```

On macOS, install MoltenVK, the Vulkan loader and headers, SPIR-V headers and shaderc, then
run the same CMake commands. The binary needs MoltenVK and the loader at run time. CI does not
cover macOS.

`describe` reports the proposed [ONE](https://github.com/OpenNativeEngines/spec) contract
without loading a driver or reading a checkpoint. Plain `check` runs a known matrix product on
the selected adapter. Use `check --request examples/piano.json` for static validation without
a driver or checkpoint. Add `--device Vulkan0` to probe the adapter, or `--model DIR` to
verify the checkpoint, formatted token counts and device together. Generation requires a Vulkan device. The scheduler can assign individual
operators to the CPU, and the final inverse STFT runs on the CPU.

## Measure GPU usage on Windows (Draft)

From the source tree after the build above, run a synthetic Flash generation without a checkpoint.

```powershell
.\build\tests\measure-gpu.exe --draft --device Vulkan0 --request examples/piano.json
```

The [measurement guide](docs/gpu-usage.md) explains the Windows counters, timing and JSON report.
The tool measures this process's busiest engine on the selected adapter. It reports missing
telemetry explicitly. A physical GPU measurement is still pending.

## Generate locally

Use a local copy of the [supported checkpoint revision](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04)
only under the [applicable model terms](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
Keep the original file layout. The engine verifies file sizes and digests before inference.
It never downloads weights or writes a converted checkpoint. See the [request guide](docs/requests.md)
for required files, defaults, replay mode and error codes. To use a smaller official language model,
add `"language_model_quantization": "8-bit"` or `"4-bit"` to the request. The legacy
`--language-model` flag remains available when this field is absent.

```powershell
$model = "D:\models\ACE-Music-V1-Flash"
& $engine check --model $model --request examples/piano.json
& $engine generate_audio --draft --model $model --request examples/piano.json --output piano.wav
```

The example supplies a music plan. The native looped language model creates music tokens.
Two text encoders and the diffusion transformer turn them into latents. The decoder writes
48 kHz stereo float audio. Automatic planning, ABC scores and long tracks are outside this draft.

## Tests

Windows CI builds with MSVC, checks runtime dependencies and runs `describe` and `check`
on the installed executable. It temporarily registers Mesa lavapipe on the hosted runner.
On both Windows and Linux, CI runs the regular and software Vulkan tests separately
and fails if either group is empty.

Library tests use synthetic safetensors, tokenizers and configuration files to verify WAV
export for the ten-second piano example and a full 768-frame replay with known latent values.
No credentials or model downloads are needed. For local tests without a Vulkan SDK, configure with
`-DONE_TEST_CPU_ONLY=ON`. That build disables device inference in the CLI.

## Licensing

The engine source is [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream credits.
The source license does not grant model rights. No checkpoints, model configurations
or prebuilt workers are distributed here.
