# Draft request guide

All requests use UTF-8 JSON. Send a local file with `--request`. The process writes one JSON
report to stdout and diagnostic messages to stderr. Use a new path for each output.
Unknown fields and duplicate keys are errors. CRLF and CR are normalized to LF.
The flag `--draft` opts into an experimental API. It does not accept a model license.

## Check before generating

Use the same request file (up to 4 MiB) for checking and generation. Checks need no
`--draft` flag and never run inference or write output. Only generation requires opt-in.

| Arguments after `check` | `request_check` | `available` | `device` | `model_verified` |
| --- | --- | --- | --- | --- |
| None or just `--device NAME` | `unchecked` | true | Probed name | false |
| `--model DIR` | `unchecked` | true | Probed name | true |
| `--request FILE` | `static` | null | null | false |
| `--request FILE --device NAME` | `static` | true | Probed name | false |
| `--request FILE --model DIR` | `verified` | true | Probed name | true |

Model checks accept an explicit device. Static checks skip checkpoint and tokenizer access.
An explicit `--mode` must agree with the request. A verified text request fits both text
encoders and the 24,576-token limit for the formatted language prompt plus music frames.

## Local files

Point `--model` to the root of the pinned checkpoint. Keep the following files from
revision `24af681c6be59f85cca8213a898de2e0b854ea04`.

| Directory | Files | Needed for |
| --- | --- | --- |
| `decoder/` | `config.json`, `weights.safetensors` | Both modes |
| `dit/` | `config.json`, `weights.safetensors` | Both modes |
| `dit/tokenizer/` | `tokenizer.json` | Text |
| `lm/`, `lm-int8/` or `lm-int4/` | `config.json`, `model.safetensors`, `tokenizer.json` | Text |
| `loop/` in the same folder | `config.json`, `weights.safetensors` | Text |

### Language model

For text requests, omit `language_model_quantization` for `lm`, or set it to `"8-bit"`
for `lm-int8` or `"4-bit"` for `lm-int4`. The draft declaration in
`operations.generate_audio.options` uses a null default to indicate no override.
An explicit JSON null is invalid. The legacy `--language-model` flag selects a folder
when the field is absent. Supplying both is an error even when the selections agree.
These rules also apply to `measure-gpu`. Only the selected folder is required.
The engine never falls back to another folder.

Valid `dit_precision` and `low_vram` selections (including `false`) and language model
quantization in replay return `unsupported_option`. Malformed values return `invalid_request`.
Replay mode validates `--language-model` but does not load a language model or include
`language_model` in the report.

| Value | Stored matrices | Size of `model.safetensors` |
| --- | --- | --- |
| `lm` (default) | BF16 | 3.90 GB |
| `lm-int8` | Symmetric 8-bit integers in groups of 32 | 2.61 GB |
| `lm-int4` | Asymmetric 4-bit integers in groups of 32 | 1.95 GB |

The quantized matrices stay quantized in device memory, as `Q8_0` or `Q4_1` blocks. Their integers
are not changed. ggml stores the group scales and minimums in FP16. All scales of the released files
fit exactly, apart from 896 groups whose weights are below 1e-37. A group whose scale is below 1e-30
becomes zero. Any other scale that FP16 cannot store exactly is an error. In `lm-int4`,
2% of the minimums are rounded, by less than 0.007 quantization steps. The embedding, the loop projection
and all vectors are the same in every folder. The audio models exist only in full size.

`check --model DIR` verifies text mode. Add `--mode replay` to check only the audio files.
Use `--device Vulkan1` to select another adapter. The default is `Vulkan0`. A successful
probe confirms a small compute dispatch. It does not predict whether the full model fits.

## Text

[Minimal example](../examples/piano.json). The engine supplies the plan directly, without
a generated score. It uses the two separate tokenizer files. Overlong requests fail explicitly.

| Field | Meaning | Default |
| --- | --- | --- |
| `mode` | `text` or `replay` | `text` |
| `caption` | Music description | Required in text mode |
| `lyrics` | Song lyrics, with optional line breaks | Instrumental |
| `language` | Lowercase two-letter language code, required with lyrics | `zxx` for instrumental |
| `duration_seconds` | 0.04 to 30.72, in steps of 0.04 | 30 |
| `bpm` | Integer from 1 to 300 | 120 |
| `keyscale` | Musical key, e.g. `D minor` | `C major` |
| `timesignature` | Meter numerator from 1 to 16 | 4 |

Caption and lyrics together must fit 4,000 UTF-8 bytes. The two encoded conditions are
limited to 512 and 2,048 tokens respectively. The model samples only music IDs for the
requested window. It uses temperature 1, top-k 100, top-p 0.95 and a repetition penalty
of 1.2 over the last 50 tokens. The language model uses the request seed plus one.

The looped language model visits the shared eight layers twice by default. ONE creates
the initial state with the Flash Threefry noise function, seed 42, divided by the square
root of the hidden width. The upstream Python converter uses a NumPy fallback for this
checkpoint. The initial states can differ. BF16 matrices are converted to FP16, several small
tensors to FP32. An equal seed alone cannot establish parity with another implementation.

## Replay

[Small shape example](../examples/replay.json). Use this mode to compare a captured
window against another implementation. Provide real reference IDs for a meaningful comparison.

```powershell
& $engine generate_audio --draft --model $model --request examples/replay.json --output replay.wav --latents replay.f32le
```

| Field | Meaning |
| --- | --- |
| `music_tokens` | 1–768 raw music IDs from 0 to 32767, one per 40 ms |
| `prompt_ids` | 1–512 token IDs from the DiT tokenizer, from 0 to 248319 |
| `lyric_ids` | 1–2048 IDs from the same DiT tokenizer |
| `noise` | Optional flat array of 128 finite floats per music ID. Replaces seeded initial noise |

Both modes accept `seed` (0–4294967295, default 0), `steps` (1–64, default 16) and
`sampler` (`midpoint` by default, also `euler` or `ab3`).

## Vulkan precision

Every command computes sums in FP32 and leaves cooperative matrices unused. ggml-vulkan clamps
FP16 sums to ±65504 without an error, and the released lyric encoder exceeds that range. Integer
products are disabled too, because they round the inputs of quantized matrices to 8 bits. To
measure the faster path, set the environment variable `ONE_FLASH_FAST_VULKAN` to any value.
Do not use it for songs: it is known to encode lyrics incorrectly.

## Output and errors

The generation report declares `encoding` as `f32le`. A WAV contains 1,920 interleaved stereo frames per music ID at 48,000 Hz, with 32-bit
floating-point samples. Optional `--latents` writes raw little-endian float32 rows in
`[music_tokens, 128]` order. In text mode, `language_model` names the folder used. Stage
durations are in seconds and include weight loading.

`audio_graphs` describes the final DiT backbone graph and decoder chunk. Each entry
reports allocated weight and compute buffer sizes in bytes, counts of Vulkan and CPU
nodes, and CPU operations grouped by type. Counts exclude views, reshapes, language model
execution, text encoding and the host inverse STFT. Measure peak VRAM separately with
a GPU profiler. Windows also reports the peak process working set in bytes when available.
Graph counts and buffer sizes cannot establish GPU utilization. Use the optional
[Windows measurement tool](gpu-usage.md) to sample GPU engine activity during rendering.

Failures set `available` to false. Read `error.code` and `error.field` (null for a general
failure), and show `error.message` and `error.hint` for recovery. Request validation precedes
output checks, checkpoint verification, token limits and the device probe, in that order.

| Exit code | Error code | Action |
| --- | --- | --- |
| 0 | Success | Read the JSON result |
| 2 | `draft_required`, `invalid_request` | Opt into the draft and correct the indicated field or option |
| 2 | `unsupported_operation`, `unsupported_option` | Choose a supported operation or selection from `describe` |
| 3 | `device_unavailable` | Check the Vulkan driver and adapter index |
| 4 | `model_missing` | Supply the missing directory or file |
| 4 | `model_invalid` | Verify the root folder, revision and complete original files |
| 5 | `output_failed` | Choose fresh writable paths or inspect non-finite output |
| 6 | `inference_failed` | Inspect diagnostics and device resources |

A fatal error in a native dependency can also terminate the process before JSON is available.
