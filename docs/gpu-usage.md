# Windows GPU usage (Draft)

Use the [Windows x64 build](../README.md#build) with testing enabled (the default) and a
Vulkan driver with WDDM GPU counters. Run from a writable source tree. The diagnostic
executable lives in the build tree. The installed engine runs independently of PDH.

```powershell
$tool = ".\build\tests\measure-gpu.exe"
$result = & $tool --draft --device Vulkan0 --request examples/piano.json
if ($LASTEXITCODE) { throw $result }
$run = $result | ConvertFrom-Json
$run.gpu_usage
```

This runs the native Flash render path with small synthetic models. The piano request
uses seed 42, 250 music tokens and 16 midpoint steps. The ten seconds of audio describe
the output length. The measurement window depends on how long rendering takes.
Once the counters are ready, the tool repeats whole synthetic renders for at least six
seconds. It finishes a single render if setup fails or the adapter is ineligible.

For [synthetic replay](../examples/replay.json), the mini model accepts `prompt_ids`
from 0 to 259 and `lyric_ids` from 0 to 258. It reserves lyric ID 259 for an error
test. Out-of-range IDs return `invalid_request` (exit 2) before rendering. Use `--model`
for the full [replay ID ranges](requests.md#replay).

To measure **one** generation with an authorized local checkpoint, add
`--model D:\models\ACE-Music-V1-Flash`. The usual [model and request checks](requests.md)
apply. A failed model check stops the run. `--language-model lm-int8` or `lm-int4` selects a
smaller [language model](requests.md#language-model), also for synthetic runs.
Replay mode validates `--language-model` but does not load a language model or include
`language_model` in the report. The tool never fetches weights. It cleans up its temporary
WAV and synthetic files on exit.

## What the percentage means

The source is `\GPU Engine(*)\Utilization Percentage` through Windows Performance Data
Helper (PDH). The tool [opens the English counter path](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhaddenglishcounterw)
and reads [formatted values for all instances](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetformattedcounterarrayw).
It takes the [LUID and single node bit](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html)
from the physical device opened by ggml. It matches the current PID, both LUID halves and
the node index in `pid_<pid>_luid_<high>_<low>_phys_<index>_eng_<id>_engtype_<type>`.
The engine ID must be numeric. The type name after `_engtype_` may be empty.
The instance layout is a Windows provider convention. The Vulkan device number and
display name alone cannot identify the counter.

For each complete interval, the value is the largest busy-time percentage Windows attributes
to **this process on this adapter** across its engines, including 3D, compute and copy.
Engines can overlap, so they are never added. The busiest one can change between intervals.
[Microsoft describes this aggregation](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)
for Task Manager, whose process column can also include other adapters. These samples
do not measure device-wide load, shader occupancy, VRAM or the fraction of model operations
running on the GPU. Synthetic results cannot predict full-checkpoint utilization.

PDH takes a [baseline](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhcollectquerydata)
after model verification or fixture setup and the device probe. Sampling then waits
[at least one second](https://learn.microsoft.com/en-us/windows/win32/perfctrs/about-performance-counters)
between reads. The window includes weight loading, CPU work and WAV export. A final partial
interval is excluded. No percentages are assigned to individual model stages.

## Reading the result

The tool writes a summary and diagnostics to stderr and one JSON object to stdout.
Exit code 0 means rendering succeeded. Check `gpu_usage.available` before using any percentage.
The outer object identifies the adapter, workload, mode, request settings, number of
renders and total `render_seconds`. In text mode, `language_model` names the folder used. The table describes the fields in `gpu_usage`.

| Field | Meaning |
| --- | --- |
| `source`, `metric`, `pid`, `adapter_type` | Counter path, aggregation, process ID and detected adapter type |
| `luid`, `physical_index` | Windows adapter identity when uniquely resolved |
| `seconds` | Time from baseline through the last complete read, including any gaps |
| `samples`, `dropped_samples` | Valid intervals and complete reads discarded due to missing or invalid values |
| `mean_percent`, `max_percent` | Arithmetic mean and maximum of valid interval values. Zero is a valid observation |
| `reason`, `last_error`, `pdh_status` | Reason if unavailable, latest problem for a partial result, Windows status when present |

With no usable samples, both percentage fields are absent. A missing or ambiguous identity
(`missing_luid`, `ambiguous_adapter`), software driver (`software_adapter`) or unsupported
device (`unsupported_adapter`) prevents sampling. `counter_unavailable` means PDH failed.
`no_matching_instance` means no instance matched the process and adapter. A matching
engine with [invalid status](https://learn.microsoft.com/en-us/windows/win32/perfctrs/checking-pdh-interface-return-values)
or a value outside 0–100 invalidates that interval (`invalid_counter`). If the render ends
before a full read (`window_too_short`), try a longer request.

CI checks synthetic counter data, Windows PDH using a process counter and the render path
on Mesa lavapipe. A hardware result requires running the command on a physical GPU.
