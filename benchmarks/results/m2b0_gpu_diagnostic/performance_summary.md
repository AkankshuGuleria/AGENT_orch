# M2B.0 independent GPU diagnostic

**Full layer offload verified on the RTX 3050 Laptop GPU.** Vulkan1 carries all 28 transformer blocks and the output layer. A 125.19 MiB input embedding buffer remains CPU-mapped. The 1.5B model comfortably fits the 4 GiB VRAM budget at both tested windows. The run does not establish that every operation executes on GPU or retrospectively verify the original evaluation process.

## Measured comparison

Medians over 15 measured requests per window, or 201 and 203 resource samples respectively, except where noted. Load and readiness each have one observation per window. Times exclude Agent_Orch compilation.

| Metric | 2048 | 4096 |
|---|---:|---:|
| Backend / PCI device | Vulkan1 RTX 3050 / 01:00.0 | Vulkan1 RTX 3050 / 01:00.0 |
| Requested / GPU / CPU layers | 99 / 29 of 29 / 0 | 99 / 29 of 29 / 0 |
| Model loading interval incl. runtime setup | 6.838 s | 1.849 s |
| Process start to healthy | 7.249 s | 2.220 s |
| GPU / CPU-mapped weights, MiB | 934.69 / 125.19 | 934.69 / 125.19 |
| GPU KV, FP16 K + V, MiB | 28 + 28 | 56 + 56 |
| GPU / host compute, MiB | 46.04 / 17.05 | 48.07 / 19.08 |
| Host output, MiB | 2.32 | 2.32 |
| Server dedicated, median / sampled peak MiB | 1119.5 / 1119.5 | 1194.6 / 1194.6 |
| Server shared across adapters, median / peak MiB | 98.4 / 98.4 | 106.4 / 106.4 |
| Whole NVIDIA board used, median / peak MiB | 1256 / 1653 | 1298 / 1308 |
| System used, median / peak GiB | 12.07 / 13.13 | 11.66 / 11.81 |
| Minimum available RAM, GiB | 2.54 | 3.86 |
| Server resident median / lifetime high-water MiB | 1530 / 1532 | 1300 / 1411 |
| System CPU / server CPU, % of machine | 17.5 / 7.34 | 10.1 / 2.57 |
| NVIDIA board busy / busiest server engine, % | 94 / 47.1 | 95 / 47.1 |
| CPU / GPU graphics / GPU memory MHz | 2100 / 1635 / 5871 | 2050 / 1575 / 5871 |
| GPU power W | 59.90 | 59.92 |
| GPU temperature median / peak °C | 76.81 / 81.28 | 82.34 / 84.50 |
| Prompt tokens/s | 3928.3 | 3885.5 |
| Generation tokens/s | 105.86 | 113.35 |
| First visible content ms | 240.7 | 242.8 |
| End-to-end s | 3.680 | 3.419 |

## Workload and timing

| Window | Prompt | Input | Generated | Cached | Prompt tok/s | Decode tok/s | First content ms | Total ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | Short | 139 | 384 | 0 | 2209 | 106.08 | 66.4 | 3680 |
| 4096 | Short | 139 | 384 | 0 | 2348 | 114.11 | 61.8 | 3419 |
| 2048 | Medium | 935 | 296 | 0 | 3928 | 107.49 | 240.7 | 2986 |
| 4096 | Medium | 935 | 296 | 0 | 3885 | 113.35 | 242.8 | 2846 |
| 2048 | Near | 1637 | 366 | 0 | 4078 | 105.56 | 404.2 | 3863 |
| 4096 | Near | 3691 | 352 | 0 | 3956 | 105.25 | 937.3 | 4272 |

Each row uses five requests after one excluded warm-up. Identical short and medium prompts allow paired comparison. Near-limit prompts extend the same synthetic task with additional notes to respect the 384-token reserve and 16-token margin. Short outputs reached the cap. Content quality was not graded. The first 2048 short and medium warm-ups took 13.604 and 7.780 seconds to first content. The cause is UNVERIFIED. Run order was 2048 then 4096 on a live laptop with varying background load and warmed caches. No causal speed or temperature advantage follows from the window comparison.

[Statistics](statistics.json) contains counts, minima, medians, nearest-rank p95 and maxima per group. With n=5 or 15 p95 equals the maximum. See [2048](diagnostic_2048.json) and [4096](diagnostic_4096.json) for prompts, outputs, timestamps, usage, warm-ups and llama.cpp prompt_per_second and predicted_per_second. Streaming with usage reporting was the sole transport change to time first nonempty content. Exact internal first-token time is UNVERIFIED. End-to-end spans HTTP submission through stream completion. Loading spans logged loading model through model loaded, including initialization and built-in warm-up. Pure disk read time is UNVERIFIED.

## Evidence and limits

- Verified from [raw log](gpu_startup.log), lines 6–11 and 174–179 for timed startups. Separate matching startups with only verbosity increased to 5 identify the GPU at 2232 and 6032, all layer assignments at 2326–2354 and 6126–6154, and actual allocations at 2779–2784, 2842–2843, 4034–4035, 6579–6584, 6642–6643 and 7834–7835. Early zero-byte sizing passes are excluded. Despite an intermediate message counting 27 repeating layers, explicit IDs 0–28 and both final totals agree. Flash Attention enabled at 2999 and 6799. Model metadata reports 1.78 B at 2302 and 6102. Intel UHD is Vulkan0. No CPU fallback launch occurred.
- [Resource samples](resource_usage.csv) combine roughly 250 ms Windows PDH GPU Process Memory and GPU Engine counters, CPU frequency, psutil CPU and RAM, and NVIDIA SMI. Per-PID dedicated usage grew 75.1 MiB as KV grew 56 MiB. Shared allocations exist, including a second adapter. Shared bytes alone cannot establish VRAM spill. Board-wide GPU activity includes other processes. The busiest single Windows engine measures a different scope. Sampling can miss brief peaks and reuse the latest NVIDIA reading. RAM remained available. Paging impact and CPU thermal state are UNVERIFIED.
- All 404 measured resource rows carried NVIDIA event mask 0x4. [Explicit reason samples](power_samples.csv) covered part of the run, with 54 of 61 showing software power capping and none showing hardware/software thermal slowdown or hardware power brake. [NVIDIA clock event definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) support a power constraint. Its exact throughput cost and longer-run thermal behavior are UNVERIFIED.
- Model, binary and tokenizer hashes matched the local manifest. Original settings come from benchmarks/run_m2b0_eval.py lines 55–65 and 1012–1020, benchmarks/m2b0_runner.py lines 211–226, 261–288 and 424–437. See [configuration](runtime_configuration.json), [hardware](hardware_report.json), [integrity](original_results_integrity.json) and [recommendations](optimization_recommendations.md). All original results were read-only. No M2B.1 implementation.

## Reproduction record

Commands from the repository root used local temporary diagnostic scripts. The recorded server argument arrays include actual ports. Verbose startup commands are embedded in the log. The auxiliary clock reason probe ran 61 times at approximately two-second intervals.

~~~powershell
.local_llm\llama_cpp\b13700\llama-server.exe --list-devices
.local_llm\llama_cpp\b13700\llama-server.exe --help
.venv\Scripts\python.exe .local_llm\gpu_probe_1225.py
nvidia-smi --query-gpu=timestamp,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown --format=csv
.venv\Scripts\python.exe .local_llm\gpu_startup_1225.py
.venv\Scripts\python.exe .local_llm\gpu_stats_1225.py
.venv\Scripts\python.exe -m pytest -q tests/test_m2b0_eval_harness.py
~~~

Nine existing harness tests passed in 33.44 seconds, including missing runner, non-loopback rejection, overflow, template mismatch, timeout, malformed response, adversarial evidence and isolation cases. No full benchmark rerun.

