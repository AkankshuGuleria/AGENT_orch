# Recommendations for review only

## Costs ranked by measured impact

1. **Repeated compilation in task resume.** The [frozen evaluation](../m2b0_eval_results.json) held-out summaries and trials (lines 300 and 520 onward) show median task-memory compilation of 3.81 s at 2K and 3.76 s at 4K. It exceeded inference in 9/10 tasks at each window. Context-only compilation exceeded inference in 10/10 at 2K and 1/10 at 4K. Ordinary handoff did so in 0/10 at either size. This is separate from synthetic inference and includes no diagnostic streaming. The small warm profile at line 139 measured 773 ms Git and 780 ms tokenizer lookup across three runs, versus 265 ms encoding and 4 ms packing. Attribution across full task-resume builds remains UNVERIFIED.
2. **Decoding dominates warm inference.** Median generation took 3.46 / 3.33 s versus prompt processing of 0.24 / 0.24 s. Near-limit 4K input pushed first content to 0.94 s. High NVIDIA activity and power capping suggest a GPU constraint. CPU versus memory bandwidth versus compute attribution remains UNVERIFIED without controlled comparisons. No evidence of a RAM capacity failure.
3. **Cold startup is a separate intermittent cost.** Process readiness reached 7.25 s and first content then took 13.60 s on the first short request. The evaluation already reuses one server per window in the primary loop (benchmarks/run_m2b0_eval.py lines 1012–1056). Additional disagreement probes have a separate lifecycle near 1121–1137. Repeated reloads per task would waste time. The exact savings from persistence across sessions are UNVERIFIED.

## Proposed priorities for M2B.1

1. Preserve the frozen comparator. Target stale and reported evidence handling first. Memory reduced critical-error trials to 3/10 at either window, but safe resumes reached only 1/10 and evidence status 2/10. Require citations tied to revision and verification state and test abstention on unknowns. Use fresh held-out tasks before making accuracy claims.
2. Instrument compilation stages per trial. Reuse immutable tokenizer instances keyed by tokenizer and template hashes. Combine compatible Git reads into a snapshot scoped to repository, worktree, revision and dirty state. Revalidate before use. Cache compiled context only with matching task, evidence versions, file hashes, policy, tokenizer and budget. Test invalidation on edits, stale facts and worktree changes.
3. Keep this 1.5B Q4_K_M Vulkan setup as the reference. Use 2K for compact handoffs, with 4K available for evidence that would otherwise be omitted. Keep 8 threads, 99 requested layers, automatic Flash Attention, F16 KV, 2048 batch, 512 micro-batch, 384 reserved output and prompt caching disabled for parity. Verify the device name on launch because Vulkan indices can vary. Retain startup and timing telemetry. Consider a persistent loopback server with an idle timeout and isolated slots between unrelated projects.

## Future experiments, all untested

The installed [b13700 help](server_help.txt) and startup evidence govern local flag support. The version-specific online page was unavailable. Upstream [build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) and [server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) provide general guidance.

- CUDA requires a separate CUDA-capable build. The installed package provides Vulkan and CPU backends. Compare identical models and prompts, alternating order and matching thermal conditions before considering a switch. No CUDA speedup is established.
- Keep all layers offloaded for this model. Partial offload via --n-gpu-layers may help larger models fit. It adds host work and potential transfer overhead. Measure before tuning --threads and --threads-batch separately for heterogeneous cores. Current utilization gives no basis to increase threads.
- Test --batch-size and --ubatch-size against prefill time and peak memory. Larger batches may trade more workspace for throughput. Flash Attention already activated automatically. Both --cache-type-k and --cache-type-v list q8_0 and q4_0. Compatibility and quality for each quantized Vulkan path remain UNVERIFIED. Even eliminating the whole current KV cache would save at most 112 MiB at 4K.
- Evaluate prompt prefix reuse only separately from frozen comparisons. The server documentation warns that batch differences can change outputs. Record cache hits and require isolation and evidence invalidation. Limit concurrent generations, monitor free RAM and dedicated memory before admission, and release idle weights under pressure. Avoid increasing power limits.

## Estimated capacity, no additional models run

Planning assumes single-request Q4-class weights at 0.55–0.70 bytes per nominal parameter, 2K–4K context, roughly 0.25–0.75 GiB extra for KV, workspaces and runtime, and a further 0.5 GiB board reserve for other applications. These are heuristic allowances. Architecture, vocabulary, tensor types, context and concurrent slots can exceed them. Observed pre-load Vulkan free memory was about 3.29 GiB. Host RAM initially available was 5.24 GiB and reached 2.54 GiB during measured work. Recheck headroom before any larger load.

| Nominal model | Approximate weights GiB | Classification | Conditions |
|---|---:|---|---|
| 0.5B | 0.26–0.33 | Full GPU likely feasible | Substantial margin with typical grouped-query attention |
| 1.5B | 1.04 measured GGUF | Full GPU likely feasible | Verified all layers on GPU at both windows, with CPU-mapped embedding |
| 3B | 1.54–1.96 | Full GPU likely feasible | Check model-specific KV and free board memory first |
| 7B | 3.59–4.56 | Hybrid CPU/GPU likely feasible | Start with shorter context and keep sufficient host RAM free |
| 8B | 4.10–5.22 | Hybrid CPU/GPU likely feasible | Tight host margin, especially at 4K. Defer if other apps occupy RAM |

Larger-model residency and speeds remain UNVERIFIED. Dedicated and shared allocations must not be added to host working set as independent capacity. No alternative runtime, parameter experiment or model download was performed.

