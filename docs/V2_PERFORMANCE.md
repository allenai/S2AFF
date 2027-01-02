# S2AFF serving performance and parity

## v2.1.0 on L40S

**Balanced processes 457.9 affiliations/s** with a 46.9 ms singleton p99. Accurate adds a second, gated reader and reaches 281.5 affiliations/s. Fast skips Qwen entirely. See [quality and Pareto plots](V2_TEST_REPORT.md) and [serving controls](V2_SERVING.md#packed-cuda-inference).

| Preset and Qwen precision | Lists/s, median (range) | Singleton p50 / p95 / p99 ms | Peak / reserved GiB | Routed |
| --- | ---: | ---: | ---: | ---: |
| Fast (no Qwen) | 960.4 (959.2–979.6) | 23.3 / 23.9 / 24.3 | 3.17 / 3.39 | 0.00% |
| Balanced FP8 | 457.9 (454.7–458.2) | 23.7 / 44.9 / 46.9 | 7.45 / 8.54 | 8.37% |
| Accurate FP8 | 281.5 (279.5–281.8) | 23.8 / 46.2 / 65.7 | 10.84 / 11.79 | 13.60% |
| Balanced FP16 | 319.3 (317.3–320.1) | 24.1 / 116.5 / 117.4 | 10.72 / 11.83 | 8.37% |
| Accurate FP16 | 164.8 (164.2–165.2) | 25.0 / 128.1 / 224.9 | 11.38 / 12.59 | 13.60% |

These measurements predate the standalone-ID and input-bound changes. The quickstart uses the cu126 wheel. The benchmark used one NVIDIA L40S, PyTorch 2.10.0+cu128, Triton 3.6.0 and Transformers 4.57.6. Each pass covered 4,096 affiliations in eight warm batches of 512. Throughput includes the full prediction call. The table summarizes three passes and 200 single requests, excluding setup. All five configurations had zero repeat, singleton, shuffle and eager-versus-graph record differences **within each configuration**. Switching precision can change scores and decisions.

The 4B readers run eager PackedQwen with variable-length FlashAttention-2. Native SM89+ Triton FP8 uses dynamic packs up to 4,096 tokens. Pure FP16 keeps the projection shape at `M=2048` for routed inputs up to 2,048 tokens (longer single lists run alone via unpadded `pack_flat`), even for short routed requests. That costs latency at the tail. Balanced / Accurate singleton p99 rises from **47 / 66 ms** with FP8 to **117 / 225 ms** with `S2AFF_QWEN_FP8=0`. Both measurements were on L40S. Ampere uses the FP16 path, but these numbers do not measure an Ampere GPU. Other GPUs require a compatible PyTorch build and must pass the runtime probe and warm-up. L40S is the certified FP8 device.

## Measurement protocol

Each warm pass times eight batches of 512 distinct development strings on one L40S with 16 CPU cores. The sample includes 1,603 T2 development strings, 1,491 production development strings and 1,002 S2 gap development strings. Timings include tokenization, retrieval, reader calls, routing and response construction. GPU synchronization brackets the measured work. The 200 singleton requests follow batch timing. Routing frequency depends on the input mix.

Peak and reserved memory are the PyTorch allocator high-water marks during prediction. They exclude the CUDA driver and other processes. Loading and quantization require additional temporary memory.

## Public baselines

The [comparison table](../README.md#choosing-a-preset) uses the same warm 8 × 512 workload on L40S workers. The systems ran on separate nodes. Two Setpoint runs measured 855.6–937.0 lists/s for Fast and 211.2–213.4 for Full. The table shows the higher measurement for each. A single call with all 4,096 inputs reached 1,106–1,221 for Setpoint Fast, illustrating how batch size affects the ranking. OpenAlex v3 measured 67.1 lists/s. The optimized v0.300 baseline used a 16-process Rust and GPU pipeline at 128.4 lists/s with unchanged predictions.

## Release verification

The table above reports the original benchmark. A separate L40S run verified all 22 files in the [pinned public bundle](../README.md#neural-quickstart). It tested the same 4,096 distinct strings in one prediction call per pass, split internally into blocks of 512. After one warm-up pass, three synchronized passes gave median rates of **962.64, 457.32 and 283.74 lists/s** for Fast, Balanced and Accurate respectively. Every timed pass returned exactly the warm-up results. Balanced routed 343 rows and Accurate routed 557.

For each of the five configurations, the release check compared a 64-input batch with individual requests, reversed order and shuffled order. The batch combined 24 synthetic cases with 40 speed-sample strings (sampling seed 0, shuffle seed 20261223). All three comparisons matched exactly in each configuration. Both precisions routed eight rows for Balanced and ten for Accurate.

On supported hardware, retrieval and mmBERT capture one graph each. Both Qwen readers run eagerly. The [serving guide](V2_SERVING.md#packed-cuda-inference) explains how to force FP16, when the readers fall back together and why CPU measurements use a separate execution path.
