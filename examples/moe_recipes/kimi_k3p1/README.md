# Kimi-K3.1 Blackwell recipes

Kimi-K3.1 replaces the full-attention MLA layers in Kimi-K3 with top-k sparse
attention (DSA). The full decoder has 69 KDA and 24 DSA blocks, plus one DSA/MoE
MTP depth. The 9-block decoder has seven KDA and two DSA blocks, plus MTP.
The entry point for both is `pretrain_hybrid.py`.

All full and proxy recipes use the [optimized DSA stack](../../../megatron/core/transformer/experimental_attention_variant/optimized_dsa/README.md)
with per-token selection and NoPE. Use the matching MCore revision so that
both the absorbed MLA and the indexer honor `no_rope_freq`.

**Historical results.** All measurements below predate the NoPE and
normalization corrections. The GTP64 proxy result also used four-token
KPool groups and interleaved indexer RoPE. The other measurements used
the default stack and an earlier cuDNN frontend. Rebenchmark the current
recipes before comparing throughput.

## Full-model PP4 throughput on GB300

| Packed THD length | GPUs | TP/PP/EP/CP | GBS | Tokens per CP rank | Median step | Median TFLOP/s/GPU |
|---|---:|---|---:|---:|---:|---:|
| [64K](gb300/mxfp8_THD64K_256GPU_TP1PP4EP64CP16_muon.yaml) | 256 | 1/4/64/16 | 256 | 4,096 | 69.4620 s | 638.0 |
| [256K](gb300/mxfp8_THD256K_256GPU_TP1PP4EP64CP64_muon.yaml) | 256 | 1/4/64/64 | 64 | 4,096 | — | — |

The 64K medians cover optimizer steps 6–50. Each mock document fills one 64K
sequence, and peak allocated device memory is 218.0 GiB. Both PP4 recipes use
MBS1, EP64 and ETP1 and process 16,777,216 tokens per optimizer step. The
256K PP4 configuration has no throughput measurement.

## 9-block proxy on GB300

### Packed DSA with GTP64

Use the [64K GTP64 proxy](../kimi_k3p1_proxy_9layer/gb300/mxfp8_THD64K_64GPU_GTP64EP64CP8_muon.yaml)
with the [Kimi-K3.1 image](#image). Set `RECIPE` to that YAML file and follow
the [launcher instructions](../kimi_k3/README.md#prepare-the-launch) on 16
four-GPU nodes in a single NVLink domain. The proxy uses `NullTokenizer`
and one 65,536-token mock document per sequence.

| GPUs | TP/PP/EP | GTP/EGTP | Effective CP | MBS/GBS | Median step | Median TFLOP/s/GPU | Aggregate TFLOP/s/GPU |
|---:|---|---|---:|---|---:|---:|---:|
| 64 | 1/1/64 | 64/1 | 8 | 1/256 | 26.5342 s | 836.3 | 829.7 |

The 21 timed steps (6–26) include all slow steps. Aggregate throughput divides
total model FLOPs by their total elapsed time. The benchmark used the same
frontend and DSA sources as the Dockerfile, loaded over the earlier image.
Steps 27–30 are reserved for Nsight Systems on ranks 0, 2, 5 and 7. To
collect traces, wrap each profiled worker with `nsys profile` using
`--capture-range=cudaProfilerApi --capture-range-end=stop` and unique
per-rank output paths.

- Eight sequence shards at configured CP1 give effective CP8. Dense weights
  use GTP64. MoK handles routed experts, with native shared experts and EGTP1.
- `MCORE_DSA_NVTX=1` marks eager DSA forward and backward ranges. The current
  recipe uses individual tokens, so the KPool selector and its verification
  hook are inactive.
- This is a throughput benchmark. The runs used non-deterministic training
  and do not establish loss or gradient parity.

### Standard proxy

The [64K decoder proxy](../kimi_k3p1_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon.yaml)
uses 64 GPUs, TP1/PP1/EP64/CP8, MBS1/GBS256 and packed 32K–64K mock
documents. Each CP rank handles 8,192 tokens. Medians cover unprofiled
steps 4–20.

| Profiler | Median step | Median TFLOP/s/GPU |
|---|---:|---:|
| PyTorch profiler | 19.8631 s | 733.9 |
| Nsight Systems | 19.9400 s | 734.6 |

## Attention and data settings

The [Kimi-K3.1-Pro decoder](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/config.json)
uses a 128-dimensional indexer with zero rotary dimensions. In the main
attention, `no_rope_freq: 1` leaves the 64 projected suffix channels
unrotated. Keep `qk_pos_emb_head_dim: 64` to preserve the projection shapes
and attention scale. The absorbed query and key each have 576 channels.
Latent Q/KV normalization and indexer key LayerNorm use epsilon `1e-5`.
The indexer normalizes keys in FP32 before casting back to the input dtype.

The recipes use `kda_backend: cudnn` with chunkwise, contiguous CP and
`dsa_kernel_backend: cudnn` with latent `all_gather`. TP1 keeps all 96 query
heads on one rank. DSA uses 32 indexer heads of dimension 128, top-k 2048,
selection at every DSA layer, zero indexer loss and no Hadamard rotation. The YAML
passes `--no-dsa-indexer-rotate-activation` explicitly. The hybrid pattern
uses `D` for DSA and `/DE` for its MTP depth. The full-model GTP recipes use HybridEP, MXFP8 and Muon.
The PP4 and 9-block recipes use MoK. [K3 runtime and launch guide](../kimi_k3/README.md)

## DSA kernel backends and head counts

`dsa_kernel_backend` selects the fused sparse-attention kernels. Without a
fused kernel DSA falls back to a reference path that materializes the dense
query-key scores, which does not fit in memory at these sequence lengths. What
matters is the number of attention heads on one rank, 96 divided by the TP
size:

| TP | Heads per rank | `cudnn` | `tilelang` |
|---:|---:|---|---|
| 1 | 96 | Yes, one forward kernel with the [image](#image) | Yes |
| 2 | 48 | No | Yes (kernel tests only) |
| 3 | 32 | Yes, padded to 64 heads (not run for this model) | No |
| 4 | 24 | No | No |

- `cudnn` runs 64 heads, multiples of 128 and divisors of 64 (padded to 64)
  through FlashMLA, and 96 heads through cudnn-frontend's own forward. With an
  indexer loss it does not take 96 heads.
- `tilelang` accepts any head count from 16 up. Its kernels tile 24 and 32
  heads 32 wide, and that tiling fails the reference-parity test once top-k
  spans more than one 64-key block.
- To select TileLang, install the optional `tilelang` package in the image
  and set `dsa_kernel_backend: tilelang` in the recipe.

A TP4 layout would leave 24 heads on a rank, which neither backend
runs. That is why these recipes use TP1.

## Image

The recipes use their own [Dockerfile](Dockerfile), built on top of the
Kimi-K3 image:

```bash
# Run from the Megatron-LM repository root.
docker build --platform=linux/arm64 \
    -f examples/moe_recipes/kimi_k3/Dockerfile -t megatron-kimi-k3:blackwell .
docker build --platform=linux/arm64 \
    --build-arg KIMI_K3_IMAGE=megatron-kimi-k3:blackwell \
    -f examples/moe_recipes/kimi_k3p1/Dockerfile -t megatron-kimi-k3p1:blackwell .
```

The shared parent supplies CUTLASS DSL 4.8.1 and the FA4/Quack compatibility
patches. The Kimi-K3.1 image replaces the parent frontend with the ARM64
cuDNN frontend 1.35.1 wheel, including its KDA implementation. The build
replaces only the wheel's DSA package with the complete source subtree at
[`498ccda1`](https://github.com/NVIDIA/cudnn-frontend/commit/498ccda1e5915066ce497852695f15606a9abc05)
from [PR #3692](https://github.com/NVIDIA/cudnn-frontend/pull/3692).
This enables a single H96 forward launch and includes the D576 backward
index synchronization fix. A stock 1.35.1 wheel alone does not reproduce
this build. The derived Dockerfile also builds FlashMLA at `b7643bd54521f563b839b98289b5cd048c062ba2` for the head counts
that dispatch to FlashMLA. [Container versions and benchmark image](../kimi_k3/README.md#build-the-container)

## Full-model GTP on 256 GB300 GPUs

Performance tuning is pending for all three sequence lengths. Step time and
throughput are medians over unprofiled optimizer steps 6–20.

The three recipes use GTP64, EGTP4, EP64, TP1 and PP1. Each context-parallel
rank handles 8,192 input tokens. Two accumulated microbatches give 4,194,304
tokens per optimizer step at every length.

| Packed THD length | Sequence shards × configured CP | Effective CP | Sequences per microbatch | GBS | Median step | Median TFLOP/s/GPU |
|---|---:|---:|---:|---:|---:|---:|
| [64K](gb300/mxfp8_THD64K_256GPU_GTP64EP64CP8_muon.yaml) | 8 × 1 | 8 | 32 | 64 | 21.6165 s | 512.6 |
| [256K](gb300/mxfp8_THD256K_256GPU_GTP64EP64CP32_muon.yaml) | 32 × 1 | 32 | 8 | 16 | 23.1275 s | 493.6 |
| [1M](gb300/mxfp8_THD1M_256GPU_GTP64EP64CP128_muon.yaml) | 64 × 2 | 128 | 2 | 4 | 29.2001 s | 436.2 |

DSA gathers latent keys across effective CP and keeps its absorbed K/V
up-projection whole on each TP rank. Each recipe includes one DSA/MoE MTP
depth with loss scaling 0.1. Set `RECIPE` to the YAML path for the desired
length. [Launch and rank placement](../kimi_k3/README.md#prepare-the-launch)
