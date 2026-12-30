# MoE Recipes

This directory contains MoE training recipes. Each YAML file includes:

- `DEPENDENCIES`: PyTorch base image and either Dockerfile content (`dockerfile`)
  or a Dockerfile path relative to the repository root (`dockerfile_path`).
- `ENV_VARS`: Environment variables expected by the runtime.
- `ARGS`: Megatron-LM training arguments.

See the [Kimi-K3](kimi_k3/README.md) and [Kimi-K3.1](kimi_k3p1/README.md) guides for the decoder recipes, benchmark settings and ARM64 build.

## Recipe Index

### Kimi full-model benchmarks on 256 GB300 GPUs

All four recipes use MXFP8, packed mock data, MBS1, TP1 and EP64. CP denotes
the effective context-parallel group size. The PP4 recipes use ETP1.
K3 PP4 exchanges latent MLA tensors with A2A8 at 64K and A2A8 plus a four-way
ring at 256K. K3.1 uses 96-head cuDNN DSA with a latent all-gather.

| Model | Packed length | Parallelism | GBS | Median TFLOP/s/GPU | Median step |
|---|---|---|---:|---:|---:|
| Kimi-K3 | [1M](kimi_k3/gb300/mxfp8_THD1M_256GPU_GTP64EP64CP128_muon.yaml) | GTP64, EGTP4, PP1, CP128 | 4 | **894.7** | 55.9167 s |
| Kimi-K3 | [64K](kimi_k3/gb300/mxfp8_THD64K_256GPU_TP1PP4EP64CP8_muon.yaml) | PP4, CP8 | 256 | 877.9 | 58.8662 s |
| Kimi-K3 | [256K](kimi_k3/gb300/mxfp8_THD256K_256GPU_TP1PP4EP64CP32_muon.yaml) | PP4, CP32 | 64 | 860.5 | 94.5596 s |
| Kimi-K3.1 | [64K](kimi_k3p1/gb300/mxfp8_THD64K_256GPU_TP1PP4EP64CP16_muon.yaml) | PP4, CP16 | 256 | 638.0 | 69.4620 s |

The Kimi-K3.1 result predates the [NoPE and normalization corrections](kimi_k3p1/README.md#attention-and-data-settings).

Throughput and step time are separate medians over optimizer steps 6–20 for
GTP and 6–50 for PP4. The 1M GTP measurement includes benchmark launcher
optimizations. [1M measurement details](kimi_k3/README.md#full-model-throughput-on-gb300)

### Other recipes

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Recipe</th>
      <th>GPUs</th>
      <th>TP/PP/EP/CP/ETP</th>
      <th>MBS/GBS/SL</th>
      <th>Features</th>
      <th>Median TFLOP/s/GPU</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Kimi-K3</td>
      <td><a href="kimi_k3/gb300/mxfp8_THD1M_512GPU_TP4PP4EP64CP32_muon.yaml">GB300 MXFP8 THD 1M</a></td>
      <td>512</td>
      <td>4/4/64/32/1</td>
      <td>1/32/1048576</td>
      <td>cuDNN KDA configuration, MLA a2a8 + ring4</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Kimi-K3 9L proxy</td>
      <td><a href="kimi_k3_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon.yaml">GB300 MXFP8 THD 64K</a></td>
      <td>64</td>
      <td>1/1/64/8/1</td>
      <td>1/256/65536</td>
      <td>cuDNN KDA, MLA a2a8, variable-length mock</td>
      <td>775.1</td>
    </tr>
    <tr>
      <td>Kimi-K3 9L proxy</td>
      <td><a href="kimi_k3_proxy_9layer/gb300/mxfp8_THD512K_64GPU_TP4PP1EP64CP16_muon.yaml">GB300 MXFP8 THD 512K</a></td>
      <td>64</td>
      <td>4/1/64/16/1</td>
      <td>1/32/524288</td>
      <td>cuDNN KDA configuration, MLA a2a8 + ring2</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Kimi-K3 9L proxy</td>
      <td><a href="kimi_k3_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP4PP1EP64CP2_muon.yaml">GB300 MXFP8 THD 64K</a></td>
      <td>64</td>
      <td>4/1/64/2/1</td>
      <td>1/256/65536</td>
      <td>LongAlign-10k continuation</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Kimi-K3.1</td>
      <td><a href="kimi_k3p1/gb300/mxfp8_THD256K_256GPU_TP1PP4EP64CP64_muon.yaml">GB300 MXFP8 THD 256K</a></td>
      <td>256</td>
      <td>1/4/64/64/1</td>
      <td>1/64/262144</td>
      <td>cuDNN KDA and H96 sparse DSA, latent all-gather</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Kimi-K3.1 9L proxy</td>
      <td><a href="kimi_k3p1_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon.yaml">GB300 MXFP8 THD 64K</a></td>
      <td>64</td>
      <td>1/1/64/8/1</td>
      <td>1/256/65536</td>
      <td>cuDNN KDA and H96 sparse DSA, latent all-gather</td>
      <td>733.9 (PyTorch profiler), 734.6 (Nsight Systems)</td>
    </tr>
    <tr>
      <td>DeepSeek-V4-Pro</td>
      <td><a href="deepseek_v4_pro/gb300/mxfp8_SL4K_256GPU_TP1PP4EP64.yaml">GB300 MXFP8</a></td>
      <td>256</td>
      <td>1/4/64/1/1</td>
      <td>1/4096/4096</td>
      <td>VPP4; paged stash; full CG; HybridEP; activation offload</td>
      <td>929</td>
    </tr>
    <tr>
      <td rowspan="3">DeepSeek-V4-Flash</td>
      <td><a href="deepseek_v4_flash/gb200/mxfp8_SL4K_128GPU_TP1PP1EP64.yaml">GB200 MXFP8 BSHD</a></td>
      <td>128</td>
      <td>1/1/64/1/1</td>
      <td>1/2048/4096</td>
      <td>BSHD; paged stash; full CG; HybridEP</td>
      <td>710.4</td>
    </tr>
    <tr>
      <td><a href="deepseek_v4_flash/gb200/mxfp8_THD4K_128GPU_TP1PP2EP64.yaml">GB200 MXFP8 THD 4K</a></td>
      <td>128</td>
      <td>1/2/64/1/1</td>
      <td>1/2048/4096</td>
      <td>THD packing; partial CG; HybridEP; Muon</td>
      <td>512.3</td>
    </tr>
    <tr>
      <td><a href="deepseek_v4_flash/gb200/mxfp8_THD64K_128GPU_TP1PP2EP64CP16.yaml">GB200 MXFP8 THD 64K</a></td>
      <td>128</td>
      <td>1/2/64/16/1</td>
      <td>1/128/65536</td>
      <td>THD packing; partial CG; HybridEP; Muon; Long Context</td>
      <td>512.4</td>
    </tr>
    <tr>
      <td rowspan="5">DeepSeek-V3</td>
      <td><a href="deepseek_v3/h100/bf16_1024GPU_TP1PP16EP64.yaml">H100 BF16</a></td>
      <td>1024</td>
      <td>1/16/64/1/1</td>
      <td>1/8192/4096</td>
      <td>BF16 baseline</td>
      <td></td>
    </tr>
    <tr>
      <td><a href="deepseek_v3/h100/fp8_1024GPU_TP2PP8EP64.yaml">H100 FP8</a></td>
      <td>1024</td>
      <td>2/8/64/1/1</td>
      <td>1/8192/4096</td>
      <td>DeepEP; EP overlap</td>
      <td></td>
    </tr>
    <tr>
      <td><a href="deepseek_v3/b200/mxfp8_256GPU_TP1PP8EP32.yaml">B200 MXFP8</a></td>
      <td>256</td>
      <td>1/8/32/1/1</td>
      <td>1/2048/4096</td>
      <td>DeepEP; EP overlap</td>
      <td>776.7</td>
    </tr>
    <tr>
      <td><a href="deepseek_v3/gb200/mxfp8_256GPU_TP1PP4EP64.yaml">GB200 MXFP8</a></td>
      <td>256</td>
      <td>1/4/64/1/1</td>
      <td>1/8192/4096</td>
      <td>HybridEP; partial CG; EP overlap; offload</td>
      <td>1127.6</td>
    </tr>
    <tr>
      <td><a href="deepseek_v3/gb300/mxfp8_256GPU_TP1PP4EP64.yaml">GB300 MXFP8</a></td>
      <td>256</td>
      <td>1/4/64/1/1</td>
      <td>1/8192/4096</td>
      <td>HybridEP; partial CG; EP overlap</td>
      <td>1357.7</td>
    </tr>
    <tr>
      <td rowspan="6">Qwen3-235B-A22B</td>
      <td><a href="qwen3_235b/h100/bf16_256GPU_TP2PP8EP32.yaml">H100 BF16</a></td>
      <td>256</td>
      <td>2/8/32/1/1</td>
      <td>1/2048/4096</td>
      <td>router/preprocess CG; HybridEP; EP overlap</td>
      <td>214.3</td>
    </tr>
    <tr>
      <td><a href="qwen3_235b/b200/mxfp8_128GPU_TP2PP4EP16.yaml">B200 MXFP8</a></td>
      <td>128</td>
      <td>2/4/16/1/1</td>
      <td>3/3072/4096</td>
      <td>DeepEP; EP overlap; VPP12</td>
      <td>633.9</td>
    </tr>
    <tr>
      <td><a href="qwen3_235b/b300/mxfp8_128GPU_TP2PP1EP16_partial_cg.yaml">B300 MXFP8 partial CG</a></td>
      <td>128</td>
      <td>2/1/16/1/1</td>
      <td>3/9216/4096</td>
      <td>partial CG; HybridEP; EP overlap</td>
      <td>922.6</td>
    </tr>
    <tr>
      <td><a href="qwen3_235b/gb200/mxfp8_128GPU_TP1PP1EP64_paged_stash_fullcg_overlap.yaml">GB200 MXFP8 full CG</a></td>
      <td>128</td>
      <td>1/1/64/1/1</td>
      <td>1/8192/4096</td>
      <td>paged stash; full CG; HybridEP; EP overlap</td>
      <td>1159.5</td>
    </tr>
    <tr>
      <td><a href="qwen3_235b/gb200/mxfp8_128GPU_TP1PP1EP64_partial_cg_overlap.yaml">GB200 MXFP8 partial CG</a></td>
      <td>128</td>
      <td>1/1/64/1/1</td>
      <td>1/8192/4096</td>
      <td>partial CG; HybridEP; EP overlap</td>
      <td>1018</td>
    </tr>
    <tr>
      <td><a href="qwen3_235b/gb300/mxfp8_128GPU_TP1PP1EP64_paged_stash_full_cg.yaml">GB300 MXFP8 full CG</a></td>
      <td>128</td>
      <td>1/1/64/1/1</td>
      <td>1/8192/4096</td>
      <td>paged stash; full CG; HybridEP; EP overlap</td>
      <td>1323.1</td>
    </tr>
    <tr>
      <td rowspan="5">Qwen3-30B-A3B</td>
      <td><a href="qwen3_30b/h100/fp8_32GPU_TP1PP1EP8.yaml">H100 FP8</a></td>
      <td>32</td>
      <td>1/1/8/1/1</td>
      <td>1/256/4096</td>
      <td>FP8 blockwise; router/preprocess CG</td>
      <td>232.4</td>
    </tr>
    <tr>
      <td><a href="qwen3_30b/h100/bf16_32GPU_TP1PP1EP8.yaml">H100 BF16</a></td>
      <td>32</td>
      <td>1/1/8/1/1</td>
      <td>1/256/4096</td>
      <td>BF16 baseline</td>
      <td>234.1</td>
    </tr>
    <tr>
      <td><a href="qwen3_30b/gb200/bf16_16GPU_TP1PP1EP16.yaml">GB200 BF16</a></td>
      <td>16</td>
      <td>1/1/16/1/1</td>
      <td>4/512/4096</td>
      <td>BF16 baseline</td>
      <td>528</td>
    </tr>
    <tr>
      <td><a href="qwen3_30b/gb200/mxfp8_16GPU_TP1PP1EP16_partial_cg.yaml">GB200 MXFP8 partial CG</a></td>
      <td>16</td>
      <td>1/1/16/1/1</td>
      <td>4/512/4096</td>
      <td>MXFP8; partial CG</td>
      <td>514</td>
    </tr>
    <tr>
      <td><a href="qwen3_30b/gb200/mxfp8_16GPU_TP1PP1EP16_paged_stash.yaml">GB200 MXFP8 paged stash</a></td>
      <td>16</td>
      <td>1/1/16/1/1</td>
      <td>4/512/4096</td>
      <td>MXFP8; paged stash; full CG</td>
      <td>646.8</td>
    </tr>
  </tbody>
</table>

Legend: TP = tensor parallel, PP = pipeline parallel, EP = expert parallel, CP = context parallel, ETP = expert tensor parallel, MBS = micro-batch size, GBS = global batch size, SL = sequence length, CG = CUDA graph, BSHD = fixed-length batch layout, THD = packed variable-length batch layout. The tuple orders are `TP/PP/EP/CP/ETP` and `MBS/GBS/SL`.

Kimi-K3.1 GTP performance tuning is pending. On 256 GB300 GPUs the medians are
512.6 TFLOP/s/GPU at 64K, 493.6 at 256K and 436.2 at 1M.
[Kimi-K3.1 GTP measurements](kimi_k3p1/README.md#full-model-gtp-on-256-gb300-gpus)
