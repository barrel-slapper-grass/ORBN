# ORBN - Octree Refined Basis Network
A transformer-less sequence architecture primitive using a 4D spatial-temporal octree. Achieves  O(logN) complexity for 1M+ token contexts with ultra-low VRAM overhead and flat latency via CUDA Graphs. Since version 2, the first public release, ORBN outperforms FlashAttention 2 in long-range scaling and decoding efficiency.

**ORBN v2** is a bare-essentials, **100% transformer-less** sequence architecture. Tokens never interact directly with other tokens—there is no `Q·Kᵀ` dot-product attention and no sliding-window token loop. Instead, every layer operates strictly through a global 4D spatial-temporal octree:

1. **Deposit (`Token → 4D Octree`):** Each token maps to multi-chart 3D semantic coordinates $p_s \in (0, 1)^{H \times 3}$, evaluates smooth tensor-product 3D spatial octree basis weights $\Phi(p_s)$ (`2³ = 8` coarse degree-1 Bernstein octants + `4³ = 64` fine **branchless fused $C^1$ compact quadratic B-spline** sub-octants with `≤ 27/64` active by default, or optional global degree-3 Bernstein / 3-tier `5³ = 125` degree-4 Bernstein at coarse levels), and deposits mass-weighted payloads into the octree in parallel.
2. **Upward Coarsen (`O(N)`):** Parallel dyadic tree reductions merge adjacent temporal blocks across levels $\ell = 0, 1, \dots, \lceil \log_2 N \rceil - 1$ (block widths $1, 2, 4, \dots, N/2$).
3. **Multi-Resolution Query (`4D Octree → Token`):** Every query $t$ reads an **exact, disjoint, strictly causal Barnes-Hut partition** of its full history $[0, t)$ using shifted block index $q = \lfloor (t + 1) / 2^\ell \rfloor$:

$$T_{\text{query}}^{(\ell)}[q] = \begin{cases} 0 & q < 2 \\ T^{(\ell)}[q - 2] & q \ge 2 \text{ even} \\ T^{(\ell)}[q - 2] + T^{(\ell)}[q - 3] & q \ge 3 \text{ odd} \end{cases}$$

Because all $2^\ell$ queries in shifted block $q$ read the exact same tree state, each level executes as a single contiguous batched Tensor-Core `matmul`—no `searchsorted`, no `time_scale` squashing, and exact prefix/length invariance from `512` to `1,048,576` tokens. Out-of-distribution levels beyond `max_level_buckets` ($\ell \ge L_{\max}$) are automatically damped by a geometric decay `ood_gate_decay=0.25` ($\sum_{k=1}^{\infty} 0.25^k = 1/3$), keeping infinite-horizon residual variance strictly bounded while leaving all in-distribution levels ($\ell < L_{\max}$) untouched.

For autoregressive inference, only the **4 trailing blocks** per level can ever be read by future tokens, yielding a fixed **$O(\log N)$ ring-buffer cache** (`15.7 MB` in BF16 / `31.3 MB` in FP32 for 4 layers up to **1M tokens**) that captures cleanly into a single static **CUDA Graph** (`~0.90 ms/tok`, `~1,100 tok/s` flat from `1K` to `512K`).

---

## Package Structure

```text
V2/
├── README.md
├── pyproject.toml
├── orbn_v2/
│   ├── __init__.py          # Public API exports
│   ├── model.py             # ORBNv2Config, ORBNv2_LM, ORBNv2Block, OctreeRefinedBasisMixer
│   ├── fused_octree.py      # Chart-major (H, N, ...) pure-PyTorch fused autograd 4D octree engine
│   ├── triton_octree.py     # Optional fused Triton Tensor-Core B-spline octree (auto-fallback to PyTorch)
│   ├── streaming.py         # O(log N) 4-slot ring prefill, decode_step, low-rank ring_f, CUDA Graph
│   ├── spectral.py          # Self-contained SpectralHingeLoss, spectral profiler & SVD subspace fitter
│   ├── masking.py           # Self-contained document-packing & causal next-token masks
│   └── baselines.py         # Matched Llama-style SwiGLU + RMSNorm + RoPE FlashAttention-2 GPT
├── tests/
│   ├── test_orbn_v2.py          # Causality, partition exactness, length invariance, fused parity
│   └── test_streaming_decode.py # Eager & CUDA-Graph streaming vs parallel exact parity
├── benchmarks/
│   ├── benchmark_scaling.py         # 4L 512 -> 128K fwd+bwd latency & VRAM vs ModernGPT
│   ├── benchmark_decode.py          # 4L 1K -> 512K eager & CUDA-graphed decode vs ModernGPT KV
│   ├── benchmark_12l_speed.py       # 12L 8K -> 128K training crossover & 8K -> 512K decode vs ModernGPT
│   ├── benchmark_12l_triton.py      # 12L 8K -> 196K Triton vs Pure-PyTorch vs FlashAttn-2 crossover
│   ├── run_codeparrot_1000step.py   # 4L 1,000-step 8K->16K CodeParrot + RepoBench comparison
│   ├── run_dial_ablation.py         # 4L 1,000-step geometric dial ablation (charts, B-spline, 3-tier 125)
│   ├── run_scale_12l.py             # 12L (112M) 1,000-step 8K->16K CodeParrot + RepoBench comparison
│   ├── prepare_pg19_256k.py         # Stream & tokenize genuine >=262K-token PG-19 full books
│   ├── run_pg19_256k_efficiency.py  # 4L 105M-tok 3-arm PG-19 256K vs 1K sample & GPU-hour efficiency
│   ├── run_pg19_curriculum_extension.py # 1K -> 256K curriculum & OOD level-damping verification
│   ├── run_rtdr_benchmark.py        # 4K -> 1M Recursive Trace & Dependency Resolution stress test
│   └── run_codeparrot_spectral.py   # Optional per-chart SpectralHingeLoss ablation runner
└── output/                  # Verified benchmark summaries & checkpoints
```

---

## Quickstart

Install editable from the repository root (or add `V2` to `PYTHONPATH`):

```bash
pip install -e V2
```

### Training Step

```python
import torch
from orbn_v2 import ORBNv2Config, ORBNv2_LM

cfg = ORBNv2Config(
    vocab_size=50257,
    n_layers=4,
    d_model=384,
    n_charts=8,               # Keep d_chart = d_model // n_charts >= 48
    d_ff=1024,
    spatial_basis="bspline",  # Default: branchless fused C^1 compact octree B-spline (<=27/64 active)
    max_level_buckets=16,     # In-distribution dyadic levels (16 covers up to 64K)
    ood_gate_decay=0.25,      # Default: bounded geometric damping 0.25^(ell - L_max + 1) for OOD ell >= L_max
    ultra_start_level=None,   # Optional: set e.g. 6 for 3-tier 8 -> 64 -> 125 spatial density matching
    checkpoint_blocks=False,  # True for 64K-128K training
)
model = ORBNv2_LM.from_config(cfg).to("cuda")

ids = torch.randint(0, cfg.vocab_size, (1, 8192), device="cuda")
loss, stats = model.chunked_nll(ids, mixed=True, ce_chunk_size=1024)
loss.backward()
```

### CUDA-Graphed `O(log N)` Streaming Decode

```python
import torch
from orbn_v2 import ORBNv2CUDAGraphDecoder

model.eval()
decoder = ORBNv2CUDAGraphDecoder(
    model,
    max_cache_levels=20,        # Supports up to 2^20 = 1,048,576 tokens
    mixed=True,
    cache_dtype=torch.float32,  # 31.3 MB total across 4 layers (15.7 MB in bf16)
)

prompt = torch.randint(0, 50257, (1, 2048), device="cuda")
hidden = decoder.prefill(prompt)
next_tok = model.lm_head(hidden[0, -1:].float()).argmax(dim=-1)

generated = []
for _ in range(64):
    next_tok = decoder.step_greedy(next_tok)  # ~0.90 ms/tok flat from 1K to 512K
    generated.append(int(next_tok.item()))
```

---

## Verified Benchmarks (RTX 4090, 24 GB)

### 1. Quality: `8K → 16K` Repo-Packed CodeParrot-Clean & RepoBench v1.1 (`1,000` Steps = `8.19M` Tokens)

Strictly matched training at `seq_len=8192` (same seed `42`, batch order, `SwiGLU 1024 + RMSNorm`, `lr=3e-4`, `warmup=100`, cosine decay, `AdamW wd=0.1`). Source: `V2/output/codeparrot_1000step/summary.json`.

| Metric (`4L, d=384, SwiGLU 1024, RMSNorm`) | **ORBN v2** (`6.19M` non-emb) | **ModernGPT** (`7.08M` non-emb, FlashAttn-2, RoPE 500k) | Delta |
|---|---:|---:|---:|
| **`valid_8k` PPL** (in-dist, `131K` targets) | **`20.04`** | `21.04` | **`-4.8%`** |
| **`valid_16k` PPL** (`2×` OOD, `164K` targets) | **`11.19`** | `12.43` | **`-10.0%`** |
| **`8K–16K` OOD bin PPL** (`82K` targets) | **`8.60`** | `9.54` | **`-9.9%`** |
| **Long-range identifier reuse `val8K`** (`4K–16K` dist) | **`1,114`** (`485`) | `1,353` (`650`) | **`-17.7%`** (`-25.4%`) |
| **Long-range identifier reuse `val16K`** (`4K–16K` dist) | **`445`** (`638`) | `511` (`711`) | **`-13.0%`** (`-10.3%`) |
| **RepoBench v1.1 `in_file` PPL** | **`48.65`** | `50.56` | **`-3.8%`** |
| **RepoBench v1.1 `cross_file_first` PPL** | **`65.71`** | `68.30` | **`-3.8%`** |
| **RepoBench v1.1 `cross_file_random` PPL** | `86.27` | **`83.73`** | `+3.0%` |

**ORBN v2 ablations:** Removing fine refinement (`coarse_only`) or far levels (`no_far_levels`) measurably degrades both `8K/16K` PPL and `RepoBench` (see matched full-slice `12L` ablations in Section 4a).

#### Geometric Scaling Dials (`1,000` Steps, Same Protocol)

Source: `V2/output/dial_ablation_1000step/summary.json`.

| Arm (`4L, d=384, SwiGLU 1024`) | Non-Emb | `val8K` | `val16K` | `8K–16K` | `ident8K` / `ident16K` | `RB-in` | `RB-cf1` | `RB-cfr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orbn_v2_pure` (`H=8, bernstein`) | `6.19M` | `20.04` | `11.19` | `8.60` | `1,114` / `445` | `48.65` | `65.71` | `86.27` |
| **`dial2_bspline` (`H=8, bspline`, default)** | `6.19M` | `20.11` | `11.17` | `8.57` | `1,117` / `441` | **`47.87`** | **`65.69`** | `86.49` |
| `dial3_3tier_125` (`H=8, ultra_start=6`) | `6.19M` | **`20.02`** | **`11.15`** | **`8.55`** | **`1,096`** / **`439`** | `48.07` | `66.15` | **`85.46`** |
| `dial1_charts16` (`H=16, d_chart=24`) | `6.47M` | `20.27` | `11.26` | `8.61` | `1,135` / `457` | `50.50` | `69.91` | `86.88` |

- **Why `spatial_basis="bspline"` is the default:** Using the exact branchless algebraic identity ($t = 2p - 1$, $a = \text{ReLU}(-t)$, $b = \text{ReLU}(t)$) inside a fused custom `autograd.Function` (`_FusedBSpline3DFine`), compact $C^1$ B-splines run **`3.22×` faster** than piecewise `torch.where` (`0.793 ms` vs `2.556 ms` at `8 × 16K`), match fused Bernstein at `8K` training (`228.25 ms` vs `229.58 ms`, `2.48 GB` VRAM) and CUDA-Graphed decode (`0.961` vs `1.011 ms/tok`), and improve `16K` extrapolation and `RepoBench` at **zero extra parameters**.
- **Chart-width scaling rule:** Keep `d_chart = d_model // n_charts >= 48` (halving `d_chart` from `48 → 24` regresses every metric); scale `n_charts` proportionally with `d_model`.
- **Ultra-long context dial:** Set `ultra_start_level=6` (`8 → 64 → 125`) when targeting `32K–128K+` contexts where coarse levels `ℓ ≥ 6` dominate.

---

### 2. Training Speed & VRAM Scaling (`512 → 128K` Forward + Backward)

Source: `V2/output/fused_scaling_curve.json` (`ce_chunk_size=1024`, BF16 mixed precision).

| Seq Len `N` | **ORBN v2 Fused** (ms / tok/s / VRAM) | ModernGPT FlashAttn-2 (`ckpt`) | ORBN v2 / GPT Time |
|---:|---:|---:|---:|
| `4,096` | `118.6 ms` / `34,523` / `1.91 GB` | `50.0 ms` / `81,867` / `1.22 GB` | `2.37×` |
| `8,192` | `146.4 ms` / `55,965` / `2.67 GB` | `83.5 ms` / `98,140` / `1.27 GB` | `1.75×` |
| `16,384` | `259.7 ms` / `63,085` / `4.26 GB` | `166.2 ms` / `98,574` / `1.37 GB` | `1.56×` |
| `32,768` | `584.7 ms` / `56,045` / `7.88 GB` | `436.3 ms` / `75,109` / `1.58 GB` | `1.34×` |
| **`65,536`** | **`1,226.4 ms`** / **`53,437`** / `11.72 GB` | `1,289.0 ms` / `50,841` / `2.55 GB` | **`0.95×` (faster)** |
| **`131,072`** | **`3,110.9 ms`** / **`42,133`** / `11.87 GB` *(ckpt)* | `4,216.4 ms` / `31,086` / `4.58 GB` | **`0.74×` (`1.36×` faster)** |

---

### 3. Streaming Autoregressive Decode (`1K → 512K`, CUDA-Graphed)

Source: `V2/output/decode_benchmark.json`. Exact parity vs parallel forward verified to `max logit diff = 7.15e-6` (`100%` top-1 match at position `2,048`).

| Context `N` | **ORBN v2 Graph `fp32`** (`31.3 MB`) | **ORBN v2 Graph `bf16`** (`15.7 MB`) | ModernGPT KV Eager (ms/tok / Cache) | Speedup (`GPT / v2`) | Cache Reduction |
|---:|---:|---:|---:|---:|---:|
| `8,192` | **`0.90 ms`** (`1,108 tok/s`) | **`0.92 ms`** (`1,091 tok/s`) | `6.00 ms` / `50.3 MB` | `6.5×` | `3.2×` |
| `65,536` | **`0.91 ms`** (`1,104 tok/s`) | **`0.92 ms`** (`1,086 tok/s`) | `11.17 ms` / `402.7 MB` | **`12.1×`** | `25.7×` |
| `131,072` | **`1.16 ms`** (`865 tok/s`) | **`1.11 ms`** (`903 tok/s`) | `19.96 ms` / `805.3 MB` | **`18.0×`** | `51.3×` |
| `262,144` | **`0.89 ms`** (`1,120 tok/s`) | **`0.91 ms`** (`1,103 tok/s`) | `38.02 ms` / `1,610.6 MB` | **`42.0×`** | `102.6×` |
| **`524,288`** | **`0.91 ms`** (`1,101 tok/s`) | **`1.01 ms`** (`995 tok/s`) | `74.29 ms` / `3,221.2 MB` | **`73.9×`** | **`205.2×`** |

---

### 4. Scaled Capacity: `12L, d=768, H=12` (`112M` GPT-2 Small Scale)

Strictly matched `12L, d=768, d_ff=2048` comparison: **ORBN v2** (`H=12, d_chart=64, spatial_basis="bspline"`, `111.95M` total / `73.35M` non-emb) vs **ModernGPT** (`h=12, d_head=64, RoPE 500k FlashAttn-2`, `123.55M` total / `84.95M` non-emb — ORBN v2 uses **`13.7%` fewer non-embedding parameters**).

#### 4a. `8K → 16K` CodeParrot-Clean & RepoBench v1.1 (`1,000` Steps = `8.19M` Tokens)

Source: `V2/output/scale_12l_1000step/summary.json`.

| Metric (`12L, d=768, SwiGLU 2048`) | **ORBN v2 `12L` (`bspline`)** | **ModernGPT `12L`** | Delta |
|---|---:|---:|---:|
| **`valid_8k` PPL** (in-dist) | **`19.57`** | `20.26` | **`-3.4%`** |
| **`valid_16k` PPL** (`2×` OOD) | **`11.19`** | `11.84` | **`-5.5%`** |
| **`8K–16K` OOD bin PPL** | **`8.60`** | `9.05` | **`-5.0%`** |
| **Identifier reuse `val8K`** (`4K–16K` dist) | **`1,084`** (`495`) | `1,311` (`591`) | **`-17.3%`** (`-16.2%`) |
| **Identifier reuse `val16K`** (`4K–16K` dist) | **`414`** (`587`) | `509` (`685`) | **`-18.7%`** (`-14.3%`) |
| **RepoBench v1.1 `in_file` PPL** | **`48.50`** | `50.42` | **`-3.8%`** |
| **RepoBench v1.1 `cross_file_first` PPL** | **`68.70`** | `72.29` | **`-5.0%`** |
| **RepoBench v1.1 `cross_file_random` PPL** | **`82.44`** | `86.23` | **`-4.4%`** |

ORBN v2 `12L` sweeps **all 10 metrics** (including `cross_file_random`). Matched 16-batch `val8K` / 10-batch `val16K` / RepoBench ablations confirm both mechanisms contribute: zeroing fine refinement (`coarse_only`) raises `val8K` `19.57 → 19.84` (`ΔNLL = +0.014`), `val16K` `11.19 → 11.33` (`ΔNLL = +0.012`), and `cross_file_random` `82.44 → 83.53` (`+1.09` PPL); masking far levels `ℓ ≥ 3` (`no_far_levels`) degrades `val8K` to `24.49` (`ΔNLL = +0.224`), `val16K` to `15.40` (`ΔNLL = +0.319`), and `cross_file_random` to `94.13` (`+11.69` PPL).

#### 4b. `12L` Training Speed & VRAM Crossover (`8K → 196K`, `ckpt=True`, BF16)

Sources: `V2/output/scale_12l_triton_speed.json` (Fused Triton Tensor-Core B-spline engine vs Pure PyTorch vs FlashAttn-2) and `V2/output/scale_12l_speed.json`.

| Seq Len `N` | **ORBN v2 `12L` (Triton)** | ORBN v2 `12L` (Pure PyTorch) | ModernGPT `12L` FlashAttn-2 | Triton / PyTorch | **Speedup vs FlashAttn-2** |
|---:|---:|---:|---:|---:|---:|
| `8,192` | **`22,829 tok/s`** (`359 ms`, `2.08G`) | `9,780 tok/s` (`838 ms`, `4.75G`) | `36,130 tok/s` (`227 ms`, `1.77G`) | `2.33×` | `0.63×` |
| `16,384` | **`22,738 tok/s`** (`721 ms`, `3.52G`) | `11,971 tok/s` (`1,369 ms`, `3.70G`) | `27,328 tok/s` (`600 ms`, `2.18G`) | `1.90×` | `0.83×` |
| **`32,768`** | **`21,862 tok/s`** (`1.50 s`, `4.89G`) | `11,122 tok/s` (`2.95 s`, `5.30G`) | `17,543 tok/s` (`1.87 s`, `3.52G`) | `1.97×` | **`1.25×` faster** |
| **`65,536`** | **`21,161 tok/s`** (`3.10 s`, `6.61G`) | `10,483 tok/s` (`6.25 s`, `7.30G`) | `10,320 tok/s` (`6.35 s`, `6.35G`) | `2.02×` | **`2.05×` faster** |
| **`98,304`** | **`18,498 tok/s`** (`5.31 s`, `9.53G`) | `10,021 tok/s` (`9.81 s`, `10.08G`) | `7,484 tok/s` (`13.13 s`, `9.17G`) | `1.85×` | **`2.47×` faster** |
| **`131,072`** | **`20,736 tok/s`** (`6.32 s`, `12.43G`) | `10,472 tok/s` (`12.52 s`, `13.24G`) | `5,728 tok/s` (`22.88 s`, `12.00G`) | `1.98×` | **`3.62×` faster** |
| **`196,608`** | **`17,318 tok/s`** (`11.35 s`, `18.43G`) | `4,549 tok/s` (`43.22 s`, `19.53G`) | `4,002 tok/s` (`49.12 s`, `17.66G`) | **`3.81×`** | **`4.33×` faster** |

With `triton_octree.py` active (`use_triton=True`, automatic fallback to pure PyTorch when unavailable), `12L` ORBN v2 stays nearly flat at `21K–23K tok/s` from `8K → 128K`, **crosses FlashAttention-2 before `32K`**, matches FlashAttn-2 VRAM within `~3%` (`12.4G` vs `12.0G` at `128K`), and reaches **`4.33×` faster training at `196K`** natively on a single 24 GB RTX 4090.

#### 4c. `12L` CUDA-Graphed Streaming Decode (`8K → 512K`)

Source: `V2/output/scale_12l_speed.json`. Fixed ring-buffer cache up to **1,048,576 tokens**: **`93.5 MB`** (`bf16`) / **`186.9 MB`** (`fp32`).

| Context `N` | **ORBN v2 `12L` Graph `fp32`** (`186.9 MB`) | **ORBN v2 `12L` Graph `bf16`** (`93.5 MB`) | ModernGPT `12L` KV Eager (ms/tok / Cache) | Speedup (`GPT / v2`) | Cache Reduction |
|---:|---:|---:|---:|---:|---:|
| `8,192` | **`3.24 ms`** (`309 tok/s`) | **`3.18 ms`** (`314 tok/s`) | `12.30 ms` / `302 MB` | `3.9×` | `3.2×` |
| `65,536` | **`3.23 ms`** (`309 tok/s`) | **`3.21 ms`** (`311 tok/s`) | `30.83 ms` / `2,416 MB` | **`9.6×`** | `25.9×` |
| `131,072` | **`3.23 ms`** (`309 tok/s`) | **`3.14 ms`** (`319 tok/s`) | `57.51 ms` / `4,832 MB` | **`18.3×`** | `51.7×` |
| `262,144` | **`3.17 ms`** (`316 tok/s`) | **`3.19 ms`** (`313 tok/s`) | `111.71 ms` / `9,664 MB` | **`35.0×`** | `103.4×` |
| **`524,288`** | **`3.23 ms`** (`309 tok/s`) | **`3.20 ms`** (`312 tok/s`) | `216.88 ms` / `19,327 MB` | **`67.7×`** | **`206.8×`** |

**Export-time low-rank fine-cache compression (`fit_fine_subspace_bases`):** Projecting the fine refinement residual into its top-$r$ per-chart SVD subspace (`ORBNv2CUDAGraphDecoder(..., fine_proj_u=bases)`) compresses the `12L` BF16 1M-token ring cache from `93.5 MB` down to **`33.3 MB`** (`r=16` uniform, **`580.6×` smaller** than `12L` GPT at `512K`, `3.40 ms/tok`, `100%` top-1 match at 2K, `ΔNLL_8K = -0.00022`, `RepoBench cross_file_random = 82.30`) or **`24.9 MB`** (`r=8` on `L1..L11`, `r=24` on `L0`, **`775.2×` smaller**, `3.27 ms/tok`).

---

### 5. Natural Language (`PG-19` `256K+` Full Books): `1K` vs `256K` Efficiency & `256×` Zero-Shot Extrapolation

Strictly matched `4L, d=384` runs (`400` steps × `262,144` tok/step = **`104.86M` tokens** per arm) on `300` single PG-19 books (`≥ 262,144` tokens each), evaluated on `4` held-out full `256K` novels (`1.05M` eval tokens). Sources: `V2/output/pg19_256k_efficiency/summary.json` and `curriculum_1k_to_256k.json`.

| Arm (`4L, d=384`, `104.9M` tok) | Non-Emb | `val_1K` PPL | `val_16K` PPL | `val_64K` PPL | **`val_256K` PPL** | `64K–256K` bin | Train Time / Speed / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ORBN-1K` (`ood_gate_decay=0.25`, default)** | `6.11M` | **`93.68`** | **`110.28`** | **`120.47`** | **`94.16`** | **`87.0`** | `22.4m` (`78.1K tok/s`) / `5.68G` |
| `ORBN-1K` (legacy `ood_gate_decay=1.0`) | `6.11M` | `93.68` | `200.81` | `677.93` | `1,957.96` | `2,636.1` | `22.4m` (`78.1K tok/s`) / `5.68G` |
| `ORBN-256K` (from scratch, `B=1 × 256K`) | `6.21M` | `270.11` | `264.19` | `275.38` | `231.30` | `214.9` | `~38.1m` (`45.9K tok/s`) / `10.16G` |
| `ModernGPT-1K` (`RoPE 500k`, FlashAttn-2) | `7.08M` | `94.36` | `210.89` | `281.64` | `296.59` | `289.4` | `12.1m` (`144.4K tok/s`) / `5.56G` |

**Key takeaways:**
- **Natural-language generalization:** At matched `1K` training (`104.9M` tok), `ORBN v2` (`6.11M` non-emb) beats `ModernGPT` (`7.08M` non-emb, `+15.8%` larger) on PG-19 (`93.68` vs `94.36` PPL in `5%` fewer tokens).
- **Why `ood_gate_decay=0.25` is now the default:** Without OOD damping (`1.0`), evaluating `256×` past training length (`1K → 256K`) sums 8 un-damped OOD levels and blows up to `1,957.96` PPL. With geometric decay `0.25^(ell - L_max + 1)` (total OOD weight bounded by `1/3`), the exact same `1K`-trained checkpoint achieves **`94.16` PPL at `256K`** (**`3.15×` lower PPL than `ModernGPT-1K` `296.59`**), and slightly edges out hard cutoff `0.0` (`94.16` vs `94.19`, `64K–256K: 87.0` vs `87.2`) while preserving exact 6-path parity (`fwd=7.15e-7`, `grad=5.59e-9`, `graph=5.96e-7`).
- **Curriculum beats from-scratch `B=1 × 256K`:** Training from step 0 on single `256K` books starves document gradient diversity (`val_1K = 270.11` vs `93.68`). High-diversity short/medium pretraining (`4K–16K`) followed by multi-book long-context extension (`4–8` books accumulated/step) achieves the lowest PPL per GPU-hour.
- **1M-token streaming stress test (`RTDR`, `V2/benchmarks/run_rtdr_benchmark.py`):** `6L` ORBN v2 processes a full **`1,048,576`-token** autoregressive trace in **`11.7–11.9 s` (`~89K tok/s`) at flat `2.34 GB` VRAM** (vs `54.8–66.0 s` / `10.44 GB` at `512K` for `6L` ModernGPT, which times out at `1M`) and degrades gracefully past training length (`100% @ 4K → 97% @ 16K → 81% @ 64K → 44% @ 256K → 25% @ 1M` vs RoPE collapse at `16K–64K`), while exact single-needle `1M` lookup remains an open challenge shared across continuous fixed-state architectures.

---

## Running Tests & Benchmarks

```bash
# Core causality, disjoint partition, length invariance, fused & dial parity (9 tests)
python V2/tests/test_orbn_v2.py

# Streaming prefill, chunked prefill, stream_advance, low-rank & CUDA Graph parity (8 tests)
python V2/tests/test_streaming_decode.py

# 512 -> 128K training scaling curve vs ModernGPT
python V2/benchmarks/benchmark_scaling.py

# 1K -> 512K decode latency & cache VRAM vs ModernGPT KV-cache
python V2/benchmarks/benchmark_decode.py

# 1,000-step 8K -> 16K CodeParrot-Clean + RepoBench v1.1 comparison
python V2/benchmarks/run_codeparrot_1000step.py

# 1,000-step geometric scaling dial ablation (charts, B-spline, 3-tier 125)
python V2/benchmarks/run_dial_ablation.py

# 12L (112M) GPT-2 Small scale quality & 8K -> 128K / 512K speed benchmarks
python V2/benchmarks/run_scale_12l.py
python V2/benchmarks/benchmark_12l_speed.py
```
