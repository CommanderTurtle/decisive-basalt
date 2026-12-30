<p align="center"><img width="400" height="auto" alt="spongegar-long-cropped" src="https://github.com/user-attachments/assets/65661034-8b44-4cf9-a283-0e1bde0c719a" /><br>which basalt</p>

#### `sm120` — Nvidia Blackwell, following [jesdga95/basalt](https://github.com/jesdga95/basalt)
```bash
git clone --branch feat/parallel-decision https://github.com/CommanderTurtle/decisive-basalt
```

#### `sm120` — Version 1 Archive Branch
```bash
git clone --branch 876e47e-feat/parallel-decision https://github.com/CommanderTurtle/decisive-basalt
```

#### `sm89` — Nvidia Lovelace, following [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)
```bash
git clone --branch sm_89-feat/parallel-decision https://github.com/CommanderTurtle/decisive-basalt
```

#### `sm86` — Nvidia Ampere, following [dunkman/basalt-ampere](https://github.com/dunkman/basalt-ampere)
```bash
git clone --branch sm_86-feat/parallel-decision https://github.com/CommanderTurtle/decisive-basalt
```

<h3 align="center">
  Jev Docs: <p><a href="https://docs.typesafe.ai/introduction">https://docs.typesafe.ai/introduction</a></p>
</h3>

<h3 align="center">
  Spotlight announcement: <p><a href="https://stencil.so/blog/spotlight">https://stencil.so/blog/spotlight</a></p>
</h3>

---

<h3 align="center">
  <a href="https://github.com/thecodacus/decision-playground">Playground by thecodacus</a>
</h3>

<h3 align="center">
  <a href="https://github.com/CommanderTurtle/jevinfer">In house playground (WIP)</a>
</h3>
  <p align="center">(feel free to PR new game ideas)</p>


<details><summary>Harness Docs</summary>

### Docs Pages:

- [Jev developer guide](docs/configuration/decisions.md)
- [System One examples](docs/configuration/decisions/system-one.md)
- [Spotlight ranking](docs/configuration/spotlight.md)
- [Spotlight Tests](https://github.com/CommanderTurtle/decisive-basalt/blob/science/README.md)

---

- (`./agent/skills/systemone-judge/SKILL.md`): [SKILL.md](https://github.com/CommanderTurtle/decisive-basalt/blob/science/skills/systemone-judge/SKILL.md)
- (`./agent/skills/stencil-rank/SKILL.md`): [SKILL.md](https://github.com/CommanderTurtle/decisive-basalt/blob/science/skills/stencil-rank/SKILL.md)

### SystemOne Harness config:

Example override for systemone's baseURL in Oh-My-Pi (`models.yml`):

```yml
  # Self-hosted System One adapter: POSTs TypeSafe judgment bodies to
  # {baseUrl}/v1/systemone. baseUrl is an origin — no /v1 suffix.
  # With vision enabled, add image to input. Send image assets with
  # TypeSafe-Danger-Zone-Images: true. See the System One examples above.
  systemone-local:
    baseUrl: http://localhost:8000
    apiKey: local-adapter
    api: typesafe
    models:
      - id: Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
        name: Qwen3.8 System One (local)
        reasoning: false
        input: [text]
        contextWindow: 262144
        cost:
          input: 0
          output: 0
          cacheRead: 0
          cacheWrite: 0
```

---

### Spotlight OMP config:

#### Run once (not all configurable from standard `/settings`:

```bash
omp config set spotlight.model <model_alias>
omp config set spotlight.url <url_of_basalt>/v1/spotlight
omp config set spotlight.timeoutMs 12000
omp config set tools.intentTracing on
```

e.g.

```bash
omp config set spotlight.model Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
omp config set spotlight.url http://localhost:8000/v1/spotlight
omp config set spotlight.timeoutMs 12000
omp config set tools.intentTracing on
```

verify: `omp config get spotlight.model` etc. should print the new values, and
`omp spot ~/.bashrc --query 'the credential export' --json` must return that model plus scores
(not `Error: spotlight HTTP 404` — only `whiskers-*` and the `parallel-2`/`jev-2` 404 were probed).

Optional, for RPC/ACP sessions: the `i` intent field is on **only in the interactive TUI and its
subagents by default**; print, RPC, ACP and SDK sessions run with it off, so those sessions send the
generic probe instead of an intent-substituted one. An explicit value overrides that per-mode default —
`omp config set tools.intentTracing true` or `PI_INTENT_TRACING=1` in the RPC launcher. Caveat: it injects
a required `i` parameter into every tool schema, so a strict ACP/RPC client that validates arguments may
need to tolerate the extra field, and it costs a few tokens per call. Not recommended if it breaks
something — the quality summary below shows the probe wording barely moves the numbers.


Final example of biased `~/.omp/agent/config.yml` :

```yml
modelRoles:
  default: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  smol: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  slow: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  plan: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  goal: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  vision: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  judge: systemone-local/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  advisor: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  tiny: vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
symbolPreset: nerd
composer:
  shape: claude
theme:
  dark: graphite
setupVersion: 3
mcp:
  renderMarkdownResults: true
defaultThinkingLevel: xhigh
proseOnlyThinking: false
telemetry:
  otlpExportEnabled: false
exa:
  enabled: false
update:
  auto: false
dev:
  autoqaConsent: denied
task:
  maxConcurrency: 4
  enableLsp: true
display:
  subagentLivePreview: true
advisor:
  enabled: true
edit:
  mode: sloppy
spotlight:
  url: http://localhost:8000/v1/spotlight
  model: Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
  thinking: high
  timeoutMs: 12000
  experiment:
    enabled: true
    tools: [ "*" ]
tools:
  intentTracing: true
act:
  enabled: on
```

#### Load-bearing env value: the credential

omp will not rank without a Stencil credential even when `spotlight.url` points at a local adapter;
any non-empty value passes the gate and the adapter ignores it. Verified 2026-12-20: without it a
session prints `No Stencil credential: Spotlight ranking is off…` and every ranking journal row reads
`failureCauses: {"no_credential": 1}`.

```bash
# >>> omp spotlight (local basalt adapter) >>>
# omp will not rank without a Stencil credential even when spotlight.url points
# at a local adapter; any non-empty value passes the gate and the adapter
# ignores it. Verified 2026-12-20: without it a session prints
# "No Stencil credential: Spotlight ranking is off…".
export STENCIL_API_KEY=local-adapter
# <<< omp spotlight <<<
# Above the interactive guard so `bash -lc`/ssh builds inherit it too. Some bashrc's have this:
# e.g. of a common guard below
# If not running interactively, don't do anything else (leave this above the rc source)
# [[ $- != *i* ]] && return
```

**Keep that block above the interactive guard**, or non-interactive shells never see it:

Verify without restarting anything:

```bash
bash -lc 'echo $STENCIL_API_KEY'                 # must print it
systemctl --user show-environment | grep STENCIL  # must print it, for GUI launches
```

Then confirm the real effect from the journal: `spotlight:shape` rows should read `calls: 1,
failures: 0` with nonzero `spotlight_ms`, not `no_credential`.

### Spotlight FAQ at [./docs/configuration/spotlight.md#faq](./docs/configuration/spotlight.md#faq)

</details>

---

<details><summary>Additional Optional Tools and Resources</summary>

<br>

- [firebending mcp](https://github.com/CommanderTurtle/firebending) — MCP Server framebuffer for plenty of Jev Action. Including BBOX & Computer-Use
- [vox MV3 Extension](https://github.com/CommanderTurtle/vox) + [translation httpd](https://github.com/CommanderTurtle/mm-tools/tree/main/translate/jev-httpd-only) — Chrome extension + Server for routing Jev translations

</details>

---

<details><summary>click to expand upstream readme</summary>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ampere-lockup-dark.png"><img src="assets/basalt-ampere-lockup-light.png" alt="Basalt-Ampere (sm_86 / sm_80)" width="520"></picture></p>

**Basalt-Ampere** is the community NVIDIA Ampere (`sm_86` — RTX 3090, RTX 3080, RTX A4000/A6000, etc., and `sm_80` — A100 / A30) fork of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`main`, synced through `v0.12.0-ada.1`), built on upstream [Basalt](https://github.com/jesdga95/basalt). It is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4.1-flash**, **DFly2.1**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5** — every model family builds cleanly under `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all` (and `-DCMAKE_CUDA_ARCHITECTURES=80` for A100/A30). It runs on an NVIDIA Ampere (`sm_86`/`sm_80`) or Ada Lovelace GPU (`sm_89`, RTX 40-series) on Linux and Windows x64, with what does not fit in VRAM (the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs.

Thanks to **Sudoeste** for suggesting publishing standalone `sm_86` as its own fork!

<p align="center"><img src="docs/img/frontend-ampere.gif" alt="Basalt-Ampere v0.11.0 web UI streaming live on RTX 3090" width="760"></p>

Ampere (`sm_86`) issues and benchmarks: [dunkman/Basalt-Ampere Issues](https://github.com/dunkman/Basalt-Ampere/issues) · [Ampere Benchmarks](docs/ampere-benchmarks.md) · [Sponsor Basalt-Ampere](https://github.com/sponsors/dunkman). Ada (`sm_89`) fork: [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). Upstream project: [basaltllm.com](https://basaltllm.com) and [Discord](https://discord.gg/HMakYWw9G6).

## RTX 3090 (24 GB, `sm_86`) Benchmarks: `llama.cpp` vs. Basalt-Ampere

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ampere-bench-dark.png"><img src="assets/ampere-bench-light.png" alt="RTX 3090 Qwen4-35B-A3B Benchmarks: llama.cpp vs Basalt-Ampere" width="760"></picture></p>

Measured standalone on a single NVIDIA RTX 3090 (24 GB) running **Qwen4-35B-A3B** (65K context, `--vision dynamic` enabled on Basalt-Ampere; `llama.cpp` ran without mmproj loaded):

| Model Quant | Engine | Decode Avg | Think Decode | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

- **Peak coding throughput:** `UD-IQ3_XXS` reaches **301 t/s** on coding prompts with DFlash 2 while staying 100% resident in 24 GB VRAM alongside 65K context and dynamic vision.

### `v0.12.0-ampere.2` Multi-Model Benchmarks on Single RTX 3090 (24 GB, `sm_86`)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ampere-models-dark.png"><img src="assets/ampere-models-light.png" alt="RTX 3090 v0.12.0-ampere.2 Multi-Model Benchmarks" width="760"></picture></p>

Standardized cold runs with `basalt-bench --community` (`community-1` preset, 64K context, `--kv int8`) on a single RTX 3090 (400 W, driver `595.112.07`, CUDA 13.5, AVX2 host with 62 GiB RAM; exact JSON rows in [docs/ampere-community/runs/](docs/ampere-community/runs/) and live on the [Community Benchmark Dashboard](https://dunkman.github.io/Basalt-Ampere/bench/)):

| Model / Pack | Loaded | 16K Prefill | 64K Prefill | `conv` Decode | `struct` Decode | `prose` Decode | Accept (`conv` / `struct`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B `NVFP4`** *(DFlash 2, 100% VRAM)* | 16.3 GiB | **3,213 t/s** | **2,826 t/s** | **148 t/s** | **791 t/s** | **93 t/s** | 23.1% / 95.9% |
| **Mistral 5 Nano `MXFP4`** *(MTP, 24 GB VRAM + RAM)* | 52.0 GiB | **2,509 t/s** | **4,316 t/s** | **162 t/s** | **674 t/s** | **172 t/s** | 48.0% / 96.4% |
| **Qwen4-35B-A3B `NVFP4`** *(DFlash 2)* | 31.4 GiB | **3,271 t/s** | **5,542 t/s** | **260 t/s** | **548 t/s** | **208 t/s** | 59.3% / 92.1% |
| **Qwen4-35B-A3B `STQ-4.000bpw-24GB`** *(DFlash 2)* | 31.5 GiB | **3,087 t/s** | **7,450 t/s** | **230 t/s** | **448 t/s** | **182 t/s** | 61.9% / 94.0% |
| **Qwen4-35B-A3B `UD-Q4_K_M`** *(DFlash 2, VRAM + RAM)* | 37.3 GiB | **5,511 t/s** | **6,854 t/s** | **205 t/s** | **417 t/s** | **175 t/s** | 57.4% / 91.9% |

- **More Ampere (`sm_86` / `sm_80`) benchmarks:** See [docs/ampere-benchmarks.md](docs/ampere-benchmarks.md) for full run details, Mistral 5 Nano warm-decode/high-RAM numbers, and how to submit runs from 3080 / 3090 / A4000 / A6000 / A100 cards.
- **Ampere (`sm_86` / `sm_80`) notes & highlights:**
  - Standard GGUF-converted packs (`UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-Q4_K_M`, `Q8_0`, etc.), NVFP4 (`fp4_dense` / `moe_fp4` via per-row symmetric int8 `m16n8k32` tensor cores), official NVFP4 `hc_fp8` packs (BF16 materialisation + `e4m3::mma_scaled`), STQ-Trellis (`v8`) packs, FP8 prefill, and `mxfp8` MoE experts (including column-major `W_down` and ranged prompt passes) are all supported on Ampere.
  - **`v0.12.0-ampere.2` highlights:** Fixes Qwen4 16K/64K prefill speed on 3–6 MiB L2 RTX 30-series cards (`+21%` GPU prefill on RTX 3090 by skipping L2 HC slicing when weights exceed L2, #182), restores Qwen4 i-quant down tail formats (`+22%` decode on `UD-IQ3_XXS`, #181 / Basalt-Ada #303), restores streamed hybrid K8V4 (`--kv k8v4 --kv-resident`, #180), fixes `Dockerfile` to pass `CUDA_ARCH=86` again (#179), ports 12 post-`v0.12.0` crash, grammar, `--loop`, and LoRA fixes from Basalt-Ada (#175), adds exact `Q6_K` two-stage rescoring (#176), Mistral 5 MTP FP8 KV rows (#167), lone-surrogate log stream fix (#162), and dashboard polish (#177).
  - **`v0.12.0-ampere.1` highlights:** Synced with upstream Basalt `v0.12.0` and `KurrynDev13/Basalt-Ada` `v0.12.0-ada.1` — adds LoRA and control-vector `--adapter` support, **Hy4.1-flash** and **DFly2.1** models (including `Q1_0` experts), `--kv-resident host/auto` for Muse Glimmer 1.5 and Mistral 5 Nano, Qwen4 tool-call grammar/parser hardening (#142), `f16_gemm` gated to `sm_89+` to restore RTX 3090 prefill speed (#143), resident NVFP4 prefill fix (#148), `< sm_89` `hc_bf16` scratch allocation & `tap_bf16` fixes for `hc_fp8` packs, and `serve/` status/dialect stability fixes.
  - **`v0.11.0-ampere.4` highlights:** Synced with `KurrynDev13/Basalt-Ada` `v0.11.0-ada.4` — per-row symmetric int8 `m16n8k32` NVFP4 MoE & dense prefill (2.6× faster 16K prefill on Muse Glimmer 1.5 NVFP4), QSA prompt union & LPTune adapter support, `f16_gemm` prefill, DeepSeek-V4.1-Flash BF16 index scoring, NVFP4 KV cache, and column-major MXFP4 + ranged rebase support in pre-`sm_89` `moe_mxfp8` (2.3× faster Mistral 5 Nano decode & +64% 16K prefill on RTX 3090), while gating `sm_89`-only FP8 flat batches cleanly.
  - **`v0.11.0-ampere.3` highlights:** Mistral 5 Nano long-prompt corruption fix (#120), sampled top-k barrier fix (#111), stale expert & peer/TP2 fixes (#88, #89, #91, #110, #115), and restored GGUF converter + MTP-block handling (#127); Muse Glimmer INT8 NVFP4 prompts (#121), shared decode-attention cache tiles (#122), and converter `write_pack` fix (#95); Qwen4/Ampere kernel speedups — register-friendly 7–8 row hyper-connection reads (#125), E2M1 byte-permute decode (#117), FP8 prompt staging (#116), MXFP4 single-pass prefill (#114), NVFP4 256-row down tiles (#92), EXL3 direct tile reads (#118), looped-window step indexing (#113), `--kv-resident` slot fixes (#90), and verifier staging caps (#109); v2 config validation for boolean values on value-taking engine flags (#130); and SLSA build provenance attestations on release archives (#128).
  - Hardware-only FP8/FP4/TMA/cluster fast paths remain gated to Ada/Blackwell (`sm_89+`/`sm_120+`), with fast software/FP16/BF16/int8 tensor-core paths on Ampere.
  - For mixed Ada/Blackwell main GPU + Ampere peer tiers, build with `-DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_AMPERE=ON` (also upstream in `KurrynDev13/Basalt-Ada`).
  - The **`ampere-sm86`** branch is the default branch of this repo; **`main`** stays synced to upstream `KurrynDev13/Basalt-Ada`.

## What Basalt-Ada & Basalt-Ampere Add Over Upstream

- **Standalone `sm_86` (Ampere) & native `sm_89` (Ada) CUDA kernels:** `hc_fused` `cp.async` fast paths, NVFP4 FP16-MMA / MMQ prefill, wide `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` decode, `Q6_K` AVX2 CPU offload, and `Q4_1`/`Q4_0` PLE table decode.
- **Hybrid `k8v4` paged KV streaming:** `--kv k8v4 --kv-resident` to fit long context on 8 GB to 16 GB cards.
- **MTP expert LRU cache:** RAM-backed MTP experts with a hot VRAM LRU cache on `<= 16 GiB` GPUs.
- **Memory trim (`POST /v1/trim` & `TRIM`):** Working-set and conversation trim command plus trim-before-stop grace window at RAM critical on Windows.
- **Legacy pack backfill (`--legacy-pack`) & converter guards:** `tools/convert/convert.py --legacy-pack`, `--compat-bf16` Q8_0 projections, `--ignore-meta`, and `dflash2/data` compatibility.

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Ampere GPU (`sm_86` RTX 30-series / RTX A-series, or `sm_80` A100 / A30) or Ada Lovelace GPU (`sm_89`, RTX 40-series) ([platforms](docs/platforms.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start (Ampere `sm_86` / `sm_80`)

Either unpack a prebuilt archive (`linux-x64` / `windows-x64` for `sm_86`, or `linux-x64-sm80` for A100/A30) from a
[Basalt-Ampere release](https://github.com/dunkman/Basalt-Ampere/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
cd basalt-v0.12.0-ampere.2-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12+ if the machine has none
```

Or build from source (use `-DCMAKE_CUDA_ARCHITECTURES=80` for A100/A30), which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/dunkman/Basalt-Ampere && cd Basalt-Ampere
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-vision
                                        # Windows: from an x64 VS 2022+ Developer prompt ([platforms](docs/platforms.md#building-on-windows))
                                        # -DBASALT_MODELS is required: all, or specific models such as -DBASALT_MODELS=qwen4exp
```

Optional, to build only specific models (or use `80` for `sm_80` A100/A30, or `89 -DPEER_AMPERE=ON` for an Ada main card + Ampere peer tiers):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp,mistral5
cmake --build build
```

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time (`cublas64_13.dll` and `cublasLt64_13.dll`) — either install the CUDA 13 toolkit, or run
[`tools/get-cublas.ps1`](tools/get-cublas.ps1) (bundled in Windows archives starting with `v0.11.0-ampere.5`) to fetch
and SHA-256-verify them directly from NVIDIA's redistributable archive into `bin\`:

```powershell
.\tools\get-cublas.ps1
.\bin\basalt.exe doctor
```

On Linux:

```sh
bin/basalt doctor
```

If you serve from a config file, run `bin/basalt doctor --config basalt_config.json` with the same file.
This checks the configured host, port and model paths. A bare `doctor` checks the default port 8080.

This example uses one Ampere card. From the Basalt-Ampere folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Support

If Basalt-Ampere keeps your RTX 30-series, A-series, or A100 cards running fast, you can support ongoing maintenance and hardware testing via [GitHub Sponsors](https://github.com/sponsors/dunkman).

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Basalt-Ampere contributors:** [dunkman/Basalt-Ampere contributors](https://github.com/dunkman/Basalt-Ampere/graphs/contributors).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune:** [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

Thank you to everyone who has contributed or sponsored [Basalt-Ampere](https://github.com/sponsors/dunkman) and upstream [Basalt](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).

</details>
