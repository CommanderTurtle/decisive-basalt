<p align="center"><img width="400" height="auto" alt="spongegar-long-cropped" src="https://github.com/user-attachments/assets/65661034-8b44-4cf9-a283-0e1bde0c719a" /><br>which basalt</p>

#### `sm120` — Nvidia Blackwell, following [jesdga95/basalt](https://github.com/jesdga95/basalt)
```bash
git clone --branch feat/parallel-decision https://github.com/CommanderTurtle/decisive-basalt
```

#### `sm120` — Version 1 Archive Branch
```bash
git clone --branch 876e47e-feat/parallel-decision https://github.com/CommanderTurtle/decisive-basalt
```

The default build stays on Flash Next v1. The [optional compact build](docs/compact.md) adds a separate Blackwell binary for newer packs.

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

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for the **Qwen3.8-Flash-Next** mixture-of-experts model.
It runs on Linux and Windows with an NVIDIA Blackwell GPU (sm_120); see [platforms](docs/platforms.md) for limitations.

Experts that do not fit in VRAM live in system RAM, and optionally on a second GPU used as a peer expert tier.
A large MoE model runs on one workstation, behind an OpenAI- and Anthropic-compatible API.

**Help wanted:** have some spare compute to lend for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

## Requirements

- Linux x86-64 with AVX2 (AVX-512 is used when present), and an NVIDIA Blackwell GPU (compute capability 12.0) with CUDA 13.
- CMake 3.24 or newer, a C++20 compiler, and Python 3.10 or newer.
- Enough system RAM to hold the experts that do not fit in VRAM.

## Quick start

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4.basalt --local-dir models
```

Put your settings in `basalt_config.json`, with `model` pointing at the downloaded file:

```json
{
  "server": { "model": "models/Qwen3.8-FN-NVFP4.basalt", "gpu": "0,1", "port": 8080 },
  "engine": { "expert-cache": "auto", "prefill": "auto", "kv": "int8", "resident-experts": true }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1 by default.

## Models

<p align="center"><img src="docs/assets/basalt-format.png" alt="Inside a .basalt file" width="800"></p>

Ready-to-run packs, with the quality of each measured against Q8_0, are on
[Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt):
`Qwen3.8-FN-NVFP4`, `-UD-Q4_K_XL`, `-UD-Q5_K_XL`, `-UD-Q6_K_XL`, `-Q8_0`, `-GSQ-RCO-IQ3_S`, `-GSQ-RCO-IQ3_XXS` and `-GSQ-RCO-Q2_0` (each `.basalt`).
A model is one file: weights, tokenizer, MTP drafter, expert profile and vision projector.

## Docs

- [Configuration](docs/configuration/index.md): every setting.
- [Jev developer guide](docs/configuration/decisions.md) · [System One examples](docs/configuration/decisions/system-one.md) · [Spotlight ranking](docs/configuration/spotlight.md).
- [Running](docs/running.md): parallel requests, prompt chunks, memory floors, image input.
- [basalt-probe](docs/probe.md): measures the machine, the cold decode speed, and suggests values.
- [The .basalt model file](docs/model-file.md): the layout, and building a pack yourself (including NVFP4).
- [Platforms](docs/platforms.md): Linux and Windows requirements, the build steps and the Windows limitations.
- [Changelog](docs/changelog/index.md): what each release changed.
- [Building and testing](docs/building.md), [Precision and quality](docs/precision/index.md), [Contributing](CONTRIBUTING.md).

## Credits

- [Strata](https://github.com/Niko1221/Strata): the project Basalt forks (MIT).
- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): the model. The packs are under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE), not Basalt's MIT license.
- [unsloth](https://huggingface.co/unsloth): the UD and Q8_0 GGUFs the packs are built from.
- IST Austria DAS Lab: the GSQ-RCO quants; please cite [GSQ](https://arxiv.org/abs/2604.18556) and [RCO](https://arxiv.org/abs/2605.00649).
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4): the NVFP4 experts.
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): quantization formats and kernels extracted into `src/` (MIT, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

## License

MIT, see [LICENSE](LICENSE).

</details>
