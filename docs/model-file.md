# The .basalt model file

A model is one file. It holds everything the engine, the server and the vision sidecar load: the weights, the
tokenizer and chat template, the MTP drafter, the expert profile, the 8-bit hyper-connection copies, the vision
projector, and the default sampling. It carries no engine flags: those come from `--config` or the command line.

The layout diagram is in the [README](../README.md#models).

- **Layout:** a 64 KiB header (magic `BASALTMF`, version, a table of up to 511 named sections, each with its offset,
  size and SHA-256), then the sections, each aligned to 2 MiB so it can be memory-mapped or read with `O_DIRECT`.
- **Sections:** `meta` (JSON: geometry, the source GGUF metadata, every tensor's type, shape and offset,
  sampling, provenance and license), `tokenizer/*`, `dense`, `experts` and `experts.layout` (the routed
  experts, laid out per layer), `gguf` (every non-expert source tensor), `mtp/*` (the drafter), `profile`, `hc8` and
  `vision/*`. The authoritative description is [include/basalt/core/model_format.hpp](../include/basalt/core/model_format.hpp).
- **Main weights:** the converter copies quantized experts and PLE rows byte for byte. `--compat-bf16`
  converts small projections for v1 and records the changes in `meta`. The NVIDIA NVFP4 pack keeps
  NVIDIA's NVFP4 experts bit for bit and quantizes its dense tensors once
  from BF16 ([below](#nvfp4-pack)).

## Flash Next: split GGUF with embedded MTP

Run from the pinned v1 checkout. Keep the numbered files together. Select one vision projector
and the n-gram table for **the same posttrain**. Substitute the filenames below:

```sh
python3 tools/convert/convert.py \
    --gguf MODEL-00001-of-00006.gguf --ple MODEL-PLE-Q8_0.gguf \
    --mmproj MMPROJ-BF16.gguf --compat-bf16 --out MODEL.basalt --dry-run
```

Check for `48 layers`, `PLE Q8_0` and `MTP yes`. Repeat without `--dry-run` to write the pack.
This checks file sizes and headers, not the values or provenance of the weights.

- Give only shard 1. Omit `--ple` if the numbered shards already contain the table.
  The converter splits fused projections at row boundaries; the original GGUFs stay untouched.
- Prefer BF16 for a direct copy. An F16 vision projector is converted once during packing.
- The final next-n block becomes the native drafter. Its projections follow v1's mixed precision
  layout and its experts use Q2_0. Requantizing a Q4_0 draft expert is lossy. For an external
  BF16 draft source use `--mtp-source`; to deliberately drop the draft block use `--no-mtp`.
- `--sections-from` replaces the drafter, vision and profile together. Use it only when those
  are the sections you want. A matching vocabulary alone cannot establish matching weights.

Other input combinations:

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--profile FILE] [--hc8 FILE] [--compat-bf16] [--name NAME]
```

`python3 tools/convert/convert.py --help` describes every input.

For Flash Next [speech input](audio.md), add `--audio AUDIO.gguf` alongside the vision projector.
The resulting file includes `audio/mmproj`; the server detects it automatically.

## Replace the Flash Next n-gram table

Use the same trained table at the desired precision, either in a GGUF or inside a single-file v1 or v2 pack.
Check the types, dimensions and byte difference with `--dry-run`; omit it to write a new v1 pack:

```sh
python3 tools/convert/convert.py --splice BASE.basalt --ple TABLE.gguf --out NEW.basalt --dry-run
python3 tools/convert/convert.py --splice BASE.basalt --ple DONOR.basalt --out NEW.basalt
```

Both donor types work with either command. The converter copies the encoded rows and keeps all other weights
byte for byte. Allow space for the full new file. Matching lookup settings alone cannot establish the same
posttrain. For Qwen4-35B or a modern base pack, use the [compact converter](compact.md#replace-a-qwen-n-gram-table).

## Packs

A pack you convert yourself from a GGUF, without the official files' expert profile, hc8 copies and tuned drafter, will be significantly slower than the official `.basalt` files. How precision is handled and how quality is measured: [precision](precision/index.md).

## NVFP4 pack

The official NVFP4 file is NVIDIA's NVFP4 checkpoint
([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4), revision `fc694b54`)
with the dense projections stored as 6-bit Q6_K instead of 8-bit Q8_0, which takes the tensor-core dense path in
decode. The per-tensor breakdown and its quality are on the Hugging Face card.

Basalt's converter reads NVIDIA's safetensors directly (`convert.py --checkpoint`). It moves each expert's NVFP4 codes
and scales into Basalt's blocks without changing a bit, quantizes each dense projection once from BF16, folds the "+1"
of the norm weights into F32, puts the GDN value heads in the order the engine reads them, and writes the metadata and
tokenizer from NVIDIA's `config.json`, tokenizer files and model card. `meta.checkpoint` records each step.

Build either variant yourself from NVIDIA's checkpoint. The base pack supplies only the drafter, vision projector and
expert profile (and its `hc8` copies if it has any), copied byte for byte. The official file takes them from
UD-Q4_K_XL, which has no `hc8`, so the engine makes the hyper-connection copies from NVIDIA's weights; use a base
without `hc8` for the same result. The base's vocabulary must be NVIDIA's:

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE` replaces the dense part of the drafter copied from the base with a tuned layer. The file is the raw
bytes of the `mtp/dense` section of an official IQ3_S, IQ3_XXS or Q2_0 pack (for example
`ModelFile(path).read("mtp/dense")` from `tools/convert/model_file.py`); its size must match the base's section, and the
converter records its SHA-256 in `meta.mtp.dense` with the tuning `self_distilled`. Add it to either command:

```sh
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --mtp-dense tuned-mtp-dense.bin \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

The output is about 122 GiB (the 8-bit variant 123 GiB). How NVFP4 is computed on each tier:
[precision](precision/index.md).
