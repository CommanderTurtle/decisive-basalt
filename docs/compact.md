# Newer packs beside Flash Next

Keep using `bin/basalt` for the original Flash Next packs. The optional `basalt-compact` target
builds the selected Blackwell engines from a pinned source snapshot, with their matching server,
converter and Python environment. The two builds share neither binaries nor model formats.
Run one server at a time on the default port.

## Build

Stay on `876e47e-feat/parallel-decision`. CMake reads the exact commit in
`cmake/compact_source.cmake` from the local Git database. In a single-branch or shallow clone,
run the `git fetch` command printed by CMake if the snapshot is missing. This leaves the
v1 checkout in place. The compact build needs CUDA 13 or newer.

```sh
cmake -S . -B build-compact -DBASALT_COMPACT=ON
cmake --build build-compact --target basalt-compact --config Release
cd build-compact/compact
bin/basalt serve /path/to/MODEL.basalt --vision dynamic
```

The default selection is `qwen4exp;mistral5` (Qwen4-35B-A3B and NemoChonk). To include
Muse Glimmer, add `"-DBASALT_MODELS=qwen4exp;mistral5;museglimmer"` to the first command.
Choose just one with e.g. `-DBASALT_MODELS=mistral5`. Use a fresh build directory when the
pinned revision changes. Keep packs and configuration outside the generated source tree.

## Replace a Qwen n-gram table

From the generated `build-compact/compact` directory, use the same [PLE splice](model-file.md#replace-the-flash-next-n-gram-table)
commands for a modern Qwen4 MoE or Flash Next base. For a split pack, give part 1. For example:

```sh
.venv/bin/python tools/convert/convert.py --splice BASE.basalt --ple DONOR.basalt --out NEW.basalt --dry-run
```

## Add speech

From `build-compact/compact`, reuse a projector built from one of the [matched pairs](audio.md#build-a-model).
Use the first part for a split pack and a new output filename. This keeps the pack's own vision
and draft weights and writes one file.

```sh
.venv/bin/python tools/convert/patch_audio.py --checkpoint /path/to/MODEL.basalt \
    --audio /path/to/AUDIO.gguf --out /path/to/MODEL-speech.basalt
bin/basalt serve /path/to/MODEL-speech.basalt --vision dynamic
```

On Windows use `.venv\Scripts\python.exe`. Omit `--vision dynamic` for text-only base packs.
Check [the audio API](audio.md#use-the-audio-api) with the same short recording through both
transcription and chat. For a decoding baseline, compare the pack's default drafter with
`--spec 0` on the same prompts, context and sampling settings.
