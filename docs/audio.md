# Speech input

`--audio` adds local speech recognition to a running chat model. The CPU worker runs Qwen3-ASR's own frontend,
encoder, projection and decoder. The host receives the spoken words as user text, in place of each audio part.
This works with Flash Next and alongside `--vision`. It gives the model a transcript, not acoustic features
such as tone of voice. A detached audio projection from another decoder cannot provide that alignment.

## Use an existing model

1. Install the two optional packages into the Python environment used by `basalt serve`. From a checkout
   with its usual `.venv`, run `uv pip install --python .venv sherpa-onnx==2.0.4 soundfile==0.14.0`.
   Use `uv sync --inexact` if you sync that environment again. A different interpreter can be selected with
   `basalt serve --python PATH`.
2. Extract the [Qwen3-ASR 0.6B int8 bundle](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2) locally.
   For a raw Qwen3-ASR checkpoint, [export the matching ONNX graphs](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/export.html)
   first. Use trusted local weights. The server never downloads a model.
3. Give the server the directory containing the graphs:

```sh
bin/basalt serve MODEL.basalt --audio sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
```

In a config, put `"audio": "path/to/asr"` under `server`. Relative paths there start at the config file.
Omit the option for a standard server without the extra dependencies. The recognizer starts on the first clip
and stays warm. It runs one clip at a time; a competing request gets HTTP 429. The first request includes
model load time.

## Convert once (optional)

```sh
python3 tools/convert/convert.py --audio DIR --out ASR.basalt
bin/basalt serve MODEL.basalt --audio ASR.basalt
```

An ASR-only pack goes in `--audio`, never in the chat model slot. To embed speech in a new chat pack, add
`--audio DIR` to a [GGUF or checkpoint conversion](model-file.md), then run
`bin/basalt serve MODEL.basalt --audio MODEL.basalt`. Conversions copying base sections keep the base's
audio unless a new directory replaces it. Use the converter from the same build as the server. The directory
form works across pack versions.

The converter stores the following files under `audio/`, with each graph's adjacent `.onnx.data` if present.
It prefers int8 graphs. The server materializes only these sections under `~/.cache/basalt/audio/`, keyed by
their hashes. The directory form avoids this extra copy.

```text
conv_frontend.onnx
encoder.int8.onnx or encoder.onnx
decoder.int8.onnx or decoder.onnx
tokenizer/{vocab.json,merges.txt,tokenizer_config.json}
```

## API

Transcribe without asking the chat model to repeat anything:

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav -F language=en
```

The response is `{"text":"..."}`. Add `-F response_format=text` for plain text. Omit `language` for
automatic detection, or use a supported name or code such as `French` or `fr`. Multipart accepts WAV,
MP3, FLAC and Ogg Vorbis. For JSON, replace the file field with the `input_audio` object below.

Send speech to a chat model with a user content array. Substitute the model ID from `/v1/models`
and the bare base64 of a WAV or MP3 file:

```json
{
  "model": "MODEL",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Summarize this recording: "},
    {"type": "input_audio", "input_audio": {"format": "wav", "data": "BASE64"}}
  ]}]
}
```

Use this body with `POST /v1/chat/completions`; for `/v1/responses`, use `input` instead of `messages`.
`/v1/messages` and `/v1/messages/count_tokens` also accept
`{"type":"audio","source":{"type":"base64","media_type":"audio/wav","data":"BASE64"}}`.
Token counts include the transcript. Normal chat logging and context limits apply to that text.

Clips must be 0.1 to 60 seconds, mono or stereo, 8 to 96 kHz. Each request accepts up to four user
clips totaling 25 MiB before base64 encoding. The transcription endpoint takes one file. Longer recordings
can be split at pauses and submitted in order. Clients send bytes, never file paths or URLs.
