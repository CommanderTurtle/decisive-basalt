# Live dictation

Use an [audio-equipped pack](../audio.md) on the usual Basalt server. Run `python3 -m pip install -r requirements.txt`
in the checkout to install the WebSocket dependency. No separate speech service is needed.
For a finished file, use [HTTP uploads and SSE](../audio.md#long-recordings-and-dictation)
instead: long uploads give the encoder context on both sides of a continuous-speech cut.

## Microphone to stdout

Save this example as `mic.py` and pipe raw PCM into it. It prints each **final**
transcript once on stdout. Optional Jev answers go to stderr. A second argument
can be a JSON file containing the questions below.

```python
import base64, json, os, sys, threading
from websockets.sync.client import connect

options = {"type": "session.update", "model": sys.argv[1]}
if len(sys.argv) > 2:
    with open(sys.argv[2], encoding="utf-8") as f:
        options["questions"] = json.load(f)

def record(ws):
    tail = b""
    while chunk := os.read(0, 3200):
        data = tail + chunk
        end = len(data) // 2 * 2
        tail = data[end:]
        if end:
            ws.send(json.dumps({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(data[:end]).decode()}))
    if tail:
        ws.close(1000, "incomplete PCM sample")
        return
    ws.send('{"type":"input_audio_buffer.commit","final":true}')

with connect("ws://127.0.0.1:8080/v1/realtime", proxy=None) as ws:
    for message in ws:
        event = json.loads(message)
        kind = event["type"]
        if kind == "session.created":
            ws.send(json.dumps(options))
        elif kind == "session.updated":
            threading.Thread(target=record, args=(ws,), daemon=True).start()
        elif kind == "transcription.done" and event["text"]:
            print(event["text"], flush=True)
        elif kind == "transcription.decisions":
            print(message, file=sys.stderr, flush=True)
        elif kind == "error":
            raise SystemExit(event["message"])
        elif kind == "session.done":
            break
    else:
        raise SystemExit("Disconnected before session.done")
```

Example with PulseAudio or PipeWire's PulseAudio interface, stopping after one minute:

```sh
ffmpeg -loglevel error -f pulse -i default -t 60 -ac 1 -ar 16000 -f s16le - | python3 mic.py NAME
```

For another recording source, replace the input before `-ac` with e.g. `-i clip.mp4 -vn`.
Use the served model ID from `/v1/models`. For a keyed server pass
`additional_headers={"Authorization": "Bearer " + key}` to `connect`; use `wss://` over TLS
outside loopback. The server checks the API listener, credentials, host and stream origin
before upgrading. The only query parameter is the optional `model`.

## Decisions after speech

Start Basalt with `--jev 1`, save this as `questions.json` and append `questions.json` to
the example command. Omit it to use ASR alone.

```json
{
  "question": {"type":"noul","instructions":"Is the speaker asking for an answer, even without a question mark?"},
  "unfinished": {"type":"noul","instructions":"Does the wording end mid-thought? A limit cut alone is not proof."},
  "tone": {
    "type":"choice",
    "instructions":"Classify the wording, not the person. Prefer unclear when evidence is weak.",
    "criteria":{
      "frustrated":"Explicit dissatisfaction or exasperation",
      "pleased":"Explicit approval or delight",
      "neutral":"Matter-of-fact wording",
      "unclear":"Insufficient or conflicting evidence"
    }
  }
}
```

The host model scores ordinary [System One questions](decisions.md) **after** each nonblank
transcript. Its state contains `transcript`, `duration_ms`, `active_ms`, `boundary` and,
when at least one second is active, `whitespace_terms_per_second` (split on whitespace,
divided by active seconds). This last measure depends on the language. Activity measures
signal above the gate, including background sounds. Tone describes textual cues only.

A client might hold a high `answers.unfinished.noul` turn for more speech, otherwise
route a high `answers.question.noul` to an assistant. Pick thresholds from your recordings.
To judge several turns together, concatenate their text and send it as `state` with the
same `questions` to `POST /v1/systemone`. Each live decision is independent. Listening
doesn't reserve the language model.

## Wire format

A speech-only subset inspired by [vLLM's realtime interface](https://docs.vllm.ai/en/v0.36.0/serving/online_serving/speech_to_text/).
Use JSON text messages. Wait for `session.created` before sending audio.

| Client event | Behavior |
| --- | --- |
| `session.update` | Configure before the first sample. Optional `model`, advisory `language`, `questions` and `turn_detection`. Replaces settings. Returns `session.updated`. |
| `input_audio_buffer.append` | `audio`: base64 raw signed little-endian PCM16, mono 16 kHz. Send whole samples, typically 20–100 ms, up to 2 seconds per event. Include silence for automatic cutoff. |
| `input_audio_buffer.clear` | Discard pending samples and return `input_audio_buffer.cleared`. Keeps the clock and completed turns. |
| `input_audio_buffer.commit` | Flush an active turn now. An empty commit is harmless. With `"final":true`, drain results and end with `session.done` including input `duration_ms`. |

Default automatic settings:

```json
{"type":"session.update","turn_detection":{"type":"server_vad","silence_duration_ms":500,"prefix_padding_ms":300}}
```

The energy gate measures 20 ms frames after removing DC. Three consecutive active frames
start speech. Optional `threshold` (0–1) fixes the onset RMS as a fraction of full scale
instead of estimating the idle noise. Allow 0–5000 ms of pre-roll and 1–10000 ms of quiet.
The 500 ms default is **received silence before decoding**, plus frame rounding. A stalled
sender supplies no silence. Set `turn_detection` to `null` for push-to-talk: commit delimits
the audio and the gate never trims samples. Both modes bound turns at 24 seconds. Automatic
mode prefers a short pause in the last two seconds.

Events share an integer `item_id` per turn. `input_audio_buffer.speech_started` and
`input_audio_buffer.speech_stopped` give the retained interval (`audio_start_ms`,
`audio_end_ms` from the first sample). Expect one `transcription.delta` for nonempty text,
then `transcription.done` with `text`, both timestamps, `active_ms` and `reason` (`silence`,
`commit` or `limit`). Text arrives once per completed utterance, with no interim revisions. With questions,
`transcription.decisions` follows with `model`, `answers` and `usage`. Read while sending;
the server processes turns in order.

Each connection accepts 30 minutes of samples, up to 200,000 events, within one hour.
An event is at most 96 KiB or the server payload cap, whichever is smaller. On `error`
check `code` and `message` and reconnect. A failed decision leaves the preceding transcript
valid. A disconnect drops uncommitted speech.
