# whisper-sidecar

A small HTTP service that runs Whisper for everything else on the
machine. Clients upload audio and get text back, so the model is loaded
once and stays warm.

It can transcribe with faster-whisper (CPU or CUDA, the default),
mlx-whisper (Apple Silicon) or OpenAI's API (needs `OPENAI_API_KEY`).
Silence is trimmed with Silero VAD before the model sees the audio, and
the usual Whisper hallucinations (subtitle credits, looping phrases) are
dropped afterwards. You can also give it names and words it tends to
mishear.

## Architecture

```mermaid
flowchart TD
    client(["Client"])
    token["Check API token"]
    limit["Check upload size"]
    subgraph queue["One request at a time"]
        vad["Silero VAD: cut out silence"]
        backend{"Configured backend"}
        fw["faster-whisper"]
        mlx["mlx-whisper"]
        openai["OpenAI API"]
    end
    filter["Hallucination filter"]
    response(["JSON response"])
    client --> |"POST /v1/transcribe"| token
    token --> limit
    limit --> vad
    vad --> backend
    backend --> fw
    backend --> mlx
    backend --> openai
    fw --> filter
    mlx --> filter
    openai --> filter
    filter --> response
```

## Setup

You need Python 3.14+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on
`PATH`.

    make install
    cp config.example.yaml config.yaml    # then pick a backend and model
    make run

    curl -F file=@voicenote.opus http://127.0.0.1:7702/v1/transcribe

The first start downloads the model and can take a while.

## API

`POST /v1/transcribe` is a multipart upload with these fields:

- `file`: the audio, in any format ffmpeg can decode.
- `bias` (optional): JSON like `{"names": [...], "words": [...]}`. It
  replaces the bias hints from the config for this request.
- `initial_prompt` (optional): text Whisper gets as context, for example
  the previous messages of a conversation.
- `backend` (optional): `openai` sends this one request to OpenAI's API,
  whatever backend the sidecar is configured with. See
  [One request through OpenAI](#one-request-through-openai).

```json
{
  "text": "Hallo Anna, wie geht's?",
  "backend": "faster-whisper",
  "model": "large-v3",
  "duration_ms": 1854,
  "filtered_reason": null,
  "vad_trimmed_ms": 420
}
```

`text` is `null` when there is nothing usable. `filtered_reason` then
says why: `silence` if the VAD found no speech, `blocklist` or
`repetition` if the output was a hallucination.

A transcription that fails is answered with `502`. If the backend is
disabled or could not be loaded, the answer is `503`.

Requests are transcribed one at a time, so concurrent uploads queue.

`GET /healthz` and `GET /v1/info` report what is loaded. `/v1/info` also
says how many requests are waiting and, if the backend could not be
loaded, why. The full schema is at `/docs`.

### One request through OpenAI

A sidecar that runs a local model can still hand single requests to
OpenAI. The client asks for it:

```
curl -X POST http://127.0.0.1:7702/v1/transcribe \
  -F file=@voicenote.opus \
  -F backend=openai
```

The audio of that request leaves the machine. The local model is not
loaded for it, and the request does not wait for local transcriptions
that are running: it only queues for the VAD. Bias hints, the VAD and
the hallucination filter apply as usual, and `backend` and `model` in
the answer name OpenAI and its model.

It needs an API key, in `transcription.openai.api_key` or in the
`OPENAI_API_KEY` environment variable of the sidecar. The model is
`transcription.openai.model`. `/v1/info` reports both, so a client can
check before it uploads:

```json
"openai": {"available": true, "model": "whisper-1"}
```

Without a key the request is answered with `503`. `backend` may also
name the configured backend, which changes nothing; any other value is a
`400`. An older sidecar ignores the field and transcribes locally, so
check for `openai` in `/v1/info` if that matters to you.

## Configuration

`config.example.yaml` documents every key. The sidecar uses the file in
`WHISPER_SIDECAR_CONFIG` if that is set. Otherwise it looks for
`config.yaml` in the working directory and then in its parents, up to
the repository root.

It reads the `transcription:` and `transcription_server:` blocks and
ignores every other top-level key. That lets it share the config file of
the application it serves.

Changes to the file apply from the next request on. Only a different
backend or model needs a restart.

`WHISPER_SIDECAR_LOG_LEVEL` sets the log level (default `INFO`).

Uploads are capped at 100 MiB (`transcription_server.max_upload_mb`).
The VAD decodes the whole clip into memory, about 230 MB per hour of
audio, so a small file with a lot of audio in it can still be expensive.

The model stays in memory for as long as the sidecar runs. Set
`transcription_server.idle_unload_minutes` to unload it after that many
minutes without a request. The next request loads it again, which takes
as long as it did at startup. `/healthz` and `/v1/info` keep reporting
backend and model in the meantime. The OpenAI backend has no model to
unload.

Without `transcription_server.api_token` there is no authentication.
With it, `/v1/transcribe` and `/v1/info` only answer requests that carry
`Authorization: Bearer <token>`; `/healthz` stays open. The token can
come from `WHISPER_SIDECAR_TOKEN` instead of the file.

The sidecar binds to `127.0.0.1` by default. The token is sent in the
clear, so leave it there and put TLS in front if other machines need to
reach it.

## Running as a launchd service (macOS)

    make service-install
    make service-status
    make service-uninstall

This installs a user job that starts at login and is kept alive. You can
set `LABEL`, `LOG_DIR`, `LOG_NAME`, `CONFIG` and `PROCESS_TYPE` on the
command line; `make help` shows the current values. If you change
`LABEL`, pass it to `service-status` and `service-uninstall` too.

launchd never rotates the two log files, so the sidecar empties one at
startup once it has grown past 10 MiB.

`PROCESS_TYPE` defaults to `Interactive`, so macOS does not throttle the
sidecar while someone waits for a transcript. Set it to `Background` if
the sidecar should yield to whatever else the machine is doing.

### Serving another application

An application that restarts the sidecar or shows its logs expects its
own launchd label and log location. Pass them to `service-install`, and
point `CONFIG` at the application's config file if it already has the
two blocks the sidecar reads:

    make service-install \
        LABEL=com.example.transcription \
        LOG_DIR=$HOME/Library/Logs/example \
        LOG_NAME=transcription \
        CONFIG=/path/to/app/config.yaml

## Development

    make check        # ruff, mypy, pytest

The tests fake the backends and never load a real model. They do need
`ffmpeg`.

    make smoke        # real models, real audio

This loads the `tiny` models, downloading them the first time, and
transcribes a clip made with `say` or `espeak-ng`.

## License

MIT, see [LICENSE](LICENSE).
