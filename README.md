# transcription-server

A small HTTP service that runs Whisper, so the model is loaded once
and every client shares it.

## Architecture

```mermaid
flowchart TD
    client(["Client"])
    subgraph queue["One request at a time"]
        backend["Whisper backend from the pipeline package"]
    end
    response(["JSON response"])
    client --> |"POST /v1/transcribe"| backend
    backend --> response
```
