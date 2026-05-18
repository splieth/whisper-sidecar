# transcription-server

A small HTTP service that runs Whisper, so the model is loaded once
and every client shares it.

## Architecture

```mermaid
flowchart TD
    client(["Client"])
    subgraph queue["One request at a time"]
        backend{"Configured backend"}
        fw["faster-whisper"]
        mlx["mlx-whisper"]
        openai["OpenAI API"]
    end
    filter["Hallucination filter"]
    response(["JSON response"])
    client --> |"POST /v1/transcribe"| backend
    backend --> fw
    backend --> mlx
    backend --> openai
    fw --> filter
    mlx --> filter
    openai --> filter
    filter --> response
```
