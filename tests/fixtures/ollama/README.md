# Ollama fixtures

Replies of the Ollama HTTP API used by the `OllamaBackend` tests through
`httpx.MockTransport`.

Recorded on 2026-12-21 from Ollama 0.40.22 on the RTX 4090 test machine, with
one streaming request while no other model was loaded (`/api/ps` empty before
and after):

| File | Request |
|---|---|
| `version.json` | `GET /api/version` |
| `tags.json` | `GET /api/tags`, reduced to the four models of `examples/real` |
| `generate_request.json` | body of the recorded request |
| `generate_stream.ndjson` | streaming `POST /api/generate` to `mistral-small3.2` (cold load of about 20 s) |
| `ps.json` | `GET /api/ps` right after that request, model still loaded |
| `generate_not_found.json` | `POST /api/generate` for `llama3.3:70b`, which is not installed |

Constructed by hand (not recorded), in the format of the Ollama API:

| File | Case |
|---|---|
| `generate_oom.json` | HTTP 500 when a model needs more memory than is available |
| `generate_stream_thinking.ndjson` | reasoning model: `thinking` chunks before the answer |
| `generate_stream_error.ndjson` | error line in the middle of a stream (runner crashed) |

A refused connection is simulated in the tests by raising `httpx.ConnectError`.

Observed details the backend relies on:

- `/api/ps` reports the name with the tag, `mistral-small3.2:latest`, for a
  request that named `mistral-small3.2`.
- The answer `391` arrived in three chunks; the final chunk has an empty
  `response` and carries the metrics (durations in nanoseconds).
- `/api/tags` and `/api/ps` report different runners for the same model
  (`ggml` and `llamacpp`) and different sizes (file size and memory size).
