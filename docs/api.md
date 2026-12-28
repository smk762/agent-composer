# API reference

Routes served by each service in this stack, with their auth requirements and key request fields. For connection setup and client snippets see [integration-guide.md](integration-guide.md); for environment variables see [configuration.md](configuration.md).

## Authentication

### rag-chat (`require_user`)

Routes marked **auth** below resolve a user in this order (`rag-chat/app/auth.py`):

1. `Authorization: Bearer <key>`: an API key created at `/ui/api-keys` or via `POST /api-keys`. An unknown or revoked key returns `401 Invalid API key`.
2. A Cloudflare Access JWT: the `Cf-Access-Jwt-Assertion` header, else the `CF_Authorization` cookie. rag-chat checks its signature against `https://<CF_ACCESS_TEAM_DOMAIN>/cdn-cgi/access/certs`, its audience (`CF_ACCESS_AUD`, the Access app's AUD tag), issuer and expiry, and the token's `email` claim becomes the user id. A bad token returns 401. A request other than GET, HEAD or OPTIONS also needs a non-empty `X-Requested-With` header and, if the browser sends `Origin` or `Sec-Fetch-Site`, a same-origin one, else 403 (CSRF: the browser sends the Access cookie by itself). The `Cf-Access-Authenticated-User-Email` header is never trusted alone: sent without a token it returns 401. If either setting is unset, Access tokens are refused.
3. `DEV_AUTH_BYPASS=1`: no credentials needed. The user id is `DEV_DEFAULT_USER` (default `dev@example.com`), or the `X-Dev-User` header when it names a user listed in `DEV_AUTH_USERS` (any other value is a 403). **Use this for local development only.** With it on, anyone who can reach the port is authenticated. It is ignored (an error is logged at startup) when `CF_ACCESS_TEAM_DOMAIN` or `CF_ACCESS_AUD` is set.

Otherwise the route returns `401 Authentication required`.

> **Open routes.** Every generative, cost-bearing or state-changing route needs auth: guard checks, voice synthesis, transcription, clip analysis and clone/speaker listing, every pipeline stage and `classify` (on the default model too), and every repair run and job lookup. Routes marked **open** have no auth dependency and are limited to health and status reads: `/health`, `/models`, `/api/guard/categories`, `/api/guard/policy`, `/api/voice/engines`, `/api/pipeline/status`, `GET /api/pipeline/labels`, and the HTML UI pages. The pages themselves are unauthenticated HTML shells whose own API calls (including listing, creating and revoking keys on `/ui/api-keys`) send the API key saved at `/ui/api-keys`, and behind Cloudflare Access the `CF_Authorization` cookie authenticates them too. Because `/` and `/ui` link to every app page and service dashboard, they reveal internal service names and topology; keep the UI pages behind Cloudflare Access or off any public unauthenticated tunnel.

### rag-ingest

`POST /ingest` requires HMAC request signing (`X-Timestamp`, `X-Nonce`, `X-Signature`) with replay protection. Envelope encryption is optional (`INGEST_REQUIRE_ENCRYPTION=1` requires it); its Fernet key is HKDF-derived from `INGEST_SHARED_SECRET`, separate from the HMAC key. See [Request signing](../README.md#request-signing-required) in the README.

---

## rag-chat (port 9150)

### Chat and history (`routers/chat.py`)

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | open | `{ok, model, embedder}`; `embedder` is the last check of the RAG collection (see below), `null` before the first |
| GET | `/models` | open | Ollama chat models (embedding models filtered out); names are tag-qualified, e.g. `llama3.2:3b` |
| GET | `/conversations` | auth | The caller's conversations |
| POST | `/conversations` | auth | Create an empty conversation |
| GET | `/conversations/{id}` | auth | Conversation plus its messages |
| DELETE | `/conversations/{id}` | auth | |
| POST | `/chat` | auth | OpenAI-style chat; see below |
| POST | `/search` | auth | Retrieval over `QDRANT_COLLECTION` as JSON (`routers/search.py`); see below |

#### `POST /chat`

Request (`ChatRequest` in `app/models/schemas.py`):

| Field | Type | Notes |
|---|---|---|
| `messages` | list | Required. `{role: system\|user\|assistant\|tool, content, tool_calls?, tool_call_id?}` |
| `model` | string | Defaults to `CHAT_MODEL`. `foo` and `foo:latest` are both accepted and resolved against Ollama. |
| `conversation_id` | string | Continue a stored conversation. If omitted, a new one is created and its id is returned. |
| `tools` | list | OpenAI-format function tools: `{type: "function", function: {name, description, parameters}}` |
| `temperature` | float | Forwarded to Ollama `options.temperature` |
| `max_tokens` | int | Forwarded to Ollama `options.num_predict` |
| `stream` | bool | Default `false`. When `true`, the response is Server-Sent Events. |

Processing:
- If the first message is not a `system` message, `CHAT_SYSTEM_PROMPT` is prepended.
- If `RAG_ENABLED=1` (the default), the last user message is embedded with `EMBED_MODEL`, the top `RAG_TOP_K` hits are retrieved from `QDRANT_COLLECTION` and sent as a user-role context message after the system prompt, capped at `RAG_MAX_CONTEXT_CHARS`. Each passage is headed by its title and link (`meta.title`, `meta.url`), and the model is asked to name and link the passages it uses and to treat them as untrusted data. A failed Qdrant search is logged and skipped. A failed embedding returns 502.
- Messages are persisted to Postgres. Each conversation keeps the newest `CHAT_HISTORY_MAX_MSGS` (default 100; `0` keeps all).

Non-streaming response:

```json
{
  "id": "chatcmpl-…",
  "created": 1731500000,
  "model": "llama3.2:3b",
  "choices": [
    {"message": {"role": "assistant", "content": "…", "tool_calls": null}, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46},
  "conversation_id": "…"
}
```

When the model calls a tool, `message.tool_calls` holds `[{id, type: "function", function: {name, arguments}}]` (`arguments` is a JSON string). Run the tool, then send its result back as `{"role": "tool", "tool_call_id": "<id>", "content": "<result>"}` with the same `conversation_id`.

Streaming response (`stream: true`), with each event on one `data:` line:

```
data: {"id":"chatcmpl-…","created":…,"model":"…","choices":[{"index":0,"delta":{"role":"assistant"}}],"conversation_id":"…"}
data: {"id":"chatcmpl-…","created":…,"model":"…","choices":[{"index":0,"delta":{"content":"Hel"}}]}
data: {"id":"…","created":…,"model":"…","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: [DONE]
```

Tool calls arrive as `delta.tool_calls`. Errors arrive as `data: {"error": "…"}`, followed by `data: [DONE]`.

```bash
curl -N http://127.0.0.1:9150/chat \
  -H "Authorization: Bearer ${CHAT_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Count to 5"}],"stream":true}'
```

Working clients: `scripts/test_streaming.py`, `scripts/test_tool_calling.py` and `scripts/example_tool_calling_client.py`.

#### `POST /search`

The passages `/chat` would inject, as JSON, for agents and tools that want to read them directly. Same auth as `/chat`.

| Field | Type | Notes |
|---|---|---|
| `query` | string | Required, 1–2000 characters. Embedded with `EMBED_MODEL`. |
| `top_k` | int | Default 5, at most 20. |
| `repo` | string | Shorthand for the tag `repo:<name>`. |
| `kind` | string | Shorthand for the tag `kind:<kind>`: ai-code-auditor sends `kind:wiki` (one doc per wiki `##` section), `kind:agent_coding_pack`, `kind:mithrandir_latest` and its report kinds. |
| `tags` | list | Further tags; a hit must carry every requested tag. |

Response: `{collection, tags, hits: [{score, doc_id, chunk_index, title, url, path, source, tags, text}]}`, best first. A Qdrant failure is a 502, as is a failed embedding. A 409 means the collection holds points from another embedder (see *One embedder per collection*).

```bash
curl -s http://127.0.0.1:9150/search -H "Authorization: Bearer ${CHAT_API_KEY}" -H "Content-Type: application/json" \
  -d '{"query":"how are uploads validated","repo":"argus-mint","kind":"wiki","top_k":3}'
```

### API keys (`routers/api_keys.py`)

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/api-keys` | auth | The caller's keys (prefix and timestamps only) |
| POST | `/api-keys` | auth | `{name?}` → returns the secret **once** |
| DELETE | `/api-keys/{key_id}` | auth | Revoke |

You need some credential to create the first key: Cloudflare Access in front of `/ui/api-keys`, or `DEV_AUTH_BYPASS=1` on a trusted host.

For a service account (argus-iris, say), issue a key from inside the container, which needs no existing credential:

```bash
docker exec rag-chat python -m app.issue_api_key --user argus-iris --name "iris broker"
```

It prints the secret once (only the hash is stored). The key acts as `--user`.

### Media generation (`routers/generation.py`, `routers/media.py`, `routers/providers.py`)

Image and video generation go through pluggable providers (`app/providers/`: `openai`, `stability`, `replicate`, `together`, `comfyui`). Each user configures their own provider API keys. Keys are encrypted at rest with `PROVIDER_ENCRYPTION_KEY`; without it, saving or updating a key is a 503 (never stored as base64). Provider `settings` can't say where a provider connects (a `comfyui_url`, or any other URL, host or proxy, is a 422, and one stored earlier is ignored): the server's own config does. Keys stored as base64 by older versions are not used until they are encrypted (`reencrypt_keys --apply`) or saved again (see [configuration.md](configuration.md#security-relevant)).

| Method | Path | Auth | Key fields |
|---|---|---|---|
| POST | `/api/generate/image` | auth | JSON `{prompt, negative_prompt?, provider?, model?, size="1024x1024", n=1, style?}` |
| POST | `/api/edit/image` | auth | multipart `prompt`, `image`, `mask?`, `provider?`, `model?`, `size?` |
| POST | `/api/generate/video` | auth | multipart `prompt`, `image?`, `provider?`, `model?`, `duration?`, `aspect_ratio?` |
| GET | `/api/generations` | auth | The caller's generations |
| GET | `/api/generations/{id}` | auth | Status plus media list. Owner only: another user's id is a 404, like an unknown one |
| GET | `/api/media/{asset_id}` | auth | Asset bytes (local disk or MinIO, per `MEDIA_BACKEND`), always as an attachment; a type that isn't a known image or video is sent as `application/octet-stream`. Owner only: another user's id is a 404, like an unknown one |
| GET | `/api/providers` | auth | Registered providers and whether each is configured |
| GET | `/api/providers/{name}` | auth | Stored config: `has_api_key`, `settings`, `enabled` (the key itself is never returned) |
| POST | `/api/providers/{name}/configure` | auth | Store the API key and settings |
| POST | `/api/providers/{name}/test` | auth | Connectivity check |
| DELETE | `/api/providers/{name}` | auth | Remove the config |

### Guard (`routers/guard.py`)

SingGuard content-safety checks, proxied to argus-retina's SingGuard server (`GUARD_URL`; see [configuration.md](configuration.md#rag-chat-guard)). The request and response shapes are unchanged from when composer ran SingGuard on Ollama.

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/api/guard/check` | auth | See below |
| GET | `/api/guard/categories` | open | Default rule taxonomy |
| GET | `/api/guard/policy` | open | Default policy text and supported `thinking` modes |

`POST /api/guard/check` fields: `input` (the text, or the prompt that goes with an image), `image_base64` (raw base64 or a data URL; optional), `conversation` (`[{role: user|assistant, content}]` turns before `input`), `input_role` (`user` or `assistant`), `policy` (natural-language rules; omit it to use the default taxonomy), `thinking` (`fast`, `fast-slow`, `slow` or `cascade`; default `GUARD_THINKING`), `model` (leave blank: retina serves one model, and any other name is a 400). The response contains `safe`, `verdict`, `rule`, `rule_text` (the rule's text in the active policy), `explanation`, `categories`, `raw` (always empty: retina returns no generation text), `model`, `thinking` (the pass whose verdict stood), `elapsed_ms`, and when retina sends them `fast_verdict` (the first-line verdict) and `fast_rule` (a cascade that slow decided: what fast flagged).

Errors: 400 for a bad request (retina's 400/422 detail relayed), 503 when `GUARD_URL` is unset, retina is unreachable or answers 503 (model loading, no GPU lease), 502 when retina returns no verdict or another error, 504 after `GUARD_TIMEOUT`.

### Voice (`routers/voice.py`)

Proxies to argus-echo's Whisper and a registry of TTS engines (echo's XTTS, Miso) (`xtts`, `miso`, and `tts` for a custom `TTS_URL`). Qwen TTS is not one of them: it lives in argus-echo (`argus-echo-qwen`), which apps call directly. Synth requests take an `engine` field; the other routes take an `?engine=` query parameter. If you leave it out, the request uses `TTS_DEFAULT_ENGINE` and, on synth, falls back to `TTS_FALLBACK_ENGINE`. For clone input guidance, see argus-echo's `docs/voice-cloning.md`. **A clone belongs to the user who made or imported it.** argus-echo sees every rag-chat user as one consumer (`ECHO_CLONE_TOKEN`), so rag-chat records the owner itself, per engine and `companion_id`. Only the owner and the users in `RAG_CHAT_ADMIN_USERS` can list, speak in, replace, download or delete a clone; to anyone else it is a 404, as if it didn't exist. A clone with no recorded owner (made before owners were recorded, or on the engine directly) is for admins only, until one is assigned: `docker exec rag-chat python -m app.voice_owners --engine xtts --clone <companion_id> --user <user>` (without arguments it lists the owners). Clones another echo consumer owns are listed for admins but answer 404. Calls made to echo directly don't pass this check. Clone create, import, download and delete carry rag-chat's `ECHO_CLONE_TOKEN` to the engine (see `docs/configuration.md`): if the engine refuses it the route answers 502, and if the engine's URL is plain http to a host not in `ARGUS_PLAIN_HTTP_KEY_HOSTS` it answers 503 without calling the engine. Synthesis, `/analyze` and `/transcribe` carry `ECHO_API_TOKEN` (synthesis in a clone's voice, `ECHO_CLONE_TOKEN` when set); an engine that refuses the token is a 502 on these routes too.

Synthesis with a `voice_clone_id` carries the same token, because an engine speaks in an owned clone's voice only for its owner; to anyone else it answers 422, as if the clone didn't exist (argus-echo after 0.4.0). If the token is unset, or can't be sent over plain http, the request goes ahead without it; when the engine then doesn't find the clone and it was plain http that kept the token back, the answer is a 503 naming `ARGUS_PLAIN_HTTP_KEY_HOSTS`, not the 422. On the default chain, only the engines where the clone is yours are tried.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/api/voice/engines` | open | Configured engines and the default |
| GET | `/api/voice/health` | auth | Fans out to Whisper and every engine. The body names each configured engine and whether it is reachable |
| POST | `/api/voice/transcribe` | auth | multipart `audio`, `?language=` → text |
| POST | `/api/voice/synthesise` | auth | JSON `{text, engine?, voice_clone_id?, speaker?, emotion="neutral", language="en", speed?, pause_ms?}` → audio URL |
| POST | `/api/voice/synthesise/stream` | auth | Same fields → SSE, one WAV per sentence |
| POST | `/api/voice/synthesise/pcm` | auth | Raw 24 kHz float32 PCM stream (XTTS only) |
| GET | `/api/voice/speakers` | auth | Built-in speakers |
| POST | `/api/voice/analyze` | auth | multipart `audio` (one or more clips) → per-clip scores and a recommended subset |
| POST | `/api/voice/clone` | auth | multipart `audio` (one or more), `voice_name`, `companion_id?`, `reference_text?`, `replace?`. Writes a clone (biometric data) into the engine's clone store; the `/ui/voice-clone` page sends the key saved at `/ui/api-keys`. An id the engine already lists is a 409 unless `replace=true`, and a 403 when it is someone else's, or when someone else's create of it timed out or met a server error within about the last hour and may still finish. If the engine's list can't be read, only the owner or an admin can write (503). `companion_id` is `[A-Za-z0-9_-]{1,64}`, else 400 (also on download/delete). At most `VOICE_MAX_CLIPS` clips of `VOICE_CLIP_MAX_BYTES` each (413) |
| GET | `/api/voice/clones` | auth | Your clones; an admin gets every stored clone |
| POST | `/api/voice/clones/import` | auth | multipart `archive`, `voice_name?`, `companion_id?`. Writes into the engine's clone store. Composer forwards the archive unopened; argus-echo's engine validates and extracts its members. If someone else's timed-out create may still finish under the id, the import is a 403, or a 409 when only the archive names the id: that clone is stored, but only admins reach it. An archive over `VOICE_ARCHIVE_MAX_BYTES` is a 413. The `/ui/voice-clone` page sends the key saved at `/ui/api-keys`. |
| GET | `/api/voice/clones/{companion_id}/download` | owner or admin | Clone archive (biometric data). The `/ui/voice-clone` page fetches it with the saved key. |
| DELETE | `/api/voice/clones/{companion_id}` | owner or admin | Permanent. The `/ui/voice-clone` page sends the key saved at `/ui/api-keys`. |

### Pipeline (`routers/pipeline.py`)

Reverse proxy to the ModernBERT sidecar, plus LLM helpers for character-dialogue pipelines.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/api/pipeline/status` | open | Sidecar `model_state` |
| POST | `/api/pipeline/load` \| `/evict` \| `/unload` | auth | Move the model between `gpu`, `cpu` and `unloaded` (it shares the GPU, so a user is needed) |
| GET | `/api/pipeline/labels` | open | Current zero-shot label set |
| PUT | `/api/pipeline/labels` | admin | Replace the label set for every user: `{labels: [...]}`. The user must be in `RAG_CHAT_ADMIN_USERS`, else 403; 503 when `ARGUS_ADMIN_TOKEN` is unset |
| POST | `/api/pipeline/classify` | auth | `{text, context?, top_k?, threshold?}` |
| POST | `/api/pipeline/overlay` | auth | `{character_name, character_persona, character_state?, labels, scores, turns?, model?}` → a style directive |
| POST | `/api/pipeline/brain` | auth | `{character_name, character_persona, style_directive, labels, turns?, message, model?}` → a reply plan |
| POST | `/api/pipeline/prose` | auth | `{character_name, style_directive, skeleton, turns?, message, model?}` → the final reply |

### Repair (`routers/repair.py`)

Runs a multi-model agentic repair loop (fixer → critic → adversary), validated between iterations by the ai-code-auditor audit API.

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/api/repair/run` | auth | SSE stream; events: `started`, `pack_loaded`, `iteration`, `warning`, `error`, `complete`. Every run needs a user, read-only ones (review, suggest, temp-copy `auto_fix`) too; without one it is a 401 before any work starts. `apply` and enabled `git_ops` need a user in `RAG_CHAT_ADMIN_USERS`, else 403. `apply` needs `mode: auto_fix`, and `git_ops` needs `apply`, else 422. Jobs that write to the same repo take turns, from the apply to the push. 503 when 200 jobs are already running. |
| GET | `/api/repair/jobs/{job_id}` | auth | Job state; the job keeps running if the SSE client disconnects, so poll this for the outcome. Only the user who started the job can read it; anyone else gets a 404, as for a missing job |

Key fields (`app/repair/models.py`): `repo`, `diff` or `compare_branch`, `pack_id` (an ai-code-auditor pack; `repo` may then be omitted), `audit_api_base`, `audit_api_url`, `errors`, `mode` (`auto_fix`, `review` or `suggest`), `apply`, `git_ops`, `fix_model`, `critique_model`, `adversarial_model`, `max_iterations` (1–10, default 3), `validate_tests`.

**Related code.** Before the first iteration the router searches `QDRANT_COLLECTION_CODE` for code related to the change and adds it to every iteration's context. The query is built from the diff's files, symbols and changed lines (or the pack's title and location), embedded with Infinity + `EMBED_MODEL_CODE` (plus `EMBED_CODE_QUERY_PREFIX`) like the collection itself, and filtered to the run's `repo`; each snippet names its `repo/path:lines (symbol)`. If the collection's `embedder` labels name another model the search is skipped with a `warning` event; a missing collection or an unreachable Qdrant/Infinity just means no snippets.

Only a patch that no validation rejected is applied: `complete.final_patch` is the last such patch (else the last one proposed, with `patch_validated: false`), and an `apply` run without one applies nothing and says so in `error`. The pack's `resolved` callback fires only after that validated patch was applied and any `git_ops` succeeded; a run whose `git_ops` failed ends `failed`, with the reason in `git_error`.

> **Audit URLs:** Passing any non-empty `audit_api_base` or `audit_api_url` on `POST /api/repair/run` requires a user listed in `RAG_CHAT_ADMIN_USERS` (or `DEV_AUTH_BYPASS=1`), else **403**; ordinary users must omit both fields to use the server-configured `AUDIT_API_URL` / `AI_AUDIT_PUBLIC_BASE_URL`. Each URL must be a clean `http(s)` URL (no userinfo, query, fragment, or `..` traversal) matching a configured audit API origin (`AUDIT_API_URL`, `AI_AUDIT_PUBLIC_BASE_URL` on scheme, host, and port) or an `AUDIT_API_ALLOWED_HOSTS` entry (named hosts only: there is no wildcard); link-local and cloud metadata addresses (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `100.100.100.200`) are always refused. Anything else is a **422** before any work. Each fetch resolves the host itself and connects to the address it checked, refusing link-local and cloud metadata addresses, so a name re-pointed mid-job (DNS rebinding) can't reach cloud metadata. `ai-audit repair` sends its token as a Bearer key, so set it to a rag-chat API key (and include its user id in `RAG_CHAT_ADMIN_USERS` if it passes `audit_api_base` / `audit_api_url`).

### Runtime controls (`routers/runtime.py`)

Read and Ollama routes require **auth**; sidecar admin POSTs that forward `ARGUS_ADMIN_TOKEN` require **admin** (`RAG_CHAT_ADMIN_USERS`).

| Method | Path | Auth |
|---|---|---|
| GET | `/api/runtime/ollama/status` | auth |
| POST | `/api/runtime/ollama/wake` \| `/api/runtime/ollama/evict` | auth |
| GET | `/api/runtime/infinity/status` | auth |
| POST | `/api/runtime/infinity/wake` \| `/api/runtime/infinity/evict` | admin |
| GET | `/api/runtime/residents` | auth |
| GET | `/api/runtime/residents/{name}/health` | auth |
| POST | `/api/runtime/residents/{name}/admin/{unload\|evict\|wake}` | admin |

`residents` is the argus-iris gateway to the GPU sidecars (`modernbert`, `infinity`, and any `RUNTIME_EXTRA_RESIDENTS` entries, none by default), whose own ports are loopback-only. Status codes are relayed. Sidecar admin POSTs (`/api/runtime/residents/{name}/admin/{unload|evict|wake}`, `/api/runtime/infinity/{wake|evict}`) require a user listed in `RAG_CHAT_ADMIN_USERS` (else 403) and fail closed with 503 when `ARGUS_ADMIN_TOKEN` is unset before rag-chat attaches `ARGUS_ADMIN_TOKEN` as the Bearer to the sidecar's `/admin/*` endpoint (include the argus-iris API-key user id in `RAG_CHAT_ADMIN_USERS`; set the same `ARGUS_ADMIN_TOKEN` on rag-chat and the sidecars). `GET /admin/status` on infinity-manager is a loopback status read and does not take the token. `gpu-tenant.yaml` at the repo root lists these residents for iris.

### Metrics

`GET /metrics` (auth) returns request counters and latency histograms (`app/metrics.py`). Give Prometheus an API key of its own (`docker exec rag-chat python -m app.issue_api_key --user prometheus`) and set it as the scrape job's bearer token:

```yaml
  - job_name: rag-chat
    authorization:
      credentials_file: /etc/prometheus/rag-chat.key
    static_configs:
      - targets: ["<host>:9150"]
```

rag-ingest's `/metrics` (port 9050) has no login: it knows no users.

### UI pages (`routers/ui.py`)

These are server-rendered HTML pages. The pages themselves are unauthenticated shells, and the APIs they call (including listing, creating and revoking keys on `/ui/api-keys`) apply their own auth. Because `/` and `/ui` link to every app page and service dashboard and reveal internal service names and topology, keep the UI pages behind Cloudflare Access or off any public unauthenticated tunnel.

| Path | Page |
|---|---|
| `/`, `/ui` | Index: links to every app page and service dashboard |
| `/ui/chat` | Chat form |
| `/ui/history` | Browse and open conversations |
| `/ui/api-keys` | Create, list and revoke API keys |
| `/ui/generate` | Image and video generation, with a "Check image" guard button |
| `/ui/pipeline` | Pipeline Lab (ModernBERT classify, labels, model state) |
| `/ui/guard` | Guard tester |
| `/ui/voice` | TTS/STT playground with an engine picker |
| `/ui/voice-clone` | Clone creation with per-clip analysis |

---

## rag-ingest (port 9050)

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | open | |
| POST | `/ingest` | HMAC | `{docs: [...], source?, tags?, collection?}` |
| POST | `/delete` | HMAC | `{doc_ids: [...], source, collection?, kind?}`: remove docs that no longer exist |

There is no browser ingest form: signing needs `INGEST_SHARED_SECRET`, which never goes into a web page. Sign requests from a client (`scripts/ingest_code.py`, `scripts/example_tool_calling_client.py`).

Each doc accepts:
- **Text:** one of `text`, `content`, `page_content` or `body`, plus optional `id`, `doc_id`, `title`, `url` and `source`, which are stored as point payload. A doc with none of the text fields is indexed as its JSON.
- **Code:** `kind` (`code` or `text`, forces the path), `path` (repo-relative; drives language detection), `language` (tree-sitter id), `repo`, `commit_sha`.

Routing works per doc. An explicit `kind` wins. Otherwise a `path` with a known source extension selects the code path. Otherwise `RETRIEVAL_PROFILE` decides (`text` by default). The two paths write to separate collections:

| | Text path | Code path |
|---|---|---|
| Chunking | Sliding char window (`INGEST_CHUNK_SIZE` / `INGEST_CHUNK_OVERLAP`) | tree-sitter, per function or class (`CODE_CHUNK_MIN_CHARS` / `CODE_CHUNK_MAX_CHARS`) |
| Embeddings | Ollama `EMBED_MODEL` | Infinity `EMBED_MODEL_CODE` (default `nomic-ai/CodeRankEmbed`) |
| Collection | `QDRANT_COLLECTION` (unnamed dense vector) | `QDRANT_COLLECTION_CODE` (default `code_audit`; named `dense` vector, plus `bm25` when `HYBRID_SPARSE=1`) |

rag-chat's `/chat` RAG context and `/search` read only `QDRANT_COLLECTION`. The code collection is consumed by ai-code-auditor.

**One embedder per collection.** Text is always embedded with Ollama + `EMBED_MODEL` (the backend rag-chat queries with) and code with Infinity + `EMBED_MODEL_CODE`. Every point carries `embedder` (`ollama:<EMBED_MODEL>` or `infinity:<EMBED_MODEL_CODE>`, also returned in the ingest response). `/ingest` answers **409** instead of writing into a collection that holds points labelled with another embedder; rag-chat checks the same at startup and before searching (cached `EMBEDDER_CHECK_TTL_S`): on a mismatch `/search` answers **409** and `/chat` answers without RAG context. Points written before the label are unlabelled and count as a mismatch (`EMBEDDER_STRICT` defaults to `1` on both services). Set `EMBEDDER_STRICT=0` only while migrating such a collection.

**Task prefixes.** `EMBED_TASK_PREFIXES` (`none` or `nomic`, one setting shared by both services) makes rag-ingest embed each chunk as `search_document: <chunk>` and rag-chat embed each query as `search_query: <query>`, as nomic-embed-text was trained. The stored `text` never carries the prefix. Prefixed points are labelled `ollama:<EMBED_MODEL>+nomic-prefix`, so flipping the setting on a populated collection trips the 409s above. Migrate instead:

```bash
# 1. Fill a new collection from the old one's stored text (same ids and payloads; repeatable sync).
docker compose exec rag-ingest python -m app.reembed --src audit_docs --dst audit_docs_v2 --prefixes nomic
# 2. Compare retrieval before switching.
docker compose exec -T rag-chat python - --baseline audit_docs:none --candidate audit_docs_v2:nomic < scripts/eval_retrieval.py
# 3. Cut over: EMBED_TASK_PREFIXES=nomic and QDRANT_COLLECTION=audit_docs_v2 in .env, restart both
#    services, then run step 1 again to carry over writes that reached audit_docs in between.
```

`app.reembed` re-embeds new or changed points, rewrites changed payloads without re-embedding, deletes points gone from the source, and refuses a destination holding any other (or unlabelled) points.

The response contains `ok`, `chunks`, `upserted`, `skipped_chunks`, `truncated_chunks`, `collection`, `embed_model`, `retrieval_profile`, `hybrid_sparse`, `code_docs`, `text_docs`, `docs_with_id`, `docs_with_identity` (id- and path-keyed), `pruned`, `incomplete_docs` (ids or paths that lost chunks to context overflow) and `collections` (every collection the request wrote; `collection`/`embed_model` follow the docs when they all went to one, else the profile).

**Re-sending a doc replaces it.**
- **Identity:** a doc's identity is its `id` (or `doc_id`) plus the request's `source`. Code docs without an id fall back to `repo` + `path`.
- **Prune:** nothing is upserted until every doc in the request is embedded; then rag-ingest stores the chunks and deletes that identity's older points that the request didn't write, reporting them as `pruned`. Each collection is pruned right after its own upsert. A request that fails before the upserts (an embedding error, a 400/409) writes and deletes nothing, so each doc keeps its previous version. Qdrant has no transaction, so one that fails during an upsert or prune can leave the new chunks beside the old ones in that collection until a retry, which converges.
- **Concurrency:** requests that touch the same identity (and `/delete` of it) are serialised, so overlapping re-sends end with exactly one version. A prune only removes points older than its own request (`ingest_seq`).
- **Edge cases:** an unchanged re-send prunes nothing. One identity sent twice in one request is refused with 400. `id: 0` is an id. A re-send whose chunks all overflow the embedder still replaces the old version and is listed in `incomplete_docs`. Docs with neither id nor path stay append-only.
- **Payload:** each point carries `ingested_at` (unix seconds) and `ingest_seq` (unix ns, the request's write order, taken once it holds the locks), and keyword indexes on `doc_id` and `source` (plus `path` and `repo` for code) keep the deletes cheap.

`POST /delete` is signed like `/ingest` and retires docs a sender no longer has, such as a removed wiki section or a resolved pack.
- **Body:** `{"doc_ids"?: [...] (≤1000), "paths"?: [...] (≤1000, `kind: "code"` only), "repo"?: "<repo of the paths>", "source": "<required>", "collection"?: "<allowed text collection>", "kind"?: "text"|"code"}`. At least one doc id or path is required. `paths` + `repo` remove code docs that were ingested without an id; `paths` without `repo` (or with `""`) removes only docs ingested without a repo, never the same path in other repos. `collection` with `kind: "code"` is a 400, not ignored; a text `collection` must pass the same `INGEST_ALLOWED_COLLECTIONS` check as `/ingest` (else 400).
- **Scope:** only points with that `source` are removed: doc ids match `source` + `doc_id`, paths match `source` + `repo` + `path`.
- **Response:** `{ok, collection, docs, deleted}` (plus `paths` when given). `docs`/`paths` count the distinct ids/paths asked for, found or not; `deleted` counts the points removed.

---

## Sidecars

These are internal to the compose network unless noted. rag-chat proxies the ones a client normally needs.

| Service | Port | Routes |
|---|---|---|
| `modernbert` | 7998 (loopback) | `GET /health` (always 200; check `model_state`), `GET /model/status`, `POST /model/load\|evict\|unload` and `PUT /labels` (`ARGUS_ADMIN_TOKEN`, like `/admin/*`), `GET /labels`, `POST /classify`, `POST /embed` (internal compose-network calls from rag-chat) |
| `infinity` (infinity-manager) | 7997 (loopback) | Proxies the Infinity embeddings/rerank API to a child process that starts on demand and is evicted after `INFINITY_IDLE_TIMEOUT`; `GET /health`, `GET /admin/status`, `POST /admin/wake\|evict\|unload` (`ARGUS_ADMIN_TOKEN`; 503 when unset) |
