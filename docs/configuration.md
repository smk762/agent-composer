# Configuration

Every service reads its settings from environment variables, which compose passes through from `.env` (`cp .env.example .env`). This page lists the user-facing ones by service. Defaults are the code defaults; where `docker-compose.yml` sets a different default, the compose value is noted. `.env.example` has the full annotated list.

## Security-relevant

| Variable | Service | Default | Notes |
|---|---|---|---|
| `INGEST_SHARED_SECRET` | rag-ingest | (none; compose refuses to start) | **Required**, enforced minimum 32 characters (not counting surrounding whitespace) plus minimum character diversity (≥ 10 distinct characters) and Shannon entropy (≥ 96 bits): repeated characters or low-diversity strings fail startup. Generate a random secret (`openssl rand -hex 32`), because captured HMAC signatures can otherwise be brute-forced offline. HMAC signing key (`sha256(secret)`); the Fernet envelope key is derived from it separately with HKDF-SHA256 (`info=rag-ingest/envelope-fernet/v1`), so the two keys never share bytes. |
| `INGEST_REQUIRE_ENCRYPTION` | rag-ingest | `0` | `1` requires a Fernet envelope `{"token": …}` on `/ingest` (younger than `INGEST_MAX_SKEW_S`). Opt-in by design: HMAC authenticates the body but gives no confidentiality, so with `0` ingested text is readable on the path unless the transport is TLS (Cloudflare) or a trusted LAN. |
| `INGEST_MAX_SKEW_S` | rag-ingest | `300` | Accepted clock skew for `X-Timestamp` |
| `DEV_AUTH_BYPASS` | rag-chat | `0` | **`1` disables authentication.** Every request is accepted as `DEV_DEFAULT_USER`, or as an `X-Dev-User` listed in `DEV_AUTH_USERS` (any other `X-Dev-User` is a 403). Local development only; rag-chat logs a warning at startup when it is on. Ignored (an error is logged) when `CF_ACCESS_TEAM_DOMAIN` or `CF_ACCESS_AUD` is set. Startup fails when it is on and `RAG_CHAT_BIND_IP` / `BIND_ADDR` is not loopback, or `CF_TUNNEL_TOKEN` is set (the tunnel reaches rag-chat past its bind). |
| `CF_ACCESS_TEAM_DOMAIN` | rag-chat | (empty) | Cloudflare Access team domain (e.g. `myteam.cloudflareaccess.com`). With `CF_ACCESS_AUD`, enables Access identity: the Access JWT is verified against this team's certs. Empty = Access tokens refused. |
| `CF_ACCESS_AUD` | rag-chat | (empty) | Application Audience (AUD) tag of the Access app; the JWT's `aud` must contain it. |
| `RAG_CHAT_FORWARDED_ALLOW_IPS` | rag-chat | `127.0.0.1` and `CLOUDFLARED_INTERNAL_IP` (`10.90.18.2`) (compose) | Comma-separated addresses or networks of the proxies in front of rag-chat, passed to uvicorn as `FORWARDED_ALLOW_IPS`. Only their `X-Forwarded-Proto` decides whether a request counts as https, which sets `Secure` on the browser session cookie and the scheme its `Origin` must match. The default trusts only loopback and `cloudflared`'s pinned static IP on `rag-internal` (not the whole subnet, so other sidecars on `rag-internal` cannot spoof forwarded headers). **Setting it replaces the default**, so to add a proxy, list `127.0.0.1` and `CLOUDFLARED_INTERNAL_IP` as well. Write a network without host bits (`10.90.18.0/24`, not `10.90.18.1/24`), or uvicorn silently ignores it. A TLS proxy on the Docker host that calls the published LAN address arrives from that LAN address. Behind a TLS proxy that isn't listed, saving a key at `/ui/api-keys` and every POST, PUT or DELETE signed in by the session cookie are a 403 |
| `CLOUDFLARED_INTERNAL_IP` | compose | `10.90.18.2` | Fixed IPv4 address assigned to `cloudflared` on `rag-internal` (must lie inside `RAG_INTERNAL_SUBNET`, avoiding the `.1` gateway). Trusted by default in `RAG_CHAT_FORWARDED_ALLOW_IPS` so only `cloudflared` can supply `X-Forwarded-Proto` to `rag-chat` |
| `RAG_INTERNAL_SUBNET` | compose | `10.90.18.0/24` | Subnet of the `rag-internal` network, pinned so `cloudflared` can hold a fixed `CLOUDFLARED_INTERNAL_IP` (above). Change it only if the range is already in use on the host (and update `CLOUDFLARED_INTERNAL_IP` to match). Changing it, or upgrading from a version that didn't pin it, recreates the network, and that needs one full `docker compose up -d` (with `--profile cloud` if the tunnel runs), which restarts the stack. Not `up -d rag-chat` or another single service: compose stops the services it was given, then fails with `network rag-internal has active endpoints` because the others still hold the network, and leaves the stopped ones down until a full `up -d` |
| `DEV_DEFAULT_USER` | rag-chat | `dev@example.com` | User id when bypassing auth without `X-Dev-User` |
| `DEV_AUTH_USERS` | rag-chat | (empty) | Comma-separated extra users the dev bypass may act as via `X-Dev-User`. Empty: only `DEV_DEFAULT_USER` |
| `RAG_CHAT_ADMIN_USERS` | rag-chat | (empty) | Comma-separated users (API-key user ids or Access emails, any case) who reach every user's voice clones and are allowed to call admin routes: `PUT /api/pipeline/labels` (changing ModernBERT's labels for everyone), sidecar admin POSTs (`/api/runtime/residents/{name}/admin/*`, `/api/runtime/infinity/{wake,evict}`) that forward `ARGUS_ADMIN_TOKEN`, and, on `POST /api/repair/run`, `apply` or enabled `git_ops` (they write to the server's checkouts and push with its audit token) or non-empty `audit_api_base` / `audit_api_url` values. Include `argus-iris` if the GPU broker manages residents via rag-chat. Anyone else gets a 403; empty means nobody. The dev bypass counts as admin |
| `PROVIDER_ENCRYPTION_KEY` | rag-chat | (empty) | Passphrase (PBKDF2 → Fernet) that encrypts stored image/video provider API keys. **Required to save a provider key: if unset (or only whitespace), saving or updating one is refused (503)**, never stored as base64, and startup logs an error; set but unusable (`cryptography` missing) fails startup. Keys saved by older versions as base64 (un-prefixed, or `plain:` from the retired `ALLOW_PLAINTEXT_PROVIDER_KEYS`) are not used, because base64 is an encoding, not encryption: those keys are in effect plaintext to anyone who can read the database (or a backup of it). Startup logs an error saying how many there are. Set the passphrase, run `reencrypt_keys --apply` (below) to encrypt them, and replace those keys at the provider, since they were exposed until then. The command doesn't say whose they are, so list them before you run it: `SELECT user_id, provider_name FROM provider_configs WHERE encrypted_api_key NOT LIKE 'v2:%' AND encrypted_api_key NOT LIKE 'gAAAAA%'`. Each key is stored as `v2:<salt>:<token>` with a random 16-byte PBKDF2 salt of its own (so no precomputed table covers more than one key); keys saved before that, under the old shared salt, stay readable. `docker exec rag-chat python -m app.providers.reencrypt_keys` counts the older rows and `--apply` rewrites them as v2 (a row that doesn't decrypt is left as it is). Use a high-entropy value (e.g. `openssl rand -base64 32`). Changing the passphrase later makes encrypted keys unreadable. |
| `CF_TUNNEL_TOKEN` | cloudflared | (empty) | Only needed with `--profile cloud`. Compose tells rag-chat only that one is set (`RAG_CHAT_TUNNEL_CONFIGURED=1`), never the token |
| `AGENT_COMPOSER_TAG` | compose | `local` | Tag of the four service images (`ghcr.io/smk762/agent-composer-<service>`). `local` means the images built here. A release (`0.2.0`) or `latest` makes `docker compose pull` fetch published ones; run `up -d --no-build` then, because a build would replace the pulled image under the same tag |
| `BIND_ADDR`, `*_BIND_IP` | compose | `127.0.0.1` | Host interface for published ports (`RAG_CHAT_BIND_IP`, `RAG_INGEST_BIND_IP`, …). Ollama ignores `BIND_ADDR`: only `OLLAMA_BIND_IP` exposes it |

Every generative, cost-bearing or state-changing rag-chat route requires auth: guard checks, voice synthesis/transcription/analysis and clone listing, the pipeline stages and `classify`, and every repair run and job lookup. Only health and status reads stay open: `/health`, `/models`, `/api/guard/categories`, `/api/guard/policy`, `/api/voice/engines`, `/api/pipeline/status`, `GET /api/pipeline/labels` and the UI HTML pages. See [api.md](api.md#authentication).

## rag-chat: chat and RAG

| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_URL` | `http://ollama:11434` | |
| `OLLAMA_TIMEOUT` | `300` | Seconds per Ollama chat call |
| `OLLAMA_KEEP_ALIVE` | `15m` | The `ollama` service's default keep-alive (a duration, seconds, or `-1`; Ollama reads anything else as `5m`). Also the per-request value when `OLLAMA_REQUEST_KEEP_ALIVE` is unset |
| `OLLAMA_REQUEST_KEEP_ALIVE` | `OLLAMA_KEEP_ALIVE` | `keep_alive` rag-chat and rag-ingest send on each Ollama request. `server` (or `none`/`off`) sends none, leaving residency to the daemon. For argus-iris: `OLLAMA_REQUEST_KEEP_ALIVE=server` with `OLLAMA_KEEP_ALIVE` left a duration; iris extends `keep_alive` per its policy and holds pinned models at `-1` |
| `CHAT_MODEL` | `llama3.2:3b` | Default model for `/chat`, pipeline helpers and the repair fixer |
| `OLLAMA_NO_THINK_MODELS` | (empty) | Comma list of models sent `"think": false` (chat, pipeline, repair). Others keep their own default |
| `CHAT_SYSTEM_PROMPT` | `You are a helpful assistant.` | Prepended when the request has no system message |
| `RAG_ENABLED` | `1` | `0` turns off retrieval; `/chat` then only proxies to Ollama |
| `RAG_TOP_K` | `5` | Qdrant hits injected per turn |
| `RAG_MAX_CONTEXT_CHARS` | `4000` | Cap on the injected context |
| `QDRANT_URL` | `http://<STATEFUL_HOST>:6333` | Shared with rag-ingest |
| `QDRANT_COLLECTION` | `audit_docs` | Collection that `/chat` and `/search` retrieve from and the text ingest path writes to |
| `EMBED_MODEL` | `nomic-embed-text` | Must match the model the collection was ingested with (same vector size) |
| `CHAT_DB_URL` / `DATABASE_URL` | `sqlite:////data/chat.db` | Chat history DB. Compose requires and passes only `DATABASE_URL`; `CHAT_DB_URL` wins when both are in the process environment. `postgresql://…` is rewritten to `postgresql+asyncpg://`. The DB is created on startup if missing, then Alembic migrates it. |
| `CHAT_HISTORY_MAX_MSGS` | `100` | Each conversation is pruned to its newest N messages after each turn; `0` keeps everything |
| `INFERENCE_WORKER_CONCURRENCY` | `1` | Concurrent media-generation jobs |
| `GENERATION_UPLOAD_MAX_BYTES` | `26214400` | Bytes of an image, mask or first frame `/api/edit/image` and `/api/generate/video` accept; more is a 413 |
| `OOM_WAIT_MAX_SECONDS` / `OOM_WAIT_INTERVAL_SECONDS` | `180` / `5` | Retry window when the GPU reports out-of-memory |
| `LOG_LEVEL` | `INFO` | |

## rag-chat and rag-ingest: argus-iris GPU leases

With `ARGUS_GPU_COORDINATOR=broker`, every Ollama call holds an `ollama:<model>` lease from the argus-iris broker (`app/gpu_lease.py`, the same file in both services). The lease kinds are declared in `gpu-tenant.yaml`, and the manifest is registered with the broker on the first lease. If the grant is on the home node, the call goes to `OLLAMA_URL`; if it's on another node, it goes to that node's Ollama. A refused or timed-out lease is a **503** with `Retry-After`, and `run_with_oom_wait` never retries it as an OOM. A streamed chat or pipeline reports it in the stream instead. A broker that answers **401 or 403** (a bad token, a revoked tenant) is a 503 with `Retry-After` too, logged as an error: a credentials problem must not quietly bypass GPU arbitration. If the broker is unreachable (or answers with a 5xx), or answers with a 404 or another 4xx (an incompatible version, an unreadable payload), the call goes to local Ollama unleased, the `ARGUS_GPU_BROKER_FALLBACK=none` behaviour. argus-cortex (0.20 on) never sends the broker token over plain `http://` to a host that is neither loopback nor in `ARGUS_PLAIN_HTTP_KEY_HOSTS`: such a broker counts as unreachable, so every call runs unleased, with one warning naming the variable. Use an https broker URL or list its host. Metadata calls (`/api/tags`, `/api/show`, `/api/ps`) and `/api/runtime/ollama/*` aren't leased.

| Variable | Default | Notes |
|---|---|---|
| `ARGUS_GPU_COORDINATOR` | `none` | `broker` turns leases on |
| `ARGUS_GPU_BROKER_URL` / `ARGUS_GPU_BROKER_TOKEN` | (empty) | The broker and the suite's caller token |
| `ARGUS_GPU_BROKER_FALLBACK` | `none` | What a call does when the broker is unreachable: `none` runs it on local Ollama ungated; `lease` takes a host flock instead, which would serialise every Ollama call. A 401/403 never falls back |
| `ARGUS_GPU_TENANT` / `ARGUS_GPU_TENANT_MANIFEST` | `agent-composer` / `/app/gpu-tenant.yaml` (compose, fixed) | The name the broker knows this stack by, and the manifest registered with it |
| `ARGUS_GPU_HOME_NODE` | `dragon` (compose) | This stack's node: a grant here uses `OLLAMA_URL`, and pinned models stay here |
| `OLLAMA_LEASE_PINNED_MODELS` | `EMBED_MODEL` | Comma list; `none` pins nothing |
| `RAG_CHAT_GPU_LEASE_TIMEOUT_S` / `RAG_INGEST_GPU_LEASE_TIMEOUT_S` | `60` / `300` | Wait for a grant before the 503 (compose maps each to the service's `ARGUS_GPU_LEASE_TIMEOUT_S`). Must be a finite number of seconds above 0: anything else (`nan`, `inf`, `0`, text) is a configuration error on the first lease |
| `OLLAMA_LEASE_VRAM_MB` | nomic-embed-text `600` | `model=MiB,…`; anything unlisted is `OLLAMA_LEASE_DEFAULT_VRAM_MB` (`6000`) |
| `OLLAMA_LEASE_MODEL_MB` | qwen3:8b `5300`, nomic-embed-text `320` | `model=MiB,…`: the weights part of the footprint (Ollama `/api/ps` `size_vram`), sent as the lease's `model_mb` so iris doesn't ask for room again while the model is loaded. The rest is the working set; a larger `num_ctx` grows that, so raise `OLLAMA_LEASE_VRAM_MB`. Unlisted models send none (all working set). Keep `gpu-tenant.yaml`'s kinds in step |
| `OLLAMA_REMOTE_MODELS` | (empty) | rag-chat: comma list of chat models only another node's Ollama has. They are listed by `/models` and never swapped for a local tag. Ignored without the broker, which is what places the call. Declare each in `OLLAMA_LEASE_VRAM_MB` and `OLLAMA_LEASE_MODEL_MB` |
| `OLLAMA_NODE_URLS` | (empty) | `node=url,…` when the broker's `base_url` for a node doesn't resolve in the containers |

Priority comes from the call site (`chat`, `embed-query` and `pipeline` are `interactive`; `repair` and `embed-ingest` are `batch`). A request's `X-Argus-Priority` header (`realtime`, `interactive`, `batch`, `background`) can lower it, never raise it: a caller can yield to other work but not jump the broker's queue.

## rag-chat: media generation

| Variable | Default | Notes |
|---|---|---|
| `MEDIA_BACKEND` | `local` | `local` (files under `MEDIA_DIR`) or `minio` |
| `MEDIA_DIR` | `/data/media` | Compose fixes it: the `rag_chat_media` volume is mounted there |
| `MEDIA_S3_ENDPOINT_URL`, `MEDIA_S3_BUCKET`, `MEDIA_S3_REGION`, `MEDIA_S3_ACCESS_KEY_ID`, `MEDIA_S3_SECRET_ACCESS_KEY`, `MEDIA_S3_USE_SSL`, `MEDIA_S3_PREFIX` | | Used when `MEDIA_BACKEND=minio` |
| `TTS_BUCKET` / `MEDIA_BUCKET` / `S3_REGION` | `voice` / `uploads` / `us-east-1` | The `minio-setup` one-shot: the buckets it creates and their region. Compose fills the buckets from `S3_BUCKET_NAME` and `MEDIA_S3_BUCKET`, so set those |
| `COMFYUI_URL` | `http://comfyui:8188` | ComfyUI provider endpoint. The only way to set it: a user's provider settings can't name a host |

## rag-chat: guard

`/api/guard/check` is a proxy to argus-retina's SingGuard server (`ghcr.io/smk762/argus-retina-singguard`, container port 8080, host port 8134 in retina's compose). Retina holds the model, queues checks one at a time and takes its own GPU lease, so composer runs no SingGuard and leases nothing for it.

| Variable | Default | Notes |
|---|---|---|
| `GUARD_URL` | (empty) | Retina's SingGuard base URL, e.g. `http://<GPU_HOST>:8134`. Empty: `/api/guard/check` answers 503 "guard not configured" |
| `GUARD_TIMEOUT` | `120` | Seconds to wait for a check (slow and cascade take about 20 s on a 3090, plus queueing); a timeout is a 504 |
| `GUARD_THINKING` | `fast-slow` | `fast`, `fast-slow`, `slow` or `cascade`, sent when a check leaves `thinking` blank (retina's own default is `fast`) |

## rag-chat: voice

| Variable | Default | Notes |
|---|---|---|
| `WHISPER_URL` | (empty = disabled) | argus-echo's Whisper, e.g. `http://<AGENT_HOST>:8144` |
| `XTTS_TTS_URL` | (empty = disabled) | argus-echo's XTTS on the home node, e.g. `http://<AGENT_HOST>:8141` |
| `MISO_TTS_URL` | (empty = disabled) | Remote Miso engine, e.g. `http://<GPU_HOST>:8034` |
| `TTS_URL` | (empty) | Legacy knob: a URL that isn't a named engine is registered as engine `tts` |
| `TTS_DEFAULT_ENGINE` | auto: `miso` if set, else `xtts` | |
| `TTS_FALLBACK_ENGINE` | auto: `xtts` when the default is something else | Used only for requests that don't name an engine |
| `XTTS_NODE_URLS` | (empty) | With `ARGUS_GPU_COORDINATOR=broker`, XTTS synth leases the `xtts` target from argus-iris (#79). A grant on another node calls the URL given here (`node=url,…`), otherwise iris's `base_url` for it. A grant on the home node calls `XTTS_TTS_URL`. A voice clone stays on the home node |
| `XTTS_LEASE_CPU_FALLBACK` | `1` | Lease refused or timed out on the last engine in the chain: `1` sends `device: "cpu"` to the local XTTS, `0` answers 503 with the broker's reason |
| `XTTS_LEASE_VRAM_MB` / `XTTS_LEASE_MODEL_MB` | `2000` / `1800` | Footprint and weights each XTTS lease declares (match `gpu-tenant.yaml`'s `tts-synth`) |
| `VOICE_TIMEOUT` | `30` | Proxy timeout (seconds) |
| `VOICE_MAX_CLIPS` / `VOICE_CLIP_MAX_BYTES` | `16` / `16777216` | Clips per `/api/voice/clone` or `/api/voice/analyze` request, and bytes per clip; more is a 413 |
| `VOICE_ARCHIVE_MAX_BYTES` | `67108864` | Bytes of an archive `/api/voice/clones/import` accepts; more is a 413 |
| `ECHO_CLONE_TOKEN` | unset | rag-chat's token for argus-echo's clone routes: the one echo lists as `agent-composer:<token>` in its `ECHO_CLONE_TOKENS`. Sent as a bearer on clone create, import, download and delete, and on synthesis with a `voice_clone_id`, because an engine speaks in an owned clone's voice only for its owner. Unset, none is sent; an echo engine that requires one answers 401 or 503, which `/api/voice/clone*` reports as a 502 (`TTS server refused rag-chat's clone token`) or the engine's 503 |
| `ECHO_API_TOKEN` | unset | argus-echo's caller token: the same value as `ECHO_API_TOKEN` in echo's `.env`. Sent as a bearer on synthesis, clip analysis and transcription, to every configured engine; synthesis with a `voice_clone_id` carries `ECHO_CLONE_TOKEN` instead when that is set. Echo requires it once it is set there, and closes those routes without one when its ports aren't on loopback. An engine that refuses the token is a 502 here (`… refused rag-chat's token`), never a 401, which would read as the caller's own key. |
| `ARGUS_PLAIN_HTTP_KEY_HOSTS` | unset | Plain-http hosts `ECHO_CLONE_TOKEN` and `ECHO_API_TOKEN` (rag-chat) and `ARGUS_GPU_BROKER_TOKEN` (rag-chat, rag-ingest) may be sent to: comma-separated `host`, `host:port` or `http://host:port` (the suite-wide variable argus-cortex reads, `net.plaintext_credential_host`). Https and loopback URLs need no entry. A listed host gets the tokens in cleartext, so list only hosts on a network you trust. For any other plain-http engine URL neither echo token is sent: clone management answers 503, and synthesis goes ahead without it, so the engine doesn't find an owned clone, which rag-chat reports as a 503 naming this variable; for such a broker URL leases fall back to unleased calls. With an echo token set, startup logs a warning naming each engine it can't go to |
| `MISO_SENTENCE_PAUSE_MS` / `MAX_SENTENCE_PAUSE_MS` | `300` / `2000` | Silence inserted between Miso sentences |
| `S3_ENDPOINT_URL`, `S3_PUBLIC_URL`, `S3_BUCKET_NAME`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` | | Compose requires the endpoint, public URL and both keys (no `minioadmin` fallback). The "voice" MinIO bucket for rag-chat's re-hosted and stitched audio. A clip already served from `S3_PUBLIC_URL`'s origin (any bucket there) isn't re-hosted |
| `VOICE_AUDIO_ALLOWED_HOSTS` | (empty) | Extra hosts rag-chat may fetch an engine's rendered audio from: comma-separated `host` (any port) or `host:port`, no wildcard. The configured engine URLs and the S3 store are always allowed, link-local addresses never. Audio on any other host is not re-hosted (the engine's URL is returned as is) and not paced |
| `VOICE_AUDIO_MAX_BYTES` | `33554432` | Bytes of an engine clip rag-chat will download to re-host or stitch; a larger body is refused |

## Voice engines (argus-echo)

Composer runs no voice engines (#81, `voice.md`): argus-echo runs them from its own compose, and their settings (buckets, keep-alives, `XTTS_CPU_FALLBACK`, Whisper limits, Wyoming bridges) are echo's.

## rag-chat: sidecars and repair

| Variable | Default | Notes |
|---|---|---|
| `MODERNBERT_URL` | `http://modernbert:7998` | Target of the `/api/pipeline/*` proxy |
| `RUNTIME_EXTRA_RESIDENTS` | (empty) | Extra GPU sidecars for the argus-iris gateway (`/api/runtime/residents`): `name=url,…`, never TTS engines |
| `RESIDENT_ADMIN_TIMEOUT` | `300` | Seconds the gateway waits for a sidecar's `/admin/*` answer (a wake loads the model). Not passed by compose |
| `INFINITY_URL` | `http://infinity:7997` | Target of the `/api/runtime/infinity/*` controls, and the embedder for the repair loop's related-code search |
| `AUDIT_API_URL` | `http://127.0.0.1:8765` | ai-code-auditor API for diff validation between repair iterations. This is the code default when the variable is unset. `.env.example` and docker-compose use `http://host.docker.internal:8765` when the service runs in a container. An empty value disables validation, and repair `apply` and `git_ops` then return 422. |
| `AI_AUDIT_PUBLIC_BASE_URL` | falls back to `AUDIT_API_URL` | Base URL for fetching `pack_id` packs |
| `AUDIT_PACK_TIMEOUT_S` | `10` | Per-request timeout for pack fetches |
| `AUDIT_API_ALLOWED_HOSTS` | (empty) | Extra origins a repair request's `audit_api_url` / `audit_api_base` may name: comma-separated `host` (any port) or `host:port`. There is no wildcard: `*` is ignored with a warning. The configured `AUDIT_API_URL` and `AI_AUDIT_PUBLIC_BASE_URL` origins are always allowed; link-local hosts never are. Others get a 422. |
| `REPAIR_PACK_STATUS_CALLBACK` | `1` | Report `resolved` to the audit API after a clean applied `auto_fix` |
| `AI_AUDIT_API_TOKEN` | (empty) | Sent as `X-API-Token` on audit API writes, including the repair git ops (`/audit/git/*`); a `git_ops` run without it is refused (422) |
| `ECOSYSTEM_CONFIG_PATH` | (empty) | No developer-home default. `.env.example` shows the placeholder `/path/to/ai-code-auditor/config/ecosystem.yaml`. Path (inside the container, so mount it) to ai-code-auditor's `config/ecosystem.yaml`; resolves repo paths for `apply` and `compare_branch`. Unset, an apply reports that no local checkout was found. |

## rag-ingest

| Variable | Default | Notes |
|---|---|---|
| `RETRIEVAL_PROFILE` | `text` | Default ingest path for docs with no `kind` and no recognised `path`: `text` or `code` |
| `QDRANT_COLLECTION` | `audit_docs` | Text-path collection |
| `QDRANT_COLLECTION_CODE` | `code_audit` | Code-path collection (named vectors). rag-chat's repair loop searches it too, so both services get it from the same variable |
| `EMBED_BACKEND_URL` | `http://infinity:7997` | Infinity endpoint (code path) |
| `EMBED_MODEL` | `nomic-embed-text` | Text-path embedding model, always served by Ollama. rag-chat embeds queries with the same Ollama model, so set it identically in both services. (`EMBED_BACKEND` is retired: it is ignored, with a warning, if set to anything but `ollama`.) |
| `EMBEDDER_CHECK_TTL_S` | `60` | rag-chat: how often the RAG collection's `embedder` labels are re-checked. rag-ingest: how long a passed check of a collection it writes to is trusted (a missing collection is never cached) |
| `EMBED_TASK_PREFIXES` | `none` | Both services: `nomic` embeds chunks as `search_document: …` and queries as `search_query: …`. Changes the vector space, so migrate with `python -m app.reembed` rather than flipping it on a populated collection (see docs/api.md). |
| `EMBEDDER_STRICT` | `1` | Both services: `1` treats points without an `embedder` label as a mismatch. Set `0` only while migrating a collection written before labels existed |
| `EMBED_MODEL_CODE` | `nomic-ai/CodeRankEmbed` | Code-path embedding model (also preloaded by the `infinity` service). rag-chat embeds repair code-search queries with it, so both services share it |
| `EMBED_CODE_QUERY_PREFIX` | CodeRankEmbed's `Represent this query for searching relevant code: ` (empty for other models) | rag-chat: instruction prepended to code-search queries; stored code is unprefixed |
| `HYBRID_SPARSE` | `0` | `1` adds a `bm25` sparse vector to code points |
| `INGEST_ALLOWED_COLLECTIONS` | (empty) | Extra text collections a signed request may name in `collection` (comma list); any other is a 400 |
| `INGEST_WORKER_CONCURRENCY` | `1` | Concurrent embedding calls |
| `RERANK_ENABLED` / `RERANK_MODEL` | `0` / `BAAI/bge-reranker-v2-m3` | For `rerank()` in `app/embeddings.py`, which nothing calls yet. Not passed by compose |
| `INGEST_CHUNK_SIZE` / `INGEST_CHUNK_OVERLAP` | `1000` / `120` | Text-path window, in characters |
| `CODE_CHUNK_MIN_CHARS` / `CODE_CHUNK_MAX_CHARS` | `120` / `3000` | Code-path chunk bounds |
| `EMBED_MAX_CHARS` / `EMBED_MIN_CHARS` | `4000` / `200` | Embedder input bounds. A text chunk the model still rejects as too long is embedded from its start, halved until it fits down to `EMBED_MIN_CHARS` (`truncated_chunks`); one that doesn't fit even then is skipped (`skipped_chunks`, `incomplete_docs`) |
| `EMBED_TIMEOUT_S` | `120` | |
| `INGEST_UPSERT_BATCH_SIZE` | `64` | |
| `INGEST_NONCE_STORE` | `sqlite` | `sqlite` (`INGEST_NONCE_DB`, default `/data/nonces.db`) or `redis` (`INGEST_REDIS_URL`, `INGEST_NONCE_KEY_PREFIX`). With `redis` unreachable, signed requests and `/health` answer 503 until it is back |
| `INGEST_NONCE_ALLOW_SQLITE_FALLBACK` | `0` | `1`: if Redis is unreachable at startup, fall back to this node's SQLite store (not shared between replicas; logged as an error, `/health` says `sqlite-fallback`) |

## modernbert

| Variable | Default | Notes |
|---|---|---|
| `MODERNBERT_MODEL` | `answerdotai/ModernBERT-base` | |
| `MODERNBERT_TASK` | `zero_shot` | Or a fine-tuned classification head |
| `MODERNBERT_DEVICE` | `auto` | |
| `MODERNBERT_KEEP_ALIVE_GPU` / `MODERNBERT_KEEP_ALIVE_CPU` | `300` / `0` | Idle seconds before moving down a stage (`gpu → cpu → unloaded`). `-1` stays in that stage. The CPU stage follows any demotion, an `/admin/evict` included, so `_GPU=-1` (residency handed to argus-iris) still frees RAM after `_CPU`. The same holds for `XTTS_KEEP_ALIVE_*` |
| `MODERNBERT_PRELOAD` | `0` | Load the model at startup |
| `MODERNBERT_LABELS` / `MODERNBERT_LABELS_FILE` | (empty) / `/data/labels.json` | Zero-shot labels: a comma list, or a JSON file (a list, or an object with `labels`). The file wins when it exists; `PUT /api/pipeline/labels` replaces them until a restart |
| `MODERNBERT_POOL` | `mean` | How token vectors become one embedding: `mean` or `cls` |
| `MODERNBERT_MAX_LENGTH`, `MODERNBERT_TOP_K`, `MODERNBERT_THRESHOLD` | `512`, `10`, `0.05` | Classifier defaults |

## infinity (infinity-manager)

infinity-manager is a small proxy on port 7997. It starts an Infinity child process on the first request and stops it after the idle timeout, which frees VRAM.

| Variable | Default | Notes |
|---|---|---|
| `INFINITY_MODEL_IDS` | `nomic-ai/CodeRankEmbed` (compose: `EMBED_MODEL_CODE`) | Models the child loads, comma-separated. Add `BAAI/bge-reranker-v2-m3` to serve `/rerank` (+1.26 GB VRAM); nothing calls it today |
| `INFINITY_IDLE_TIMEOUT` | `900` (compose: `300`) | Seconds idle before the child is stopped |
| `INFINITY_PRELOAD` | `0` | Start the child at boot |
| `INFINITY_STARTUP_TIMEOUT` / `INFINITY_REQUEST_TIMEOUT` | `180` / `300` | |
| `INFINITY_MAX_REQUEST_BYTES` / `INFINITY_MAX_RESPONSE_BYTES` | `16777216` / `67108864` | Largest request body (over it: 413) and child response (over it: 502) the manager buffers |
| `INFINITY_ENGINE` / `INFINITY_DEVICE` | `torch` / `cuda` | |
| `INFINITY_EXTRA_ARGS` | (empty; compose: `--batch-size 8`) | Extra CLI args for the child, split like a shell command line (quote a value that holds spaces). Batch size drives peak VRAM: CodeRankEmbed peaks at 1.3 GB with batch 8 and 3.5 GB with batch 32 on 4000-char chunks, and the peak stays reserved until the idle stop |
| `INFINITY_CHILD_CMD` | (empty) | Full override of the child command |
| `INFINITY_MANAGER_HOST` / `INFINITY_MANAGER_PORT`, `INFINITY_CHILD_HOST` / `INFINITY_CHILD_PORT` | `0.0.0.0:7997`, `127.0.0.1:7998` | Internal wiring; rarely changed. `0.0.0.0` is inside the container, so rag-chat and rag-ingest reach `http://infinity:7997` on `rag-internal`; compose publishes the host port on `127.0.0.1` only, and the admin POSTs need `ARGUS_ADMIN_TOKEN` (503 when unset) |

## Client scripts (`scripts/`)

| Variable | Default | Notes |
|---|---|---|
| `CHAT_URL` | `http://127.0.0.1:9150` | Base URL; scripts append `/chat` and `/health` |
| `INGEST_URL` | `http://127.0.0.1:9050` | Base URL; `test_endpoints.py` appends `/health`. Signed requests go to `${INGEST_URL}/ingest`. |
| `RAG_API_KEY` (or `CHAT_API_KEY`) | (empty) | Bearer key for `/chat`. Required unless the server runs with `DEV_AUTH_BYPASS=1`. |
| `CHAT_ALLOW_INSECURE_HTTP` | (empty) | `example_tool_calling_client.py` sends the key only over https or to a loopback host; `1` allows plain http to another host (a LAN you trust). It follows a redirect only within `CHAT_URL`'s origin. `ingest_code.py` warns (doesn't refuse) on plain http to a non-loopback `INGEST_URL`. |
| `INGEST_SHARED_SECRET` | | For signing ingest requests |
