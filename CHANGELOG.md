# Changelog

Notable changes to `agent-composer`, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A
release's section is what its GitHub Release shows, so write for the person who runs the stack.

## [Unreleased]

### Upgrading from 0.1.0

- Check `.env` against the breaking changes below first: Compose refuses to run without some of these settings.
- **Take the whole stack down once, then start all of it:** `docker compose --profile cloud down --remove-orphans`, then
  `docker compose up -d --build` (with `--profile cloud` if you use the tunnel). To run published images instead of
  building, check out the release's tag and set `AGENT_COMPOSER_TAG` in `.env` (for example `0.2.0`) before the `down`,
  then use `docker compose pull` and `up -d --no-build`: without the setting there is no image to pull and nothing
  starts. Your volumes are kept: don't add `-v`. The `rag-internal` network now has a fixed
  subnet (`10.90.18.0/24`, `RAG_INTERNAL_SUBNET`), so Compose has to recreate it. An `up` alone, even with
  `--remove-orphans`, fails halfway with services stopped, because 0.1.0's voice containers still hold the network.

### Changed

- **Breaking:** the voice engines (Whisper, XTTS, Qwen) and the Wyoming bridges moved to
  [argus-echo](https://github.com/smk762/argus-echo) and run from its Compose file. Set `WHISPER_URL`, `XTTS_TTS_URL`
  and `MISO_TTS_URL` to reach them; an empty URL turns that engine off. A `.env` copied from 0.1.0 still names the old
  containers: replace or clear `WHISPER_URL=http://whisper:8030` and `XTTS_TTS_URL=http://xtts:8031`, and clear
  `TTS_URL=http://xtts:8031` (#82, #83).
- **Breaking:** argus-echo keeps voice clones in a bucket per engine, so clones made on 0.1.0 don't show up by
  themselves. They are still in your `S3_BUCKET_NAME` bucket (default `voice`): copy the XTTS ones, each a folder under
  `voice_clones/`, to the same path in echo's XTTS bucket (default `voice-xtts`). Archives downloaded from 0.1.0 can't be
  imported into echo. To create, import, download or delete clones, also set `ECHO_CLONE_TOKEN` (#83, #110).
- **Breaking:** content checks go to argus-retina's SingGuard server. Set `GUARD_URL`; without it `/api/guard/check`
  answers 503. `GUARD_MODEL` and `GUARD_WORKER_CONCURRENCY` are gone (#77).
- **Breaking:** text is always embedded by Ollama and code by Infinity. `EMBED_BACKEND` is ignored. Points record which
  embedder made them, and adding to or searching a collection made by another one is a 409. Points from 0.1.0 have no
  such label and count as a mismatch, so until you act chat answers without your documents and only logs why: re-embed
  them, or set `EMBEDDER_STRICT=0` while you migrate (#30).
- **Breaking:** the key of the optional encrypted ingest envelope is derived differently (HKDF, `docs/api.md`). A client
  that encrypts must use the new key.
- **Breaking:** the browser pages keep your API key in an HttpOnly cookie that scripts can't read, instead of local
  storage. Save your key again at `/ui/api-keys` (#214).
- **Breaking:** the infinity-manager proxy passes a redirect back to the client instead of following it (#228).
- **Breaking:** with `INGEST_NONCE_STORE=redis`, signed ingest requests answer 503 while Redis is unreachable, instead of
  falling back to a local SQLite store. `INGEST_NONCE_ALLOW_SQLITE_FALLBACK=1` restores the fallback; use it only with a
  single `rag-ingest`.
- **Breaking:** `ECOSYSTEM_CONFIG_PATH` has no default. Set it, and mount the file into rag-chat, if repair runs apply
  patches to local checkouts.
- The four service images run as an unprivileged user (UID 10001). Compose fixes the ownership of existing volumes on
  its own (#99).
- Infinity loads only the code embedder, at batch size 8, to use less VRAM. Add the reranker with `INFINITY_MODEL_IDS`
  (#37).
- `uvicorn --reload` (`APP_RELOAD`) is off by default, and `.env.example` logs at `INFO`.

### Added

- Images on GHCR: set `AGENT_COMPOSER_TAG` to a release and pull instead of building. Each release tag publishes them
  and a GitHub Release (#152).
- GPU leases from argus-iris: chat, embeddings and XTTS wait their turn for the GPU, and can run on another node
  (`ARGUS_GPU_COORDINATOR=broker`, off by default). iris can also load and evict the GPU sidecars through rag-chat
  (`/api/runtime/residents`) (#44, #49, #51, #80).
- `OLLAMA_REMOTE_MODELS` offers models only another node has; `OLLAMA_NO_THINK_MODELS` turns thinking off per model
  (#219).
- `EMBED_TASK_PREFIXES=nomic`, `python -m app.reembed` to rebuild a collection, and `scripts/eval_retrieval.py` to
  compare two (#34).
- `scripts/ingest_code.py` loads a repository into the code collection, and the repair loop searches it (#36, #38).
- `python -m app.issue_api_key` creates an API key from the command line (#47).
- `ECHO_CLONE_TOKEN`: rag-chat's token for argus-echo's voice clones, sent when making, moving or deleting one and when
  speaking in one (#110, #227).
- `ECHO_API_TOKEN`: argus-echo's caller token, sent on speech, clip analysis and transcription. **Set it before you
  update argus-echo past 0.4** if echo's ports aren't on loopback: that version refuses those calls without it. A token
  echo refuses is a 502, not a 401 that reads as your own API key.
- `scripts/archive_models.py` keeps local copies of open-weight models (#135).

### Fixed

- Deleting a conversation while a non-streamed `/chat` reply is generating no longer returns a 500 or discards the
  generated answer; the save is dropped and the reply is returned with `conversation_id: null`.
- Concurrent chat turns in the same conversation on SQLite no longer assign duplicate sequence numbers or interleave
  messages in history.
- Starting a new streaming chat conversation (`/chat`) no longer holds a Postgres connection checked out across the
  stream; it opens and closes its own short-lived session before streaming begins.
- Streaming TTS fallback (`/api/voice/synthesise/stream`) now moves to the next engine if re-hosting the first chunk's
  audio fails as unreachable, instead of retrying the failed engine.
- Sidecar admin calls (`/api/runtime/*`, `/api/pipeline/*`) now refuse to send `ARGUS_ADMIN_TOKEN` over plain
  `http://` unless the host is loopback or listed in `ARGUS_PLAIN_HTTP_KEY_HOSTS` (Compose adds `modernbert,infinity`
  to `rag-chat`'s default).
- Overwriting a saved voice goes to the engine that reported the name as taken, even if you switch engine meanwhile.
- The voice-cloning page says a failed voice list failed (and why) instead of "No saved voices yet".
- Replicate videos are stored with the type their bytes show (MP4, QuickTime, WebM or GIF) instead of always MP4;
  other output is refused, including HEIF stills, audio and other files that share MP4's container.
- A repair whose commit the audit server skipped is no longer pushed or reported with a commit id.
- Re-hosted voice clips are published with an allow-listed audio type and a matching file extension. A clip in another
  audio format keeps the engine's own URL instead of being published as WAV (#278).
- Downloading an engine's voice clip gives up after `VOICE_TIMEOUT` seconds in all, so a trickling response can't
  hold a request open.
- A compressed (gzip, br) voice clip from an engine is re-hosted and paced instead of failing to decode.
- Saving a provider's settings twice at once no longer leaves two rows that break that provider. A database migration
  (runs at startup) removes existing duplicates, keeping the most recently updated row, and adds a unique index.
- Chat with documents sends retrieved passages as a user-role context message, so ingested text cannot sit in the
  system prompt. The system message stays the server prompt alone, which still satisfies templates that allow only
  one system message at the start (Qwen3.5 and models built on it).
- A chat reply that fails or is cut off says so, is not saved as an answer, and puts your message back in the box
  (#114, #136).
- Re-sending a document replaces its chunks safely when two requests overlap (#29).
- A busy GPU, a timeout or an unreachable backend answers 503 or 504 with a reason instead of a bare 500 (#80, #119,
  #121).
- XTTS falls back to the CPU when it can't get the GPU (#80).
- Speech in a voice clone answers 503 and names `ARGUS_PLAIN_HTTP_KEY_HOSTS` when the engine can't find the clone because
  rag-chat had to keep its token back, instead of a 422 that says the clone doesn't exist.
- `INFINITY_CHILD_HOST` accepts an IPv6 address such as `::1` (#250).
- `scripts/archive_models.py` stops a model download that hangs for three days when it uses the `huggingface_hub`
  library, as it already did with the command-line tools (#250).
- **Breaking:** a repair run that asks for `apply` without `mode: auto_fix`, or for `git_ops` without `apply`, is a 422.
  It used to end as completed without writing anything.
- `INFINITY_EXTRA_ARGS` understands quotes, so a value can hold spaces, and an unbalanced quote is an error that names the
  setting (#260).
- `scripts/archive_models.py` rebuilds a missing `index.json` from the archives instead of starting an empty one, and
  lists a model once even if its category changed between archives.
- These `.env` settings now reach rag-chat; Compose used to drop them, so check any you set earlier:
  `AUDIT_PACK_TIMEOUT_S`, `EMBED_CODE_QUERY_PREFIX`, `GENERATION_UPLOAD_MAX_BYTES`, `REPAIR_PACK_STATUS_CALLBACK`,
  `VOICE_ARCHIVE_MAX_BYTES`, `VOICE_CLIP_MAX_BYTES` and `VOICE_MAX_CLIPS` (#260, #267).
- `.env.example` no longer lists settings that do nothing under Compose: `CHAT_DB_URL` (use `DATABASE_URL`), `MEDIA_DIR`
  and `RERANK_*` (#267).
- The GPU lease settings (`ARGUS_GPU_*`) are also read from the Argus suite file, as in the other argus services. The
  environment still wins (#267).
- rag-ingest's `/metrics` counts requests with made-up HTTP methods in one `OTHER` series, as rag-chat's does.

### Security

- **Breaking:** `INGEST_SHARED_SECRET` must have at least 32 characters. Generate one with `openssl rand -hex 32`, and
  change it in every client that signs requests (#224).
- **Breaking:** `S3_ACCESS_KEY_ID` and `S3_SECRET_ACCESS_KEY` have no default any more; Compose refuses to start without
  them.
- **Breaking:** a Cloudflare Access user is accepted only from a verified Access token. Set `CF_ACCESS_TEAM_DOMAIN` and
  `CF_ACCESS_AUD`, or Access sign-in is refused. The plain email header is no longer trusted.
- **Breaking:** voice, guard, repair and pipeline calls that do work need a signed-in user or an API key
  (`docs/api.md` lists what stays open).
- **Breaking:** the sidecars' admin routes answer 503 until `ARGUS_ADMIN_TOKEN` is set, with no way to open them
  without a token (#96, #146).
- **Breaking:** only users in `RAG_CHAT_ADMIN_USERS` may change ModernBERT's labels, which everyone shares, or call
  sidecar admin POSTs (`/api/runtime/residents/{name}/admin/*`, `/api/runtime/infinity/{wake,evict}`) that forward
  `ARGUS_ADMIN_TOKEN` (include `argus-iris` in `RAG_CHAT_ADMIN_USERS` when the GPU broker manages residents). Empty
  means nobody (#222, #247).
- **Breaking:** a voice clone belongs to the user who made or imported it. Only that user and `RAG_CHAT_ADMIN_USERS` can
  list, use, replace, download or delete it. Existing clones have no owner, so only admins see them until you assign
  each one: `docker exec rag-chat python -m app.voice_owners --engine xtts --clone <id> --user <user>`. If making a clone
  times out, its name stays its maker's for about an hour, because the engine may still finish it; until then that command
  won't give it to anyone else.
- **Breaking:** `/metrics` and `/api/voice/health` on rag-chat need an API key or a signed-in user. Make a key for
  Prometheus (`docker exec rag-chat python -m app.issue_api_key --user prometheus`) and set it as the scrape job's
  bearer token, or the scrape gets a 401 (`docs/api.md`, Metrics).
- **Breaking:** saving an image or video provider key needs `PROVIDER_ENCRYPTION_KEY`. Keys saved by 0.1.0 without it are
  effectively plain text and are no longer used; startup logs how many there are. Set the variable, encrypt them with
  `docker exec rag-chat python -m app.providers.reencrypt_keys --apply`, then replace them at the provider (#122).
- **Breaking:** a repair request may only name an audit server you configured or listed in `AUDIT_API_ALLOWED_HOSTS`
  (#31).
- **Breaking:** repair runs with `git_ops` need `AI_AUDIT_API_TOKEN`, or they are a 422. The token is no longer sent over
  plain http to another machine: use an https audit URL, or list the host in `ARGUS_PLAIN_HTTP_KEY_HOSTS` (keep
  `host.docker.internal` in the list if you use it) (#116, #192).
- **Breaking:** `BIND_ADDR` no longer exposes Ollama, which has no login. Only `OLLAMA_BIND_IP` does.
- **Breaking:** `DEV_AUTH_BYPASS` acts only as `DEV_DEFAULT_USER` or a user in `DEV_AUTH_USERS`, and rag-chat won't start
  with it on a non-loopback address (#190).
- **Breaking:** rag-chat believes `X-Forwarded-Proto` only from loopback and its own Docker network. If your own HTTPS
  proxy reaches it from another address, saving a key at `/ui/api-keys` is a 403 until you list the proxy in
  `RAG_CHAT_FORWARDED_ALLOW_IPS`. That replaces the default, so keep `127.0.0.1` and `10.90.18.0/24` in the list. The
  tunnel in this Compose file needs nothing (#223, #226).
- **Breaking:** a repair run with `apply` or `git_ops` needs a user in `RAG_CHAT_ADMIN_USERS`, or it is a 403.
- **Breaking:** a script that signs in to rag-chat with a Cloudflare Access token must send an `X-Requested-With` header
  on every request that changes something, or it is a 403. Requests with an API key need nothing. The browser pages
  send it, but behind your own HTTPS proxy they get the 403 too until `RAG_CHAT_FORWARDED_ALLOW_IPS` lists the proxy.
- **Breaking:** a user's provider settings can no longer name a ComfyUI URL (or any other host): set `COMFYUI_URL`.
- **Breaking:** rag-chat won't start with `DEV_AUTH_BYPASS=1` while `CF_TUNNEL_TOKEN` is set.
- A repair run whose commit or push fails ends as failed and leaves its audit pack open. Runs that write to the same repo
  take turns.
- A repair patch is applied only when the audit server checked it; a failed or missing check counts as a rejection (#29,
  #75, #118).
- **Breaking:** a `PROVIDER_ENCRYPTION_KEY` of only spaces counts as unset: saving a provider key is a 503, and one saved under it has
  to be saved again.
- rag-chat never fetches a voice engine's audio from a link-local address, such as a cloud metadata service.
- rag-chat stops reading an engine's audio download once it passes `VOICE_AUDIO_MAX_BYTES` (default 32 MiB), so a
  huge clip cannot fill memory before it is re-hosted or stitched.
- **Breaking:** rag-chat fetches a voice engine's audio only from the configured engine URLs and the S3 store. If an
  engine's `audio_url` names another host, list it in `VOICE_AUDIO_ALLOWED_HOSTS`, or its audio is no longer re-hosted
  or paced.
- A voice clone stays its maker's when the engine fails with a server error after storing it.
- rag-chat downloads a Replicate model's output only from Replicate's own file host. A model whose output is anything
  else is an error, and so are more than 4 files, more than 256 MiB in all, or an image that isn't PNG, JPEG, WebP, GIF
  or AVIF.
- Generated media is always sent as a download of a known image or video type, whichever `MEDIA_BACKEND` stores it. The
  Generate page shows an image full size when you click it; opening a file's URL directly saves it.

### Removed

- **Breaking:** the ingest form at `/ui/ingest`. Ingest needs a signed request; see
  `scripts/example_tool_calling_client.py`.

## [0.1.0] - 2026-11-14

The first tagged version: a self-hosted AI stack for Docker Compose.

### Added

- `rag-chat`: chat with Ollama models, streaming and tool calls, with context from Qdrant, saved conversations and API
  keys. Browser pages for chat, history, keys, image generation, Pipeline Lab, guard and voice.
- `POST /search`: search the document collection from other tools (#25).
- `rag-ingest`: signed ingestion with replay protection and optional encryption. Text goes in as overlapping windows,
  source code by function and class. Re-sending a document replaces it, and a signed `POST /delete` removes it (#26).
- Image and video generation through OpenAI, Stability, Replicate, Together and ComfyUI.
- A repair loop in which several models fix, criticise and attack a patch, driven by a diff, a branch or an
  ai-code-auditor pack.
- SingGuard content checks on local Ollama, with the rule that fired and the model's reason.
- Voice: Whisper, XTTS and Qwen speech engines, voice cloning, and Wyoming bridges for Home Assistant.
- ModernBERT text classification and Infinity code embeddings, both unloaded from the GPU when idle.
- Optional publishing through Cloudflare Tunnel and Access.

[Unreleased]: https://github.com/smk762/agent-composer/compare/v0.1.0...dev
[0.1.0]: https://github.com/smk762/agent-composer/releases/tag/v0.1.0
