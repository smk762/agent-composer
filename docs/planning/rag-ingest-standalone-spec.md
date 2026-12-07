# `rag-ingest` Standalone Repo Specification

> Hosts in this doc are placeholders (`<AGENT_HOST>`, `<STATEFUL_HOST>`, `<NAS_HOST>`, …). The real host/IP is in the local `.env` (see `.env.example`); check it there.

## Goal
Create a standalone repo to deploy `rag-ingest` as an independent service on `<AGENT_HOST>`, with external dependencies:
- `QDRANT_URL=http://<AGENT_HOST>:6333`
- `OLLAMA_URL=http://<AGENT_HOST>:11434`
- Optional Redis nonce store on `<NAS_HOST>:6380`
- Required Ollama embed model pre-pulled on `<AGENT_HOST>` (QA profile: `mxbai-embed-large`)

## Non-goals
- No `rag-chat` service in this repo.
- No bundled Qdrant/Ollama containers.
- No Cloudflare config automation (just env + docs hooks). Fronting the service with the tunnel is
  still required: see Security requirements.

---

## Functional Requirements

- Expose:
  - `GET /health`
  - `POST /ingest`
- Request auth:
  - Required headers: `X-Timestamp`, `X-Nonce`, `X-Signature`
  - HMAC verification logic compatible with current implementation
- Replay protection:
  - `INGEST_NONCE_STORE=sqlite|redis`
  - Redis mode uses TTL + atomic claim (`SET NX EXAT`); sqlite claims with an atomic `INSERT` on a unique key
  - A nonce must outlive every moment its request still validates. A timestamp is accepted up to
    `INGEST_MAX_SKEW_S` either side of now, so a request stamped `ts` validates until `ts + skew`;
    first seen at `ts - skew`, that is `2 × skew` after first sighting. The current implementation
    anchors expiry on the later of `ts` and first sighting, so the TTL (`max(600, skew + 120)`) only
    has to exceed the skew: Redis keys expire at `max(now, ts) + TTL`, and sqlite pruning deletes a
    row only once both `created_at` and `ts` are older than the TTL. A store that counts from first
    sighting alone needs a TTL of at least `2 × skew` plus margin.
- Ingestion pipeline:
  - Chunk -> embed via Ollama -> upsert into Qdrant collection
- Config-driven behavior:
  - Strict `.env` support with safe defaults and fail-fast for required secrets

---

## Required Deliverables

1. **Repo structure**
   - `docker-compose.yml` (single service: `rag-ingest`)
   - `rag-ingest/` app code + `Dockerfile`
   - `.env.example`
   - `README.md`
   - `scripts/smoke_test.sh` (or python equivalent)

2. **Startup behavior**
   - `init.sh` pattern (same style as current repos)
   - `APP_RELOAD` toggle for dev/prod behavior

3. **Docs**
   - API contract
   - Signature generation examples
  - Deployment guide for the rag-ingest host (<AGENT_HOST>)
   - Troubleshooting section (Qdrant/Ollama unreachable, signature mismatch, replay detection)

4. **Verification**
   - `docker compose config --services` passes
   - smoke tests pass against real endpoints
   - clear "first run" checklist, including: the published port binds to loopback or a private
     interface (`docker compose port rag-ingest 9050` shows `127.0.0.1` or the private IP, never
     `0.0.0.0`), and a request from outside the host reaches it only through the Cloudflare tunnel

---

## Environment Contract

Must support at minimum:

- `INGEST_SHARED_SECRET` (required)
- `INGEST_REQUIRE_ENCRYPTION` (`0|1`)
- `INGEST_MAX_SKEW_S` (default `300`; the nonce TTL is derived from it, see Replay protection)
- `INGEST_NONCE_STORE` (`sqlite|redis`, default `sqlite`)
- `INGEST_NONCE_DB` (sqlite path, default `/data/nonces.db`)
- `INGEST_REDIS_URL` (required when nonce store is redis)
- `INGEST_NONCE_KEY_PREFIX` (default `ingest:nonce:`)
- `QDRANT_URL` (required; set to `http://<AGENT_HOST>:6333`)
- `QDRANT_COLLECTION` (default `audit_docs`)
- `OLLAMA_URL` (required; set to `http://<AGENT_HOST>:11434`)
  Neither Qdrant nor Ollama authenticates here, and both speak plain http: restrict ports 6333
  and 11434 to the rag-ingest host (for Docker-published ports, in the DOCKER-USER chain; host
  INPUT rules don't apply to them), and keep them off untrusted networks.
- `EMBED_MODEL` (QA profile: `mxbai-embed-large`; must be pulled on Ollama host)
- `INGEST_CHUNK_SIZE`, `INGEST_CHUNK_OVERLAP`, `INGEST_UPSERT_BATCH_SIZE`
- `APP_PORT` (default `9050`)
- `APP_RELOAD` (`0|1`)

---

## Security requirements

### Request signing (what the HMAC covers)
Matches the current implementation (`rag-ingest/app/main.py`: `sign_body`, `verify_signature`, `_signed_json`):

- Key: `key = SHA-256(INGEST_SHARED_SECRET)` (raw 32-byte digest). The secret must be at least 16 characters.
- Canonical string (ASCII): `"{X-Timestamp}.{X-Nonce}.{hex(SHA-256(raw request body))}"`, where the
  timestamp is integer Unix seconds and the body digest is lowercase hex over the exact bytes sent
  (for an encrypted request, the `{"token": …}` envelope as sent).
- `X-Signature = hex(HMAC-SHA256(key, canonical string))`, lowercase.
- The server recomputes it and compares with `hmac.compare_digest` (constant time).
- The body digest is signed, so a captured request can't be resent with a different payload.
- Order: timestamp window check, then signature check, then the atomic nonce claim, then body
  parsing. All of it happens before any Qdrant read or write; a request that fails any step (or whose
  nonce store is unavailable: 503) writes nothing.
- Known limitation: the HTTP method and path are not in the canonical string. A signed body is
  bound to its nonce, not to `/ingest` or `/delete`. Since both endpoints share one nonce store, a
  delivered request can't be replayed to the other path; a request intercepted before it reaches
  the server could be sent to the other path instead (the two body shapes differ, so it would
  normally be rejected as malformed). Covering method and path would be a breaking change to every
  client and is out of scope here.

### Network exposure
- The service binds to loopback by default (compose publishes `${RAG_INGEST_BIND_IP:-${BIND_ADDR:-127.0.0.1}}:9050`).
  Binding it to a private interface is allowed for trusted LAN clients, firewalled to them; never
  publish it on a public interface or `0.0.0.0` on an internet-facing host.
- All access from outside the host or LAN goes through the Cloudflare Zero Trust tunnel
  (`cloudflared`, `--profile cloud`), with an Access policy on the hostname. No route bypasses it.
- The HMAC is a second layer, not a replacement for the tunnel.

---

## Task List for Agent

1. **Bootstrap repo**
   - Create minimal FastAPI app with `/health` and `/ingest` (no browser form: the HMAC secret never goes into a page, and `/ingest` accepts no write without a valid signature).
   - Add requirements and Dockerfile.

2. **Implement security**
   - Add HMAC signature verification.
   - Add timestamp skew validation.
   - Add nonce replay guard with pluggable sqlite/redis backend.

3. **Implement ingestion pipeline**
   - Chunking logic.
   - Ollama embedding client with retry/truncation handling.
   - Qdrant create-if-missing collection and upsert flow.

4. **Containerization**
   - Add `init.sh`.
   - Compose with only `rag-ingest` service and persistent volume for sqlite nonce DB.
   - No bundled infra services.

5. **Configuration + docs**
   - `.env.example` with comments and production notes.
   - README with curl/python examples and signature reference.

6. **Validation tooling**
   - Add smoke test script:
     - health check
     - signed ingest test
   - Add basic CI or local check commands in README.

7. **Hardening pass**
   - Fail-fast when required env vars missing.
   - Add sensible timeouts.
   - Ensure logs do not leak secret material.
   - Add healthcheck in compose.

8. **Acceptance verification**
   - Run against:
     - Qdrant at `<AGENT_HOST>:6333`
     - Ollama at `<AGENT_HOST>:11434`
     - Ensure Ollama has the embedding model: `ollama pull mxbai-embed-large`
   - Confirm successful ingest/upsert and replay rejection.

### QA profile rationale
- For single-user homelab QA, prefer quality over raw throughput.
- Recommended pairing:
  - `CHAT_MODEL=Qwen2.5:7b`
  - `EMBED_MODEL=mxbai-embed-large`
- This gives stronger reasoning/review quality and better retrieval fidelity; switch to lighter models only if latency or memory pressure becomes a blocker.

---

## Definition of Done

- `docker compose up -d --build` starts service cleanly.
- Valid signed request ingests to Qdrant.
- Duplicate nonce is rejected.
- Works in both nonce modes (`sqlite`, `redis`).
- README is complete enough for a fresh operator to deploy in under 15 minutes.
