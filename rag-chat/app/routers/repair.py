"""Agentic repair pipeline router.

POST /api/repair/run  — start a repair job, stream SSE events
GET  /api/repair/jobs/{job_id}  — retrieve final job state

The job runs in its own task; the SSE response only relays its events. A client that
disconnects stops receiving events but doesn't stop the job (an in-place apply is never
left half-done), and ``GET /jobs/{job_id}`` still reports how it ended.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
import weakref
from typing import Any

from argus_cortex.timestamps import utc_now_iso
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.config import (
    AUDIT_API_ALLOWED_HOSTS,
    AUDIT_API_TOKEN,
    AUDIT_API_URL,
    AUDIT_PACK_BASE_URL,
    AUDIT_PACK_TIMEOUT_S,
    ECOSYSTEM_CONFIG_PATH,
    QDRANT_URL,
    REPAIR_PACK_STATUS_CALLBACK,
)
from app.auth import require_admin, require_user
from app.models.schemas import AuthContext
from app.repair.models import GitOpsConfig, RepairIteration, RepairRequest, RepairResult
from app.repair.multi_model import repair_loop
from app.repair.pack_client import fetch_pack_context, report_pack_status, resolve_repo
from app.repair.patch_applier import apply_inplace, apply_to_temp
from app.repair.code_search import code_query, fetch_code_snippets
from app.repair.url_policy import audit_auth_headers, audit_client, check_audit_url, check_resolved

log = logging.getLogger("rag-chat.repair")
router = APIRouter(prefix="/api/repair", tags=["repair"])

# ── In-memory job store ───────────────────────────────────────────────────────
# Keyed by job_id.  Capped at 200 entries: the oldest *finished* job is evicted first, and
# a new job is refused (503) rather than evicting one that is still running.

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_MAX_JOBS = 200
_FINISHED = ("completed", "failed")
_tasks: set[asyncio.Task] = set()  # strong refs so running jobs aren't garbage-collected


# One lock per repo name, held while a job writes to its checkout. In-process: rag-chat runs one worker.
_checkout_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()


def _checkout_lock(repo: str) -> asyncio.Lock:
    lock = _checkout_locks.get(repo)
    if lock is None:
        lock = _checkout_locks[repo] = asyncio.Lock()
    return lock


def _store_job(result: RepairResult, owner: str = "") -> bool:
    """Store a new job, owned by *owner* (the caller's user id). False when the store is full of
    jobs that are still running."""
    with _jobs_lock:
        if len(_jobs) >= _MAX_JOBS:
            finished = next((k for k, j in _jobs.items() if j.get("status") in _FINISHED), None)
            if finished is None:
                return False
            _jobs.pop(finished)
        _jobs[result.job_id] = {**result.model_dump(), "owner": owner}
        return True


def _patch_passed(iteration: RepairIteration) -> bool:
    """A patch may be applied only if no validation that ran rejected it."""
    return bool(iteration.patch) and iteration.validation_passed is not False \
        and iteration.test_validation_passed is not False


def _update_job(job_id: str, **kwargs: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(kwargs)


def _get_job(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        return dict(_jobs[job_id]) if job_id in _jobs else None


# ── SSE helpers ───────────────────────────────────────────────────────────────

def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/run")
async def run_repair(
    request: RepairRequest,
    auth: AuthContext = Depends(require_user),
) -> StreamingResponse:
    """Start a repair job and stream SSE events until completion.

    Event types:
    - ``started``   — job created, contains ``job_id``
    - ``pack_loaded`` — ``pack_id`` resolved (title, repo); only when ``pack_id`` was sent
    - ``warning``   — non-fatal problem (pack fetch failed, repo override); loop continues
    - ``iteration`` — one repair pass completed, contains ``RepairIteration`` fields
    - ``complete``  — loop finished, contains ``final_patch`` (the last patch that passed
      validation, else the last one proposed), ``patch_validated`` and whether it was applied
    - ``error``     — unrecoverable failure
    """
    # The server sends requests (the patch, the audit token) to these client-supplied URLs:
    # only admins (RAG_CHAT_ADMIN_USERS) may supply client audit URLs (pack-agent-composer-d00da62142),
    # and only configured or allow-listed audit API origins are accepted (issue #28).
    # An apply or git ops writes to the server's checkouts and commits with its audit token, so those
    # need an admin too (pack-agent-composer-2fe954ccc8).
    writes = request.apply or (request.git_ops is not None and request.git_ops.enabled)
    if request.audit_api_url or request.audit_api_base or writes:
        await require_admin(auth)
    for field, value in (("audit_api_url", request.audit_api_url), ("audit_api_base", request.audit_api_base)):
        if value:
            configured = (AUDIT_API_URL, AUDIT_PACK_BASE_URL)
            problem = check_audit_url(value, field, allowlist=AUDIT_API_ALLOWED_HOSTS, configured=configured)
            if not problem:  # an allow-listed name must not resolve to a link-local address
                problem = await check_resolved(value, field, configured=configured)
            if problem:
                raise HTTPException(status_code=422, detail=problem)

    # With no audit API nothing is validated, so nothing may be written: an apply (or git ops,
    # which follow one) would land an unchecked patch.
    if writes and not (request.audit_api_url or AUDIT_API_URL):
        raise HTTPException(
            status_code=422,
            detail="apply and git_ops need an audit API to validate the patch: set AUDIT_API_URL or send audit_api_url.",
        )

    # The auditor's /audit/git/* routes take the audit token (issue #105): without one the
    # branch/commit/push calls would go unauthenticated, so refuse before any work.
    if request.git_ops is not None and request.git_ops.enabled and not AUDIT_API_TOKEN:
        raise HTTPException(
            status_code=422,
            detail="git_ops needs the audit API token: set AI_AUDIT_API_TOKEN.",
        )

    # Only an auto_fix run applies its patch, and git ops commit an applied patch: any other
    # combination would finish as "completed" without the write it was asked for.
    if request.apply and request.mode != "auto_fix":
        raise HTTPException(status_code=422, detail=f"apply needs mode 'auto_fix', not {request.mode!r}.")
    if request.git_ops is not None and request.git_ops.enabled and not request.apply:
        raise HTTPException(status_code=422, detail="git_ops needs 'apply' (with mode 'auto_fix'): it commits the applied patch.")

    if not request.diff and not request.compare_branch and not request.pack_id:
        raise HTTPException(
            status_code=422,
            detail="Provide 'diff' (unified diff text), 'compare_branch', or 'pack_id'.",
        )
    if not request.repo and not request.pack_id:
        raise HTTPException(status_code=422, detail="Provide 'repo' (or 'pack_id' to take it from the pack).")

    job_id = f"repair-{secrets.token_hex(8)}"
    result = RepairResult(
        job_id=job_id,
        repo=request.repo,
        status="pending",
        mode=request.mode,
        created_at=utc_now_iso("auto"),
    )
    if not _store_job(result, owner=auth.user_id):
        raise HTTPException(status_code=503, detail="Too many repair jobs are running; try again later.")

    # Use configured AUDIT_API_URL as default when the client doesn't override it
    effective_audit_url = (request.audit_api_url or "").strip() or AUDIT_API_URL

    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def emit(event: str, data: Any) -> None:
        queue.put_nowait(_sse(event, data))

    async def run_job() -> None:
        _update_job(job_id, status="running")
        await emit("started", {"job_id": job_id, "repo": request.repo, "mode": request.mode})

        iterations: list[dict] = []
        final_patch = ""     # last patch proposed
        accepted_patch = ""  # last patch no validation rejected: the only one we may apply
        error_msg = ""

        try:
            # Resolve the agent pack (if any) before anything else: it may supply
            # the repo name and the context block.  Fails soft — warnings only.
            repo = request.repo
            pack_block = ""
            pack_ctx = None
            if request.pack_id:
                pack_ctx = await fetch_pack_context(
                    request.pack_id,
                    request.audit_api_base or AUDIT_PACK_BASE_URL,
                    timeout_s=AUDIT_PACK_TIMEOUT_S,
                )
                if pack_ctx.warning:
                    log.warning("Repair %s: %s", job_id, pack_ctx.warning)
                    await emit("warning", {"job_id": job_id, "pack_id": request.pack_id, "message": pack_ctx.warning})
                if pack_ctx.ok:
                    write_ops = bool(request.apply or (request.git_ops and request.git_ops.enabled))
                    repo, repo_warning, repo_error = resolve_repo(request.repo, pack_ctx.repo, write_ops=write_ops)
                    if repo_error:
                        await emit("error", {"job_id": job_id, "message": repo_error})
                        _update_job(job_id, status="failed", error=repo_error, completed_at=utc_now_iso("auto"))
                        return
                    if repo_warning:
                        await emit("warning", {"job_id": job_id, "pack_id": request.pack_id, "message": repo_warning})
                    pack_block = pack_ctx.block
                    _update_job(job_id, repo=repo)
                    await emit("pack_loaded", {
                        "job_id": job_id,
                        "pack_id": pack_ctx.pack_id,
                        "title": pack_ctx.title,
                        "repo": repo,
                    })
            if not repo:
                msg = (
                    "No repo: 'repo' was empty and the pack could not be loaded"
                    if request.pack_id else "No repo given."
                )
                await emit("error", {"job_id": job_id, "message": msg})
                _update_job(job_id, status="failed", error=msg, completed_at=utc_now_iso("auto"))
                return

            # If compare_branch given, fetch raw diff via the audit API
            diff_text = request.diff
            if not diff_text and request.compare_branch:
                diff_text, diff_error = await _fetch_diff_from_branch(
                    repo, request.compare_branch, effective_audit_url
                )
                if diff_error:
                    await emit("error", {"job_id": job_id, "message": diff_error})
                    _update_job(job_id, status="failed", error=diff_error, completed_at=utc_now_iso("auto"))
                    return

            # Run the multi-model repair loop
            effective_request = request.model_copy(update={
                "repo": repo,
                "diff": diff_text,
                "audit_api_url": effective_audit_url,
                "pack_context": pack_block,  # always server-populated
            })
            # Related code from the code collection, embedded like the collection was (#35).
            code_snippets: list[str] = []
            if QDRANT_URL:
                found = await fetch_code_snippets(
                    code_query(diff_text, pack_block, pack_ctx.title if pack_ctx and pack_ctx.ok else ""),
                    repo=repo,
                )
                code_snippets = found.snippets
                if found.warning:
                    log.warning("Repair %s: %s", job_id, found.warning)
                    await emit("warning", {"job_id": job_id, "message": found.warning})

            async for iteration in repair_loop(effective_request, code_snippets=code_snippets):
                iter_dict = iteration.model_dump()
                iterations.append(iter_dict)
                final_patch = iteration.patch or final_patch
                if _patch_passed(iteration):
                    accepted_patch = iteration.patch
                await emit("iteration", iter_dict)

                # In auto_fix mode, stop once both static audit AND test suite pass.
                # The multi_model loop also breaks on this condition; this guard
                # covers the case where the caller set validate_tests=False.
                if request.mode == "auto_fix" and iteration.validation_passed is True:
                    tests_skipped = not getattr(request, "validate_tests", True)
                    test_ok = (
                        tests_skipped
                        or iteration.test_validation_passed is None   # endpoint not available
                        or iteration.test_validation_passed is True
                    )
                    if test_ok:
                        break

            # Report (and apply) the last patch that passed, never a rejected one.
            final_patch = accepted_patch or final_patch

            # Apply in-place if requested
            applied = False
            repo_path = None
            branch = ""
            commit_sha = ""
            push_url = ""
            git_error = ""
            if request.apply and request.mode == "auto_fix" and accepted_patch:
                # One job at a time per checkout, from the apply to the push: a commit lands on whatever
                # branch is checked out, so another job's branch must not get in between.
                async with _checkout_lock(repo):
                    try:
                        repo_path = await _resolve_repo_path(repo)
                        if repo_path:
                            # git apply runs as a subprocess: keep it off the event loop.
                            await asyncio.to_thread(apply_inplace, repo_path, accepted_patch)
                            applied = True
                        else:
                            error_msg = f"Patch generated but not applied: no local checkout for {repo!r}"
                            if not ECOSYSTEM_CONFIG_PATH:
                                error_msg += " (ECOSYSTEM_CONFIG_PATH is not set)"
                    except Exception as exc:
                        log.warning("apply_inplace failed: %s", exc)
                        error_msg = f"Patch generated but apply failed: {exc}"

                    # Git operations after successful apply
                    if applied and request.git_ops and request.git_ops.enabled:
                        branch, commit_sha, push_url, git_error = await _run_git_ops(
                            job_id=job_id,
                            final_patch=final_patch,
                            git_ops=request.git_ops,
                            repo=repo,
                            audit_api_url=effective_audit_url,
                        )
            elif request.apply and request.mode == "auto_fix" and final_patch:
                error_msg = "No patch passed validation; nothing was applied."

            # Tell the audit API the pack is resolved — only after a clean, applied
            # auto_fix (``applied`` implies the applied patch itself passed validation).
            # Best-effort: older audit APIs lack the endpoint (404/405).
            if (
                REPAIR_PACK_STATUS_CALLBACK
                and request.pack_id
                and pack_ctx is not None
                and pack_ctx.ok
                and applied
                and not git_error  # an uncommitted or unpushed fix isn't delivered yet
            ):
                status_err = await report_pack_status(
                    request.pack_id,
                    request.audit_api_base or AUDIT_PACK_BASE_URL,
                    "resolved",
                    note=(
                        f"Resolved by rag-chat repair job {job_id}"
                        + (f", branch {branch}" if branch else "")
                        + (f", commit {commit_sha[:12]}" if commit_sha else "")
                    ),
                    api_token=AUDIT_API_TOKEN,
                    timeout_s=AUDIT_PACK_TIMEOUT_S,
                )
                if status_err:
                    log.info("Repair %s: pack status callback skipped: %s", job_id, status_err)

            # An apply was asked for and nothing was applied, or its git ops failed: the job failed at its
            # task, whatever else it produced. "completed" would read as success to anything keying on status.
            not_applied = request.apply and request.mode == "auto_fix" and not applied
            status = "failed" if (not_applied or git_error) else "completed"
            _update_job(
                job_id,
                status=status,
                iterations=iterations,
                final_patch=final_patch,
                patch_validated=bool(accepted_patch),
                applied=applied,
                branch=branch,
                commit_sha=commit_sha,
                push_url=push_url,
                git_error=git_error,
                error=error_msg,
                completed_at=utc_now_iso("auto"),
            )
            await emit("complete", {
                "job_id":      job_id,
                "status":      status,
                "final_patch": final_patch,
                "patch_validated": bool(accepted_patch),
                "applied":     applied,
                "branch":      branch,
                "commit_sha":  commit_sha,
                "push_url":    push_url,
                "git_error":   git_error,
                "iterations":  len(iterations),
                "error":       error_msg,
            })

        except asyncio.CancelledError:  # server shutdown
            _update_job(job_id, status="failed", error="cancelled", completed_at=utc_now_iso("auto"))
            raise
        except Exception as exc:
            log.exception("Repair job %s failed: %s", job_id, exc)
            _update_job(job_id, status="failed", error=str(exc), completed_at=utc_now_iso("auto"))
            await emit("error", {"job_id": job_id, "message": str(exc)})
        finally:
            queue.put_nowait(None)  # end of stream

    task = asyncio.create_task(run_job(), name=job_id)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)

    async def event_stream():
        # Only relays events: a disconnect cancels this generator, not the job.
        while (item := await queue.get()) is not None:
            yield item


    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, auth: AuthContext = Depends(require_user)) -> dict[str, Any]:
    """Retrieve the current state of a repair job: only its owner may (issue #104). Someone
    else's job is a 404, like a missing one, so a job id is never confirmed to exist."""
    job = _get_job(job_id)
    if job is None or job.pop("owner", None) != auth.user_id:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
    return job


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _fetch_diff_from_branch(
    repo: str,
    compare_branch: str,
    audit_api_url: str,
) -> tuple[str, str]:
    """Ask the audit API for the raw diff between *compare_branch* and HEAD.

    Returns ``(diff_text, error_message)``.  On success, error_message is "".
    On failure, diff_text is "" and error_message describes exactly what went wrong.

    Uses ``POST /audit/git/diff`` — the audit API is the authority on repo paths
    and git operations; rag-chat has no local access to the ecosystem config.
    """
    import httpx

    if not audit_api_url:
        return "", "No audit_api_url configured — cannot generate diff from branch."

    try:
        async with audit_client(timeout=35) as client:
            r = await client.post(
                f"{audit_api_url.rstrip('/')}/audit/git/diff",
                json={"repo": repo, "compare_branch": compare_branch},
                headers=audit_auth_headers(audit_api_url, AUDIT_API_TOKEN),
            )
    except httpx.ConnectError:
        return "", f"Audit API unreachable at {audit_api_url}."
    except Exception as exc:
        return "", f"Audit API request failed: {exc}"

    try:
        data = r.json()
    except Exception:
        return "", f"Audit API returned non-JSON (status {r.status_code})."
    if not isinstance(data, dict):
        return "", f"Audit API returned an unexpected JSON shape (status {r.status_code})."

    if r.status_code == 404:
        return "", str(data.get("error") or f"Repo {repo!r} not found in audit API ecosystem config.")

    if r.status_code != 200 or data.get("error"):
        reason = data.get("reason") or ""
        error = str(data.get("error") or f"Audit API returned status {r.status_code}.")
        # Append a hint for the most common mistake
        if reason == "branch_not_found":
            error += (
                f" Check available branches via GET {audit_api_url}/audit/repos/status"
                f" — the repo may be on a feature branch with no local {compare_branch!r} ref."
            )
        return "", error

    diff_text = data.get("diff") or ""
    if not isinstance(diff_text, str):
        return "", f"Audit API returned a non-text diff (status {r.status_code})."
    if data.get("is_empty") or not diff_text.strip():
        return "", (
            f"Diff between {compare_branch!r} and HEAD is empty — "
            f"the branches are identical or {compare_branch!r} is the current HEAD."
        )

    return diff_text, ""


async def _resolve_repo_path(repo: str):
    """Best-effort: find the local path for a named repo.

    Reads the ai-code-auditor ecosystem config if it's on this host.
    Returns None if the path cannot be determined. The file read and path checks run in a
    worker thread, off the event loop.
    """
    if not ECOSYSTEM_CONFIG_PATH:
        log.warning("ECOSYSTEM_CONFIG_PATH is not set: cannot resolve a local checkout for %r", repo)
        return None
    return await asyncio.to_thread(_find_repo_path, ECOSYSTEM_CONFIG_PATH, repo)


def _find_repo_path(config_path: str, repo: str):
    from pathlib import Path

    try:
        import yaml
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        for entry in raw.get("repos", []):
            if entry.get("name") == repo and entry.get("enabled", True):
                p = Path(entry["path"])
                if p.exists():
                    return p
    except Exception as exc:
        log.debug("Could not read ecosystem config: %s", exc)
    return None


def _json_object(response: Any) -> dict[str, Any] | None:
    """The response body as a JSON object, or None when it isn't one."""
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


async def _run_git_ops(
    *,
    job_id: str,
    final_patch: str,
    git_ops: GitOpsConfig,
    repo: str,
    audit_api_url: str,
) -> tuple[str, str, str, str]:
    """Call the audit API git endpoints after a successful apply.

    Returns (branch, commit_sha, push_url, git_error).
    git_error is non-empty on partial failure (e.g. commit succeeded but push failed);
    the apply is already done at this point so we don't raise.
    """
    import httpx

    base = audit_api_url.rstrip("/")
    branch = ""
    commit_sha = ""
    push_url = ""
    error_parts: list[str] = []
    if not AUDIT_API_TOKEN:  # run_repair refuses this first; never call /audit/git/* unauthenticated
        return branch, commit_sha, push_url, "git ops skipped: AI_AUDIT_API_TOKEN is not set"
    auth_headers = audit_auth_headers(audit_api_url, AUDIT_API_TOKEN)
    if not auth_headers:
        return branch, commit_sha, push_url, (
            "git ops skipped: AI_AUDIT_API_TOKEN is not sent over plain HTTP to an unlisted host"
        )

    try:
        async with audit_client(timeout=60) as client:
            # 1. Create repair branch
            slug = job_id.replace("repair-", "")
            r = await client.post(
                f"{base}/audit/git/branch",
                headers=auth_headers,
                json={
                    "repo":        repo,
                    "slug":        slug,
                    "base_branch": git_ops.base_branch,
                },
            )
            if r.status_code == 200:
                try:
                    body = r.json()
                except ValueError:
                    body = None
                branch = body.get("branch") if isinstance(body, dict) else None
                if not isinstance(branch, str) or not branch.strip():
                    # No branch name: committing now would land on whatever is checked out.
                    error_parts.append("branch creation failed: response named no branch")
                    return "", commit_sha, push_url, "; ".join(error_parts)
                log.info("Git ops: created branch %r for job %s", branch, job_id)
            else:
                error_parts.append(f"branch creation failed ({r.status_code}): {r.text[:200]}")
                # Don't proceed to commit/push if branch creation failed
                return branch, commit_sha, push_url, "; ".join(error_parts)

            # 2. Commit
            if git_ops.commit:
                commit_msg = (
                    f"repair: {slug}\n\n"
                    f"Auto-generated by ai-code-auditor repair loop (job {job_id}).\n"
                    f"Repo: {repo}"
                )
                r = await client.post(
                    f"{base}/audit/git/commit",
                    headers=auth_headers,
                    json={
                        "repo":         repo,
                        "message":      commit_msg,
                        "patch":        final_patch,
                        "author_name":  git_ops.author_name,
                        "author_email": git_ops.author_email,
                    },
                )
                data = _json_object(r) if r.status_code == 200 else None
                if r.status_code == 200 and data is None:
                    # The commit may have landed, but we can't tell which: don't push blind.
                    error_parts.append("commit response unreadable: expected a JSON object")
                elif r.status_code == 200:
                    commit_sha = str(data.get("sha") or "")
                    if data.get("skipped") or not commit_sha:
                        # The patch was just applied, so an empty commit means it was left behind (the audit
                        # server doesn't stage secret-like paths): not delivered, and there is nothing to push.
                        log.warning("Git ops: the audit server reported no commit for job %s", job_id)
                        error_parts.append("commit skipped: the audit server reported no commit")
                        commit_sha = ""  # a skipped commit may name the current HEAD: not ours to push or report
                    else:
                        log.info(
                            "Git ops: committed %s (%d files) for job %s",
                            commit_sha[:12], data.get("files_staged", 0), job_id,
                        )
                else:
                    error_parts.append(f"commit failed ({r.status_code}): {r.text[:200]}")

            # 3. Push (only attempt when commit succeeded)
            if git_ops.push and not git_ops.commit:
                error_parts.append("push skipped: push needs commit enabled (nothing was committed)")
            if git_ops.push and commit_sha:
                r = await client.post(
                    f"{base}/audit/git/push",
                    headers=auth_headers,
                    json={
                        "repo":   repo,
                        "branch": branch,
                        "remote": git_ops.remote,
                    },
                )
                data = _json_object(r) if r.status_code == 200 else None
                if r.status_code == 200 and data is None:
                    error_parts.append("push response unreadable: expected a JSON object")
                elif r.status_code == 200:
                    if data.get("pushed"):
                        push_url = str(data.get("remote_url") or "")
                        log.info("Git ops: pushed %r → %s", branch, push_url)
                    else:
                        reason = data.get("skipped_reason", "unknown")
                        log.info("Git ops: push skipped — %s", reason)
                        error_parts.append(f"push skipped: {reason}")
                else:
                    error_parts.append(f"push failed ({r.status_code}): {r.text[:200]}")

    except Exception as exc:
        # Name the type: a timeout has no message, and an empty git_error reads as success.
        reason = f"{type(exc).__name__}: {exc}"[:300]
        log.warning("Git ops failed for job %s: %s", job_id, reason)
        error_parts.append(reason)

    git_error = "; ".join(error_parts)
    return branch, commit_sha, push_url, git_error
