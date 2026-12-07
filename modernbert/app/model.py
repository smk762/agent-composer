"""Lazy ModernBERT model lifecycle (unloaded -> cpu -> gpu) with keep-alive timers
(MODERNBERT_KEEP_ALIVE_GPU / _CPU) that demote to CPU and then unload after idle.
"""

import asyncio
import gc
import logging
import os
import time
from contextlib import asynccontextmanager
from enum import Enum
from typing import AsyncIterator, Optional

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """The model can't be made ready (load or GPU move failed). The API answers 503."""


class ModelState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    CPU = "cpu"
    GPU = "gpu"
    ERROR = "error"


class ModelManager:
    """
    Three-state lifecycle: unloaded → cpu → gpu.

    keep_alive_gpu  seconds on GPU after last use before demoting to CPU  (-1 = forever, 0 = immediate)
    keep_alive_cpu  seconds on CPU after GPU eviction before full unload  (-1 = forever, 0 = immediate)

    The CPU stage follows any demotion, idle or ``evict()``: a keep_alive_gpu of -1 only
    stops the idle demotion, it doesn't keep an evicted model in RAM.

    Inference must hold a lease (``async with manager.use(): ...``) for as long as it touches
    ``model``/``tokenizer``. Demotion and unload wait until no lease is held, and the idle timer
    only starts when the last lease is released.
    """

    def __init__(self) -> None:
        self.model_id: str = os.environ.get("MODERNBERT_MODEL", "answerdotai/ModernBERT-base")
        self.task: str = os.environ.get("MODERNBERT_TASK", "zero_shot")
        self._target_device: str = os.environ.get("MODERNBERT_DEVICE", "auto")
        self.keep_alive_gpu: float = float(os.environ.get("MODERNBERT_KEEP_ALIVE_GPU", "300"))
        self.keep_alive_cpu: float = float(os.environ.get("MODERNBERT_KEEP_ALIVE_CPU", "0"))

        self._state: ModelState = ModelState.UNLOADED
        self._error: Optional[str] = None
        self._model = None
        self._tokenizer = None
        self._num_labels: Optional[int] = None  # head size of the loaded classify model
        self._last_used: float = 0.0
        self._lock: asyncio.Lock = asyncio.Lock()
        self._evict_task: Optional[asyncio.Task] = None
        self._in_use: int = 0
        self._idle: asyncio.Event = asyncio.Event()
        self._idle.set()

    # ------------------------------------------------------------------ props

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    def effective_device(self) -> str:
        if self._target_device == "cpu":
            return "cpu"
        if self._target_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self._target_device

    def current_device(self) -> str:
        if self._model is None:
            return "none"
        try:
            return str(next(self._model.parameters()).device)
        except StopIteration:
            return "unknown"

    # ------------------------------------------------------------------ load

    def _load_dtype(self):
        """fp16 on CUDA; fp32 on CPU, where many kernels have no Half implementation."""
        return torch.float16 if self.effective_device().startswith("cuda") else torch.float32

    def _load_sync(self, num_labels: int):
        """Load and return ``(tokenizer, model)``; the caller installs them, so a load whose
        caller was cancelled leaves nothing behind."""
        dtype = self._load_dtype()
        logger.info("Loading %s (task=%s, %s)", self.model_id, self.task, dtype)
        tok = AutoTokenizer.from_pretrained(self.model_id)
        if self.task == "classify":
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id, num_labels=num_labels, torch_dtype=dtype
            )
        else:
            model = AutoModel.from_pretrained(self.model_id, torch_dtype=dtype)
        model.eval()
        return tok, model  # stays on CPU until _promote

    async def _do_load(self, num_labels: Optional[int]) -> None:
        num_labels = num_labels or 2
        self._state = ModelState.LOADING
        loop = asyncio.get_event_loop()
        try:
            tok, model = await loop.run_in_executor(None, lambda: self._load_sync(num_labels))
        except asyncio.CancelledError:
            # The load thread can't be stopped; its result is dropped. Never stay in LOADING:
            # nothing would ever move the manager out of it again.
            self._state = ModelState.UNLOADED
            raise
        except Exception as exc:
            self._state = ModelState.ERROR
            self._error = str(exc)
            logger.error("Load failed: %s", exc)
            raise
        self._tokenizer, self._model = tok, model
        self._num_labels = num_labels if self.task == "classify" else None
        self._state = ModelState.CPU
        self._error = None
        logger.info("Model on CPU — %s", self.model_id)

    # ------------------------------------------------------------------ move

    async def _promote(self) -> None:
        device = self.effective_device()
        if device == "cpu":
            return  # CPU-only config; CPU counts as ready
        loop = asyncio.get_event_loop()
        fut = loop.run_in_executor(None, lambda: self._model.to(device))
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            # The move carries on in its thread whatever happens here. Wait for it with the
            # lock still held, so the state says where the weights really are (else a model
            # the manager thinks is on CPU would hold VRAM that evict() never frees).
            while not fut.done():
                try:
                    await asyncio.wait({fut})
                except asyncio.CancelledError:
                    pass
            if not fut.cancelled() and fut.exception() is None:
                self._state = ModelState.GPU
            raise
        except Exception as exc:
            # A failed move (no CUDA, OOM) can leave the weights split across devices.
            # Record it, then put them all back on the CPU, or drop the model if that fails
            # too, so the state never claims a model that can't run.
            self._error = f"GPU promotion failed: {exc}"
            logger.error("GPU promotion failed: %s", exc)
            await self._recover_on_cpu(loop)
            raise ModelUnavailableError(f"model {self.model_id} unavailable") from exc
        self._state = ModelState.GPU
        self._error = None
        logger.debug("Model → GPU")

    async def _recover_on_cpu(self, loop) -> None:
        """After a failed move: all weights on the CPU (state CPU), else unloaded."""
        try:
            await loop.run_in_executor(None, lambda: self._model.to("cpu"))
            torch.cuda.empty_cache()
            self._state = ModelState.CPU
        except Exception:
            logger.exception("Could not move the model back to CPU; unloading it")
            self._unload_locked()

    async def _demote(self) -> None:
        if self._model is None:
            return
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, lambda: self._model.to("cpu"))
        except Exception as exc:
            # A partial move leaves the weights split across devices: never stay GPU.
            self._error = f"GPU demotion failed: {exc}"
            logger.error("GPU demotion failed (%s); unloading the model", exc)
            self._unload_locked()
            return
        torch.cuda.empty_cache()
        self._state = ModelState.CPU
        logger.debug("Model → CPU")

    # ------------------------------------------------------------------ public

    async def _make_ready(self, num_labels: Optional[int]) -> None:
        # Caller holds self._lock.
        if (num_labels and self._num_labels is not None and num_labels != self._num_labels
                and self._state in (ModelState.CPU, ModelState.GPU)):
            # A classify head is sized at load: one for another label count would hand back
            # logits for the wrong classes. Reload once the current leases are done.
            logger.info("Reloading %s for %d labels (loaded with %d)",
                        self.model_id, num_labels, self._num_labels)
            await self._idle.wait()
            self._unload_locked()
        if self._state == ModelState.GPU:
            pass
        elif self._state == ModelState.CPU:
            await self._promote()
        else:
            # UNLOADED / ERROR. LOADING too: a load only runs under the lock and never ends
            # in LOADING, so seeing it here means a stale state; load again rather than hand
            # out a lease on a model that isn't there.
            await self._do_load(num_labels)
            await self._promote()

    async def _make_ready_or_arm(self, num_labels: Optional[int]) -> None:
        # Caller holds self._lock. A failed or cancelled make-ready can still leave a model
        # resident (e.g. a promote that finished after its caller was cancelled): give it an
        # idle timer, or nothing would ever evict it.
        try:
            await self._make_ready(num_labels)
        except BaseException as exc:
            if self._in_use == 0 and self._state in (ModelState.CPU, ModelState.GPU):
                self._arm_evict()
            if isinstance(exc, Exception) and not isinstance(exc, ModelUnavailableError):
                raise ModelUnavailableError(f"model {self.model_id} unavailable") from exc
            raise

    async def ensure_ready(self, num_labels: Optional[int] = None) -> None:
        """Guarantee model is on GPU (or CPU if MODERNBERT_DEVICE=cpu) and reset keep-alive.

        ``num_labels`` sizes a classify head (default: keep the loaded one, else 2); a
        different count from the loaded head's reloads the model.

        Does not protect a following inference; use ``use()`` for that.
        """
        async with self._lock:
            await self._make_ready_or_arm(num_labels)
            self._last_used = time.time()
            if self._in_use == 0:
                self._arm_evict()

    @asynccontextmanager
    async def use(self, num_labels: Optional[int] = None) -> AsyncIterator["ModelManager"]:
        """Make the model ready and hold it for the whole block.

        While any lease is held the model is neither demoted nor unloaded. Don't call
        ``ensure_ready``/``evict``/``unload`` inside the block: they take the lock that a
        waiting demote/unload holds, which would deadlock.
        """
        async with self._lock:
            await self._make_ready_or_arm(num_labels)
            self._in_use += 1
            self._idle.clear()
            if self._evict_task and not self._evict_task.done():
                self._evict_task.cancel()
        try:
            yield self
        finally:
            self._in_use -= 1
            self._last_used = time.time()
            if self._in_use == 0:
                self._idle.set()
                self._arm_evict()

    async def evict(self) -> None:
        """Move GPU → CPU without full unload (waits for in-flight inference).

        Starts the CPU-stage timer, so ``keep_alive_cpu`` still decides when the model
        leaves RAM (0: at once, -1: never), whatever ``keep_alive_gpu`` is (#52).
        """
        async with self._lock:
            await self._idle.wait()
            if self._state == ModelState.GPU:
                await self._demote()
                if self._state == ModelState.CPU:
                    self._arm_evict()

    def _unload_locked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            torch.cuda.empty_cache()
        self._num_labels = None
        self._state = ModelState.UNLOADED
        logger.info("Model unloaded")

    async def unload(self) -> None:
        """Full unload; frees both VRAM and RAM (waits for in-flight inference)."""
        async with self._lock:
            await self._idle.wait()
            if (self._evict_task and not self._evict_task.done()
                    and self._evict_task is not asyncio.current_task()):
                self._evict_task.cancel()
            self._unload_locked()

    # ------------------------------------------------------------------ timer

    def _arm_evict(self) -> None:
        if self._evict_task and not self._evict_task.done():
            self._evict_task.cancel()
        self._evict_task = asyncio.create_task(self._eviction_loop())

    async def _eviction_loop(self) -> None:
        # Armed when the model goes idle (last lease released, or ensure_ready with no lease);
        # any new lease cancels it. A stage that finds a lease held just stops: its release re-arms.
        try:
            # --- GPU keep-alive ---
            # On a CPU-only device the model lives in CPU state, which is its resident
            # state: it gets the same keep-alive before the CPU stage below.
            resident_cpu = self._state == ModelState.CPU and self.effective_device() == "cpu"
            if self._state == ModelState.GPU or resident_cpu:
                # A negative GPU keep-alive pins the resident model. It skips only this
                # step: a model evicted to the CPU still gets the CPU stage (#52).
                if self.keep_alive_gpu < 0:
                    return
                if self.keep_alive_gpu > 0:
                    await asyncio.sleep(self.keep_alive_gpu)
                async with self._lock:
                    if self._in_use:
                        return
                    if self._state == ModelState.GPU:
                        await self._demote()
                    elif not (resident_cpu and self._state == ModelState.CPU):
                        return
            elif self._state != ModelState.CPU:
                return  # unloaded / error: nothing to evict

            # --- CPU keep-alive --- (after a GPU→CPU demotion or an evict, or CPU-resident to begin with)
            if self.keep_alive_cpu < 0:
                return  # stay on CPU forever
            if self.keep_alive_cpu > 0:
                await asyncio.sleep(self.keep_alive_cpu)
            async with self._lock:
                if self._state != ModelState.CPU or self._in_use:
                    return
                self._unload_locked()
        except asyncio.CancelledError:
            pass
        except Exception:
            # Never let the timer die silently with the model stranded: log it, and drop
            # the model so the state is consistent and the next request reloads it.
            logger.exception("Eviction timer failed; unloading the model")
            async with self._lock:
                if not self._in_use:
                    self._unload_locked()
