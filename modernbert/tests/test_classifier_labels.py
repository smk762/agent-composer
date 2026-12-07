"""Classifier label handling. No torch or GPU needed: torch and transformers are stubbed.

Run from modernbert/: python -m pytest tests/test_classifier_labels.py -v
"""
import asyncio
import contextlib
import os
import sys
import threading
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class _Vec(list):
    """Just enough of a tensor for the supervised path: ``.squeeze(0).cpu().tolist()``."""

    def squeeze(self, _dim):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self)


def _stub_torch() -> None:
    torch = sys.modules.get("torch")
    if torch is None:
        torch = types.ModuleType("torch")
        torch.float16, torch.float32 = "float16", "float32"
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
        sys.modules["torch"] = torch
    if getattr(torch, "__file__", None):
        return  # real torch
    torch.Tensor = getattr(torch, "Tensor", object)
    torch.no_grad = contextlib.nullcontext
    torch.softmax = lambda logits, dim: _Vec(logits)
    torch.sigmoid = lambda logits: _Vec(logits)
    if "torch.nn" not in sys.modules:
        nn = types.ModuleType("torch.nn")
        functional = types.ModuleType("torch.nn.functional")
        nn.functional = functional
        torch.nn = nn
        sys.modules["torch.nn"] = nn
        sys.modules["torch.nn.functional"] = functional
    if "transformers" not in sys.modules:
        tf = types.ModuleType("transformers")
        tf.AutoModel = tf.AutoModelForSequenceClassification = tf.AutoTokenizer = object
        sys.modules["transformers"] = tf


_stub_torch()

from app.classifier import Classifier  # noqa: E402
from app.model import ModelState  # noqa: E402


class FakeManager:
    """A ready manager whose model blocks in its worker thread until released."""

    model_id = "fake"
    task = "classify"
    state = ModelState.GPU

    def __init__(self, logits):
        self.started = threading.Event()
        self.release = threading.Event()
        manager = self

        class Inputs(dict):
            def to(self, _device):
                return self

        self.tokenizer = lambda *a, **k: Inputs()

        def model(**_inputs):
            manager.started.set()
            manager.release.wait(5)
            return types.SimpleNamespace(logits=list(logits))

        self.model = model

    def current_device(self):
        return "cpu"

    @contextlib.asynccontextmanager
    async def use(self, num_labels=2):
        yield self


async def _until(event: threading.Event) -> None:
    for _ in range(200):
        if event.is_set():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("inference never started")


class SupervisedLabelTests(unittest.IsolatedAsyncioTestCase):
    def _classifier(self, labels, logits) -> Classifier:
        clf = Classifier(FakeManager(logits))
        clf.labels = labels
        clf.threshold = 0.0
        return clf

    async def test_label_update_mid_inference_does_not_rename_scores(self):
        clf = self._classifier(["spam", "ham"], [0.9, 0.1])
        task = asyncio.create_task(clf._supervised("hello", 10, 0.0))
        await _until(clf.manager.started)
        clf.labels = ["x", "y", "z"]  # what update_labels() does first
        clf.manager.release.set()
        res = await task
        self.assertEqual(set(res.raw), {"spam", "ham"})
        self.assertEqual(res.labels[0], "spam")

    async def test_head_and_label_count_mismatch_is_an_error_not_a_truncation(self):
        clf = self._classifier(["a", "b", "c"], [0.9, 0.1])  # head loaded for 2 labels
        clf.manager.release.set()
        with self.assertRaises(RuntimeError):
            await clf._supervised("hello", 10, 0.0)


def _single(seq):
    """One sequence, given bare or as a batch of one. The fake models no batches: a longer
    batch is an error rather than a silent look at its first item."""
    if isinstance(seq, list):
        if len(seq) != 1:
            raise ValueError(f"_TruncatingTokenizer takes one sequence, got a batch of {len(seq)}")
        return seq[0]
    return seq


class _TruncatingTokenizer:
    """Word-level stand-in for an HF tokenizer. A pair costs 3 special tokens, one sequence 2.
    ``truncation=True`` (longest_first) trims the longer sequence first; ``only_first`` trims
    only the first. Either drops tokens from the end, as HF's default truncation side does."""

    def __init__(self, max_length):
        self.max_length = max_length
        self.seen = []

    def num_special_tokens_to_add(self, pair=False):
        return 3 if pair else 2

    def decode(self, ids):
        return " ".join(ids)

    def __call__(self, first, second=None, truncation=False, max_length=None,
                 add_special_tokens=True, **_kw):
        a = _single(first).split()
        if not add_special_tokens:
            return {"input_ids": a}
        b = _single(second).split() if second else []
        specials = self.num_special_tokens_to_add(pair=bool(second))
        while truncation and len(a) + len(b) + specials > max_length:
            if truncation == "only_first":
                if not a:
                    raise ValueError("only_first can't fit: the second sequence is too long")
                a.pop()
            elif len(a) >= len(b):
                a.pop()
            else:
                b.pop()
        self.seen.append(a + b)

        class Inputs(dict):
            def to(self, _device):
                return self

        ids = a + b
        return Inputs(input_ids=[ids], attention_mask=[[1] * len(ids)])


class LongContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_context_never_truncates_away_the_text(self):
        from app.schemas import ClassifyRequest

        manager = FakeManager([0.9, 0.1])
        manager.release.set()
        manager.tokenizer = _TruncatingTokenizer(max_length=16)
        clf = Classifier(manager)
        clf.labels, clf.max_length = ["spam", "ham"], 16

        context = ["old turn " * 20] * 5  # far past max_length on its own
        await clf.classify(ClassifyRequest(text="current message", context=context))

        self.assertTrue(manager.tokenizer.seen)
        self.assertEqual(manager.tokenizer.seen[-1][-2:], ["current", "message"])

    async def test_context_is_trimmed_oldest_first_and_the_text_kept_whole(self):
        from app.schemas import ClassifyRequest

        manager = FakeManager([0.9, 0.1])
        manager.release.set()
        manager.tokenizer = _TruncatingTokenizer(max_length=16)
        clf = Classifier(manager)
        clf.labels, clf.max_length = ["spam", "ham"], 16

        # A text about as long as the context: longest_first would cut both.
        text = " ".join(f"t{i}" for i in range(10))
        context = [f"c{i}a c{i}b c{i}c" for i in range(5)]  # c4 is the newest turn
        await clf.classify(ClassifyRequest(text=text, context=context))

        # 16 - 3 specials - 10 text tokens leaves 3 for context: the newest turn's.
        self.assertEqual(manager.tokenizer.seen[-1], ["c4a", "c4b", "c4c"] + text.split())

    async def test_text_filling_max_length_drops_the_context(self):
        from app.schemas import ClassifyRequest

        manager = FakeManager([0.9, 0.1])
        manager.release.set()
        manager.tokenizer = _TruncatingTokenizer(max_length=8)
        clf = Classifier(manager)
        clf.labels, clf.max_length = ["spam", "ham"], 8

        text = " ".join(f"t{i}" for i in range(10))
        await clf.classify(ClassifyRequest(text=text, context=["earlier turn"]))

        # The context is dropped, so the text goes alone: 8 - 2 single-sequence specials = 6.
        single = manager.tokenizer.num_special_tokens_to_add(pair=False)
        self.assertEqual(manager.tokenizer.seen[-1], text.split()[:8 - single])


if __name__ == "__main__":
    unittest.main()
