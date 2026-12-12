"""Model-based test of the SQLite nonce store (#145): hypothesis runs random sequences of claims, clock steps
and cleanups (asked for, or the store's own after a claim) from two workers that share one database, against
a small model of what each should do, and after every step compares the table with the model.

The example tests cover one claim and one cleanup at a time; this checks that no order of them breaks the
rules:
- a nonce claimed again inside its window is refused, so a signed request can't be accepted twice
- cleanup removes a row only when both its clocks are past the window: the signed timestamp and the time
  the store first saw it
- a refused claim changes nothing, and cleanup reports exactly the rows it removed

The clock is the test's own, and so is the dice the store rolls to decide on a cleanup. No network.
"""

import os
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

from app import nonce_store as ns
from app.nonce_store import NonceStore, NonceStoreConfig

T0 = 1_700_000_000
TTL = 100
# The model's own copy of the rule the store is configured by: a request is accepted while its timestamp is
# within SKEW of the clock, and the TTL is never shorter than that.
SKEW = 60
NONCES = ("n1", "n2", "n3", "it's", "")
nonces = st.sampled_from(NONCES)
# Signed timestamps on both sides of the window, and well outside it.
offsets = st.one_of(st.integers(min_value=-SKEW, max_value=SKEW), st.integers(min_value=-3 * TTL, max_value=3 * TTL))
workers = st.integers(min_value=0, max_value=1)


class _Clock:
    """Stands in for the ``time`` module inside the store."""

    def __init__(self) -> None:
        self.now = T0

    def time(self) -> float:
        return self.now + 0.5  # the store truncates to whole seconds


class _Dice:
    """Stands in for ``random``: the next roll is whatever the test sets."""

    def __init__(self) -> None:
        self.roll = 2

    def randint(self, low: int, high: int) -> int:
        return self.roll


class NonceWindow(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.dir = tempfile.mkdtemp(prefix="nonce-model-")
        self.db = os.path.join(self.dir, "nonces.db")
        self.clock, self.dice = _Clock(), _Dice()
        self.patches = [mock.patch.object(ns, "time", self.clock), mock.patch.object(ns, "random", self.dice)]
        for patch in self.patches:
            patch.start()
        cfg = NonceStoreConfig(db_path=self.db, nonce_ttl_s=TTL, cleanup_chance_denom=2)  # a roll of 1 cleans up
        self.stores = [NonceStore(cfg), NonceStore(cfg)]
        self.rows: dict[str, tuple[int, int]] = {}  # nonce -> (signed ts, first seen): what the table should hold
        self.accepted: dict[str, int] = {}  # nonce -> signed ts of the request last accepted with it

    def teardown(self) -> None:
        for patch in self.patches:
            patch.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def _expired(self) -> set[str]:
        """Rows past the window on both clocks."""
        return {nonce for nonce, (ts, seen) in self.rows.items() if max(ts, seen) < self.clock.now - TTL}

    def _table(self) -> dict[str, tuple[int, int]]:
        with closing(sqlite3.connect(self.db)) as conn:
            return {nonce: (ts, seen) for nonce, ts, seen in conn.execute("SELECT nonce, ts, created_at FROM nonces")}

    @rule(worker=workers, nonce=nonces, offset=offsets, cleans_up=st.booleans())
    def claim(self, worker: int, nonce: str, offset: int, cleans_up: bool) -> None:
        ts = self.clock.now + offset
        self.dice.roll = 1 if cleans_up else 2
        if nonce in self.rows:
            with self.assertRaisesValueError():
                self.stores[worker].claim_or_reject(nonce, ts)
            return
        # Not in the table, so the model says: accept. That must never be a request still in its window.
        if nonce in self.accepted:
            assert abs(self.clock.now - self.accepted[nonce]) > SKEW, "the model forgot a nonce inside its window"
        self.stores[worker].claim_or_reject(nonce, ts)
        self.rows[nonce] = (ts, self.clock.now)
        self.accepted[nonce] = ts
        if cleans_up:  # the store's own cleanup, after the claim is committed
            for gone in self._expired():
                del self.rows[gone]

    @precondition(lambda self: self.accepted)
    @rule(worker=workers, data=st.data())
    def replay(self, worker: int, data) -> None:
        """Send an accepted request again, exactly as it was signed."""
        nonce = data.draw(st.sampled_from(sorted(self.accepted)))
        ts = self.accepted[nonce]
        self.dice.roll = 2
        if abs(self.clock.now - ts) <= SKEW:  # the signature check would still pass it: the store must not
            with self.assertRaisesValueError():
                self.stores[worker].claim_or_reject(nonce, ts)
        elif nonce in self.rows:
            with self.assertRaisesValueError():
                self.stores[worker].claim_or_reject(nonce, ts)
        else:
            self.stores[worker].claim_or_reject(nonce, ts)
            self.rows[nonce] = (ts, self.clock.now)

    @rule(seconds=st.one_of(st.integers(min_value=0, max_value=SKEW), st.integers(min_value=-5, max_value=3 * TTL)))
    def step_the_clock(self, seconds: int) -> None:
        self.clock.now += seconds  # mostly forwards; a small step back is a clock correction

    @rule(worker=workers, explicit_now=st.booleans())
    def cleanup(self, worker: int, explicit_now: bool) -> None:
        expired = self._expired()
        removed = self.stores[worker].cleanup(now=self.clock.now) if explicit_now else self.stores[worker].cleanup()
        assert removed == len(expired), (removed, expired)
        for gone in expired:
            del self.rows[gone]

    @invariant()
    def the_table_is_the_model(self) -> None:
        assert self._table() == self.rows

    @invariant()
    def no_row_inside_its_window_is_missing(self) -> None:
        table = self._table()
        for nonce, ts in self.accepted.items():
            if abs(self.clock.now - ts) <= SKEW:
                assert nonce in table, f"{nonce!r} (ts {ts}) is gone at {self.clock.now}"

    def assertRaisesValueError(self):
        return _Raises(ValueError, before=self._table(), table=self._table)


class _Raises:
    """``with``: the block raises ``kind``, and the table is unchanged afterwards."""

    def __init__(self, kind, *, before, table) -> None:
        self.kind, self.before, self.table = kind, before, table

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        assert exc_type is not None and issubclass(exc_type, self.kind), f"expected {self.kind.__name__}, got {exc!r}"
        assert self.table() == self.before, "a refused claim changed the table"
        return True


class NonceStoreModel(unittest.TestCase):
    def test_no_order_of_claims_clock_steps_and_cleanups_reopens_a_window(self) -> None:
        run_state_machine_as_test(NonceWindow, settings=settings(stateful_step_count=30, deadline=None))


if __name__ == "__main__":
    unittest.main()
