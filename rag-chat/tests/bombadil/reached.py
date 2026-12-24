"""Fail a passing run that never reached what the properties are about.

    python reached.py out/ui/trace.jsonl

A property over "every reply that failed" holds when none did. probe.js counts the events the properties depend
on; each must have happened at least once.
"""

import json
import sys
from collections import Counter

REQUIRED = (
    "answered reply",
    "failed reply: error event",
    "failed reply: empty",
    "guard: unsafe",
    "key created",
    "confirm accepted",
    "confirm refused",
    "DELETE api-keys",
    "DELETE conversations",
)


def reached(trace) -> Counter:
    """The highest count of each event over the trace's states (counts live in the tab, so they only grow)."""
    seen: Counter = Counter()
    for line in trace:
        for snapshot in json.loads(line).get("snapshots", []):
            value = snapshot.get("value")
            if isinstance(value, dict) and isinstance(value.get("seen"), dict):
                seen |= Counter(value["seen"])
    return seen


def main(path: str) -> int:
    with open(path, encoding="utf-8") as trace:
        seen = reached(trace)
    for event, count in sorted(seen.items()):
        print(f"{count:5d}  {event}")
    missing = [event for event in REQUIRED if not seen[event]]
    if missing:
        print(f"This run proves little: it never saw {', '.join(missing)}. Give it a longer TIME_LIMIT.", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
