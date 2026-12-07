import logging
import sys

log = logging.getLogger(__name__)


def handle(item):
    log.debug("got %r", item)
    return item


def main():
    print("usage: tool <item>", file=sys.stderr)  # noqa: T201 CLI usage text, to stderr
