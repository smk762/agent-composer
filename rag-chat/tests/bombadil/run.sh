#!/usr/bin/env bash
# Bombadil property tests for rag-chat's UI: the real app with a seeded database and fake backends (serve.py).
#
#   npm ci                                    # once, in this folder
#   PYTHON=/path/to/venv/bin/python ./run.sh  # 60 s; needs rag-chat's requirements.txt installed
#   TIME_LIMIT=10m ./run.sh
#   BOMBADIL_ARGS=--no-sandbox ./run.sh       # where Chrome's sandbox can't start (CI runners)
#
# Needs Chrome or Chromium on PATH, or CHROME=/path/to/chrome. The trace lands in out/ui; step through it with
#   npx bombadil browser inspect out/ui
set -euo pipefail
cd "$(dirname "$0")"
bombadil=node_modules/.bin/bombadil
[[ -x "$bombadil" ]] || { echo "Run npm ci in $PWD first" >&2; exit 2; }

tmp="$(mktemp -d)"
server=""
cleanup() {
  if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi
  rm -rf "$tmp"
}
trap cleanup EXIT

if [[ -n "${CHROME:-}" ]]; then
  ln -s "$CHROME" "$tmp/chromium"
  export PATH="$tmp:$PATH"
fi

mkdir -p out
"${PYTHON:-python3}" serve.py --ready-file "$tmp/url" >out/server.log 2>&1 &
server=$!
for _ in $(seq 1 300); do
  [[ -s "$tmp/url" ]] && break
  kill -0 "$server" 2>/dev/null || break
  sleep 0.1
done
[[ -s "$tmp/url" ]] || { echo "serve.py did not start:" >&2; cat out/server.log >&2; exit 2; }

# shellcheck disable=SC2086  # BOMBADIL_ARGS is a list of flags
status=0
"$bombadil" browser test --headless --exit-on-violation --time-limit "${TIME_LIMIT:-60s}" \
  --output-path out/ui --output-path-overwrite ${BOMBADIL_ARGS:-} "$(cat "$tmp/url")" spec.ts || status=$?
[[ "$status" -eq 0 ]] || exit "$status"
"${PYTHON:-python3}" reached.py out/ui/trace.jsonl
