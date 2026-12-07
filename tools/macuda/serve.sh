#!/usr/bin/env bash
# serve.sh PORT [server/app.py arguments]: QEngine's server (OpenAI + Anthropic API, monitoring on :9393) for
# Qwen4-35B-A3B on one RTX 3090 through the macuda shim. Needs the engine (tools/macuda/build.sh), the Python
# environment (python3.10 -m venv .venv && .venv/bin/pip install -r requirements-macos.txt) and the firmware server.
#
#   tools/macuda/serve.sh 8080 --model /path/to/Qwen4-35B-A3B-INT4-DenseINT8-QEngine
#
# Defaults (each overridable): QEmac's standard setup, 215K context with drafting (--max-ctx 220160 --mtp-k 3, one
# sequence slot) and the shim settings of docs/macos.md. Arguments given here come after the defaults and win.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PORT="${1:-8080}"
shift || true

export TINYNV_FW_SERVER=1
export TINYNV_SOCKET="${TINYNV_SOCKET:-/tmp/tinygpu-fw.sock}"
export TINYNV_SHORT_FIRST_CHAIN="${TINYNV_SHORT_FIRST_CHAIN:-32}"
export TINYNV_GRAPH_RESIDENT="${TINYNV_GRAPH_RESIDENT:-1}"
export FLASH_HCL2="${FLASH_HCL2:-0}"
export FLASH_NGRAM_PIN="${FLASH_NGRAM_PIN:-0}"
export FLASH_NGRAM_RAM="${FLASH_NGRAM_RAM:-1}"
export FLASH_MAX_SEQS="${FLASH_MAX_SEQS:-1}"
export FLASH_GRAPH_MB="${FLASH_GRAPH_MB:-64}"
export QE_LIB="${QE_LIB:-$ROOT/build-macuda/libqflash_q35.dylib}"
PY="${PYTHON:-$ROOT/.venv/bin/python}"

[ -f "$QE_LIB" ] || { echo "serve.sh: no engine library at $QE_LIB (build it: tools/macuda/build.sh)" >&2; exit 1; }
[ -x "$PY" ] || { echo "serve.sh: no Python at $PY (python3.10 -m venv .venv && .venv/bin/pip install -r requirements-macos.txt)" >&2; exit 1; }
[ -S "$TINYNV_SOCKET" ] || { echo "serve.sh: the firmware server's socket $TINYNV_SOCKET is missing (is tinygpu-fw-server running?)" >&2; exit 1; }

exec "$PY" server/app.py --host 127.0.0.1 --port "$PORT" --devices 0 --max-ctx 220160 --mtp-k 3 "$@"
