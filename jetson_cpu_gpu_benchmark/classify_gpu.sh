#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task classify --backend gpu "$@"
