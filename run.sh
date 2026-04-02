#!/usr/bin/env bash
# Launch the local voice assistant
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
exec python assistant.py "$@"
