#!/usr/bin/env bash
# Launch the voice assistant Electron app (starts server automatically)
set -euo pipefail
cd "$(dirname "$0")/ui"
exec npx electron .
