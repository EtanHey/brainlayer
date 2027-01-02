#!/usr/bin/env bash
set -euo pipefail
PLUGIN_ROOT="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
python=/opt/homebrew/opt/brainlayer/libexec/venv/bin/python
[[ -x "$python" ]] || python=/usr/local/opt/brainlayer/libexec/venv/bin/python
[[ -x "$python" ]] || python=python3
"$python" "${PLUGIN_ROOT}/scripts/brainbar-hook.py" session-start
