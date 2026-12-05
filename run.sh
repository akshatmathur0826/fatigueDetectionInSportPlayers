#!/bin/sh
# Runs main.py with the interpreter that actually holds this project's
# dependencies, whatever `python3` happens to mean in the current shell.
#
#     ./run.sh --fatigue-avatar
#
# This exists because the Python.org framework build shadows the conda env in
# some shells, and its mediapipe cannot import `solutions`. Rather than depend
# on PATH being right, the interpreter is named outright.

set -e
HERE=$(cd "$(dirname "$0")" && pwd)

PY="${OAK_PYTHON:-/opt/anaconda3/envs/openpose/bin/python3}"

if [ ! -x "$PY" ]; then
    echo "run.sh: interpreter not found: $PY" >&2
    echo "run.sh: set OAK_PYTHON=/path/to/python3 to override" >&2
    exit 1
fi

if ! "$PY" -c "from mediapipe import solutions" >/dev/null 2>&1; then
    echo "run.sh: $PY cannot import mediapipe.solutions" >&2
    exit 1
fi

exec "$PY" "$HERE/main.py" "$@"
