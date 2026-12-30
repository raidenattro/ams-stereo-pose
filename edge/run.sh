#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
# Only the board SDK is added. Do not inherit another application's Python paths.
export PYTHONPATH=/opt/sophon/sophon-opencv-latest/opencv-python
export OPENBLAS_NUM_THREADS=1
sha256sum -c models/SHA256SUMS
if [[ ! -x capture || capture.c -nt capture ]]; then
    gcc -O2 -Wall capture.c -o capture
fi
exec python3 -u pose.py
