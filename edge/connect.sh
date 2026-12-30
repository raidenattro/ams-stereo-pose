#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
url=http://127.0.0.1:19188/
if curl --noproxy '*' -fsS --max-time 2 "$url" >/dev/null 2>&1; then
    echo "Open $url and keep this window open."
    while curl --noproxy '*' -fsS --max-time 3 "$url" >/dev/null 2>&1; do sleep 8; done
    exit 0
fi
exec bash ./run.sh
