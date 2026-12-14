#!/usr/bin/env bash
set -eu
if curl --fail --silent --max-time 2 http://127.0.0.1:8000/health >/dev/null; then
  exit 0
fi
nohup retina app --host 0.0.0.0 --port 8000 > /tmp/retina-app.log 2>&1 < /dev/null &
