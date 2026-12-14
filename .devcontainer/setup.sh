#!/usr/bin/env bash
set -eu

# Codespaces may be unable to reach PyPI from some regions. Try the official
# index first, then the Tsinghua University mirror if the connection times out.
if ! python -m pip install -r requirements.txt --timeout 8 --retries 0; then
  python -m pip install -r requirements.txt \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    --timeout 15 --retries 1
fi
python -m pip install -e . --no-deps --no-build-isolation
npm ci --prefix web
npm run build --prefix web
