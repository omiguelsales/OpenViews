#!/bin/bash
cd "$(dirname "$0")" || exit 1
PY=""
for p in python3.13 python3.12 python3.11 python3.10 python3 /usr/local/bin/python3 /opt/homebrew/bin/python3; do
  if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$p"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Instale o Python 3.10 ou mais novo em https://www.python.org/downloads/ e tente de novo."
  exit 1
fi
[ -x .venv/bin/python ] || "$PY" -m venv .venv || exit 1
echo "Preparando as bibliotecas (a primeira vez demora)..."
.venv/bin/python -m pip install -q -r requirements.txt || { echo "Falha na instalação. Confira a internet."; exit 1; }
.venv/bin/python main.py
