#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "No se encontró el entorno virtual en ${PYTHON_BIN}." >&2
  exit 1
fi

if [[ "${1:-}" == "--cli" ]]; then
  shift
  exec "${PYTHON_BIN}" "${SCRIPT_DIR}/separator.py" "$@"
fi

if [[ "${1:-}" == "--karaoke" ]]; then
  shift
  exec "${PYTHON_BIN}" "${SCRIPT_DIR}/karaoke.py" "$@"
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/app.py" "$@"
