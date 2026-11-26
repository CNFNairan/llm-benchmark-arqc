#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================================"
echo "  LLM Benchmark Studio (ARQC) — Inicialização Ubuntu Linux"
echo "============================================================"
echo ""

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERRO] python3 não encontrado. Instale com:"
  echo "       sudo apt update && sudo apt install -y python3 python3-venv python3-pip"
  exit 1
fi

if [ ! -x ".venv/bin/pip" ]; then
  echo "[1/3] Criando ambiente virtual (.venv)..."
  rm -rf .venv
  if ! python3 -m venv .venv; then
    rm -rf .venv
    echo "[ERRO] Falha ao criar .venv. No Ubuntu, rode:"
    echo "       sudo apt update && sudo apt install -y python3-venv"
    exit 1
  fi
fi

echo "[2/3] Verificando e instalando dependências..."
./.venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
./.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Iniciando servidor em http://localhost:8000 ..."
echo "      Pressione Ctrl+C para encerrar."
echo ""

if command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://localhost:8000" >/dev/null 2>&1) &
fi

exec ./.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000