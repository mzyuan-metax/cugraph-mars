#!/usr/bin/env bash
# install_deps.sh — cugraph-mars 依赖安装（离线感知）。
#
# 真卡机（air-gapped）：pip install --no-index --find-links <wheelhouse> ...
# 有网环境：正常 pip（本仓验证全程离线口径）。
#
# 用法：
#   bash mars/scripts/install_deps.sh <wheelhouse 目录> [venv 目录]
#   wheelhouse 需含：cupy-14.3.0*.whl cuda_pathfinder*.whl numpy*.whl
#                   networkx*.whl scipy*.whl cython*.whl（版本见 mars/DEPS.md）
set -eu

WH=${1:?usage: install_deps.sh <wheelhouse> [venv_dir]}
VENV=${2:-$HOME/venv-cugraph}

if [ ! -d "$WH" ]; then
  echo "wheelhouse not found: $WH" >&2
  exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "[*] creating venv: $VENV"
  python3.12 -m venv "$VENV" || /opt/conda/bin/python3.12 -m venv "$VENV"
fi

echo "[*] installing base deps (offline):"
"$VENV/bin/pip" install --no-index --find-links "$WH" \
  numpy scipy networkx cython cupy

echo "[*] cupy-mars deployment setting (mandatory):"
echo "    export CUPY_HPCC_INCLUDE_PATH=\$CUDA_HOME/include"

echo "[*] install target wheel (if present in wheelhouse):"
WHL=$(ls "$WH"/cugraph-26.12.00*.whl 2>/dev/null | head -1 || true)
if [ -n "$WHL" ]; then
  "$VENV/bin/pip" install --no-index --find-links "$WH" "$WHL"
  echo "[*] installed: $WHL"
else
  echo "[!] no cugraph wheel in wheelhouse — build one first (AGENTS.md §4)"
fi

echo "[*] done. venv: $VENV"