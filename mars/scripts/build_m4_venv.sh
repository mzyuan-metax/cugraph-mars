#!/usr/bin/env bash
# build_m4_venv.sh — M4 隔离 venv 建立（~/venv-cugraph；离线 wheelhouse）。
#
# 组成：python3.12(conda 基座) + numpy + cython + networkx + cupy(mars)。
# rmm 不入 venv——_librmm.so 随 cugraph wheel 自带（pylibcugraph/_libs/）。
#
# 用法（真机）：./build_m4_venv.sh
set -u

VENV=${VENV:-$HOME/venv-cugraph}
M4B=${M4B:-$HOME/cugraph-work/m4-build}
WHEELHOUSE=$M4B/wheelhouse

# ---- wheelhouse 物料收集（只读复制；不触碰源目录）----
mkdir -p "$WHEELHOUSE"
collect() {  # collect <src> <basename-glob>
  local src="$1" pat="$2"
  local f
  f=$(ls $src/$pat 2>/dev/null | head -1)
  if [ -n "$f" ]; then
    cp -n "$f" "$WHEELHOUSE/" && echo "  + $(basename "$f")"
  else
    echo "  ! MISSING: $src/$pat"
  fi
}
echo "[*] collecting wheelhouse物料:"
collect "$HOME/cupy-build/cupy-14.3.0/dist" "cupy-14.3.0*.whl"
collect "$HOME/cupy-offline/wheels" "cuda_pathfinder*.whl"
collect "$HOME/rmm-mars-work/wheels" "numpy-2.2.6*.whl"
collect "$HOME/rmm-mars-work/wheels" "cython-3.3.2*.whl"
collect "$HOME/mars-hpcc-docker/vllm-mars/wheels" "networkx-3.7*.whl"
collect "$HOME/mars-hpcc-docker/sglang-mars/sglang-wheels-stage" "scipy-1.17.1*.whl"

# ---- venv ----
if [ ! -x "$VENV/bin/python" ]; then
  echo "[*] creating venv: $VENV"
  /opt/conda/bin/python3.12 -m venv "$VENV"
fi
echo "[*] pip install (offline):"
"$VENV/bin/pip" install --no-index --find-links "$WHEELHOUSE" \
  numpy cython networkx scipy cupy
rc=$?
echo "[*] venv packages:"
"$VENV/bin/pip" list 2>/dev/null | grep -iE "^(cupy|numpy|cython|networkx|pip)"
exit $rc