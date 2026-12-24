#!/usr/bin/env bash
# test_pip_install.sh — M4 wheel pip install 实测（全新 venv + 离线安装 + GPU smoke）。
#
# 自足性验证要点：GPU smoke 的 LD_LIBRARY_PATH **不含** rmm-mars platform-build
# ——libcuda.so.1 必须经 wheel 内 pylibcugraph/_libs/（libcugraph.so 的
# $ORIGIN RUNPATH）解析；_librmm.so 同理。CUPY_HPCC_INCLUDE_PATH 为 cupy-mars
# 环境要求（cu-bridge 头目录定位；任何 cupy-mars 部署均须设置）。
#
# 用法（真机）：test_pip_install.sh <wheel 路径> [wheelhouse 目录]
#   或经 gpu-run.sh：gpu-run.sh -g 1 -t 300 test_pip_install.sh <wheel> [wh]
set -u

WHL=${1:?usage: test_pip_install.sh <wheel> [wheelhouse]}
WH=${2:-$HOME/cugraph-work/m4-build/wheelhouse}
V=${PIP_CHECK_VENV:-$HOME/venv-cugraph-pipcheck}

echo "[*] fresh venv: $V"
rm -rf "$V"
/opt/conda/bin/python3.12 -m venv "$V"

echo "[*] install base deps (offline):"
"$V/bin/pip" install --no-index --find-links "$WH" numpy scipy networkx cupy 2>&1 | tail -1

echo "[*] install target wheel (offline):"
"$V/bin/pip" install --no-index --find-links "$WH" "$WHL" 2>&1 | tail -2

echo "[*] installed:"
"$V/bin/pip" list 2>/dev/null | grep -iE "^(cugraph|cupy|numpy|scipy|networkx)"

echo "[*] GPU smoke (self-containment: no platform-build in LD_LIBRARY_PATH):"
CUDA_VISIBLE_DEVICES=1 \
CUPY_HPCC_INCLUDE_PATH=${CUPY_HPCC_INCLUDE_PATH:-$HOME/fa-cudir/include} \
LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib \
"$V/bin/python" - <<'EOF'
import cugraph, cupy, numpy

# 图 A（M3 基准图）：(0,1),(0,2),(1,2),(2,3),(3,0),(3,4),(4,0)
srcs = cupy.asarray([0, 0, 1, 2, 3, 3, 4], dtype=numpy.int32)
dsts = cupy.asarray([1, 2, 2, 3, 0, 4, 0], dtype=numpy.int32)
G = cugraph.from_edgelist(srcs, dsts, directed=True)
v, s = cugraph.pagerank(G, alpha=0.85, epsilon=1e-7, max_iterations=500)

# M3 真 GPU 基准（C++ harness，networkx 对拍全绿）
exp = [0.244824514, 0.134050414, 0.247993261, 0.240794271, 0.132337570]
got = [float(x) for x in s.get()]
d = max(abs(a - b) for a, b in zip(got, exp))
print(f"pipcheck pagerank: {got}")
print(f"pipcheck MAX_ABS vs M3 baseline: {d:.3e}")
assert d < 1e-6, f"pagerank mismatch: {d}"
print("PIP-CHECK PASS (import + wheel _libs self-containment + GPU algorithm)")
EOF
rc=$?
if [ $rc -eq 0 ]; then echo "[*] PIP-CHECK OK"; else echo "[*] PIP-CHECK FAIL (rc=$rc)"; fi
exit $rc