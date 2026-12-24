#!/usr/bin/env bash
# build_m4_python.sh — M4 pylibcugraph 子集扩展模块构建（真机；CPU 限核）。
#
# cython(--cplus) → g++ 宿主编译（无 CUDA 编译——纯 C ABI 调用 + cupy CAI
# Python 协议）。产物 stage 到 $BUILD/m4-stage/（wheel 组装区）：
#   m4-stage/pylibcugraph/*.so + *.py + _libs/{libcugraph.so,
#   libcugraph_mars_capi.so, _librmm.so}
#   m4-stage/cugraph/*.py
#
# 用法（真机）：./build_m4_python.sh
set -u

VENV=${VENV:-$HOME/venv-cugraph}
W=${W:-$HOME/cugraph-mars-work}
BUILD=$W/build
M4B=${M4B:-$HOME/cugraph-work/m4-build}
RMM_REPO=${RMM_REPO:-$HOME/rmm-mars-work/repo/rmm-mars}
STAGE=$BUILD/m4-stage
LIM="taskset -c 0-7 nice -n 10"

[ -x "$VENV/bin/python" ] || { echo "venv missing: $VENV (run build_m4_venv.sh first)"; exit 1; }
[ -f "$BUILD/libcugraph_mars_capi.so" ] || { echo "shim missing (run build_m4_capi.sh first)"; exit 1; }

PYINC=$($VENV/bin/python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
PLAT=$($VENV/bin/python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
echo "[*] python include: $PYINC"
echo "[*] ext suffix:     $PLAT"

CYMODULES="resource_handle graphs pagerank hits katz_centrality bfs topological_sort maximal_independent_set"

rm -rf "$STAGE" "$BUILD/m4-obj"
mkdir -p "$STAGE/pylibcugraph/_libs" "$STAGE/cugraph" "$BUILD/m4-obj"

# ---- 1) cythonize（依赖顺序无关——cython 自行解析 .pxd）----
cd "$M4B/pylibcugraph/pylibcugraph"
for m in $CYMODULES; do
  echo "[cython] $m.pyx"
  $LIM "$VENV/bin/cython" --cplus -3 "$m.pyx" -o "$BUILD/m4-obj/$m.cpp" || { echo "CYTHON FAIL: $m"; exit 1; }
done

# ---- 2) g++ 编译链接（宿主；rpath 内联单引号——见 build_m4_capi.sh 注释）----
CXXFLAGS="-std=c++17 -O2 -fPIC -shared -w -I$PYINC -I$M4B/capi -I$M4B/pylibcugraph"
for m in $CYMODULES; do
  echo "[g++] $m"
  $LIM g++ $CXXFLAGS "$BUILD/m4-obj/$m.cpp" -o "$STAGE/pylibcugraph/$m$PLAT" \
    -L"$BUILD" -l:libcugraph_mars_capi.so -Wl,-rpath,'$ORIGIN/_libs' \
    || { echo "GXX FAIL: $m"; exit 1; }
done

# ---- 3) 纯 Python 件 ----
cp exceptions.py graph_properties.py utils.py _version.py __init__.py "$STAGE/pylibcugraph/"
cp "$M4B/cugraph/cugraph/"*.py "$STAGE/cugraph/"

# ---- 4) _libs 原生库 staging ----
# libcuda.so.1 = cu driver API 外观库（rmm-mars platform-build 产物，16KB，
# 导出 cuGetProcAddress[_v2]；cccl driver_api 运行期 dlopen 需要——libcugraph.so
# 的 RUNPATH $ORIGIN 解析 _libs/ 内同名文件）。
RMM_PLATFORM=${RMM_PLATFORM:-$HOME/rmm-mars-work/repo/rmm-mars/platform-build}
cp "$BUILD/libcugraph.so" "$STAGE/pylibcugraph/_libs/"
cp "$BUILD/libcugraph_mars_capi.so" "$STAGE/pylibcugraph/_libs/"
cp "$RMM_REPO/build/librmm.so" "$STAGE/pylibcugraph/_libs/_librmm.so"
if [ -f "$RMM_PLATFORM/libcuda.so.1" ]; then
  cp "$RMM_PLATFORM/libcuda.so.1" "$STAGE/pylibcugraph/_libs/"
else
  echo "  ! WARNING: libcuda.so.1 not found at $RMM_PLATFORM (runtime dlopen may fail)"
fi

echo "[*] stage tree:"
find "$STAGE" -type f | sort | sed "s|$STAGE/||"
echo "[*] OK"