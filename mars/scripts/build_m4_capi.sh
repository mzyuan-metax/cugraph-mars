#!/usr/bin/env bash
# build_m4_capi.sh — M4 C ABI shim 构建（真机；CPU 限核）。
#
# libcugraph_mars_capi.so = 薄 C ABI shim：extern template 调 libcugraph.so
# 已编译符号（M3 harness 同款签名，运行时已证）。纯宿主代码（无 kernel），但
# force-include 栈含 __device__ __fns（mars_compat.hpp）→ 必须走 cu-bridge
# nvcc 链（与 m3_harness.cu 同路径）。
#
# 用法（真机）：./build_m4_capi.sh
# 产物：$W/build/libcugraph_mars_capi.so（与 libcugraph.so 同目录语义：部署时
#       二者 + _librmm.so 同置 pylibcugraph/_libs/，rpath $ORIGIN 互解析）。
set -u

export CUDA_HOME=${CUDA_HOME:-$HOME/fa-cudir}
export HPCC_PATH=${HPCC_PATH:-/opt/hpcc}
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}

W=${W:-$HOME/cugraph-mars-work}
CUGRAPH_CPP=$W/src/cugraph-src/cpp
DEPS=${DEPS_ROOT:-$HOME/rmm-mars-work/deps}
CCCL=${CCCL_DIR:-$HOME/raft-mars-work/cccl-staged}
RMM_REPO=${RMM_REPO:-$HOME/rmm-mars-work/repo/rmm-mars}
RAFT_REPO=${RAFT_REPO:-$HOME/raft-mars-work/src}
RAFT_GEN=${RAFT_GEN:-$HOME/raft-mars-work/build/gen}
RAFT_BUILD=${RAFT_BUILD:-$HOME/raft-mars-work/build}
SURG=${SURG:-$HOME/cugraph-work/cuco-surgery}
CUCO_TREE=${CUCO_TREE:-$W/cuco-surgery-tree}
BUILD=$W/build
M4B=${M4B:-$HOME/cugraph-work/m4-build}
LIM="taskset -c 0-7 nice -n 10"

# ---- 编译口径（M2/M3 同款）----
DEF="-DCUDA_VERSION=12020 -DCUDA_API_PER_THREAD_DEFAULT_STREAM \
-DRAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO \
-DCCCL_DISABLE_BF16_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT \
-DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DRAFT_HIDE_DEPRECATION_WARNINGS \
-DCCCL_IGNORE_DEPRECATED_CUDA_BELOW_12"
NVCC_FLAGS="-std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -O1 -fPIC -w"

# ---- include 栈（build_m3_harness.sh 同款，顺序即优先级）----
INC="-I$BUILD/gen \
-I$DEPS/shim2 -I$DEPS/shim \
-I$W/cccl-atomic-overlay \
-I$CCCL \
-I$SURG/overlay-include \
-I$CUCO_TREE/include \
-I$W/raft-span-overlay \
-I$RAFT_REPO/cpp/include -I$RAFT_GEN \
-I$DEPS/rapids-logger/include -I$DEPS/spdlog/include \
-I$RMM_REPO/cpp/include -I$RMM_REPO/build/gen \
-I$CUGRAPH_CPP/include -I$CUGRAPH_CPP/src \
-I$M4B/capi \
-I$CUDA_HOME/include \
-I$HPCC_PATH/include -I$HPCC_PATH/include/hcr -I$HPCC_PATH/include/hctx \
-I$HPCC_PATH/include/common -I$HPCC_PATH/include/hcsolver -I$HPCC_PATH/include/hcblas \
-I$HPCC_PATH/include/hcrand -I$HPCC_PATH/include/hcsparse"
FORCE_INC="-include $BUILD/gen/mars_compat.hpp -include $W/cugraph_hczip_tuple_compat.h"

# ---- 链接面 ----
# shim 自身未定义符号（cugraph::pagerank 等 extern template 引用）由
# libcugraph.so 解析（-lcugraph → NEEDED）；libcugraph.so 的 259 raw 未定义
# 为 shared lib 合法未定义（--allow-shlib-undefined 容忍）。rpath $ORIGIN：
# 部署态 libcugraph.so / _librmm.so / shim 同目录（pylibcugraph/_libs/）。
# 注意：rpath 旗标必须直接置于命令行（单引号 '$ORIGIN' → bash 剥引号保留字面
# $ORIGIN；build_cugraph.sh:371 实证 RUNPATH 干净）。勿放入双引号变量（会产生
# 字面引号或反斜杠——m3_harness RUNPATH '\$ORIGIN' 即此坑，靠 LD_LIBRARY_PATH
# 兜底未暴露）。
LDFLAGS="-L$BUILD -lcugraph \
-L$RMM_REPO/build -l:librmm.so \
-L$HPCC_PATH/lib -lruntime_cu \
-Wl,--allow-shlib-undefined"

SRC=$M4B/capi/cugraph_mars_capi.cu
OUT=$BUILD/libcugraph_mars_capi.so

echo "[*] building M4 C ABI shim: $SRC -> $OUT"
$LIM nvcc $NVCC_FLAGS $DEF $FORCE_INC $INC -c "$SRC" -o "$BUILD/obj/cugraph_mars_capi.o"
rc=$?
if [ $rc -ne 0 ]; then
  echo "    COMPILE FAIL (rc=$rc)"
  exit $rc
fi
echo "[*] linking shared library ..."
# rpath 旗标内联直书（单引号 → bash 剥引号保留字面 $ORIGIN；见上方注释）
$LIM nvcc $NVCC_FLAGS -shared "$BUILD/obj/cugraph_mars_capi.o" -o "$OUT" $LDFLAGS -Wl,-rpath,'$ORIGIN'
rc=$?
if [ $rc -eq 0 ]; then
  echo "    OK: $OUT ($(stat -c%s "$OUT") bytes)"
  echo "---- exported cugraph_mars_* symbols ----"
  nm -D --defined-only "$OUT" | grep cugraph_mars_ | head -20
  echo "---- NEEDED ----"
  readelf -d "$OUT" | grep NEEDED
else
  echo "    LINK FAIL (rc=$rc)"
fi
exit $rc