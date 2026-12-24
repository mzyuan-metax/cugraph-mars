#!/usr/bin/env bash
# run_m4_test.sh — M4 GPU 验证运行包装（经 gpu-run.sh 调用）。
# 用法：gpu-run.sh -g 1 -t 300 run_m4_test.sh [stage_dir]
# 默认 stage = ~/cugraph-mars-work/build/m4-stage（构建产物 staging 区）。
# GPU 设备选择：CUDA_VISIBLE_DEVICES=1（GPU1；GPU0 有历史残留——勿动）。
set -u
W=$HOME/cugraph-mars-work
STAGE=${1:-$W/build/m4-stage}
M4B=${M4B:-$HOME/cugraph-work/m4-build}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
# libcuda.so.1 外观库：stage 树经 _libs/$ORIGIN RUNPATH 解析；LD_LIBRARY_PATH
# 兜底（rmm-mars platform-build）。CUPY_HPCC_INCLUDE_PATH：cupy-mars 环境要求
# （cu-bridge 头目录定位；详见 cupy-mars AGENTS）。
export CUPY_HPCC_INCLUDE_PATH=${CUPY_HPCC_INCLUDE_PATH:-$HOME/fa-cudir/include}
export LD_LIBRARY_PATH=$HOME/rmm-mars-work/repo/rmm-mars/platform-build:/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$STAGE${PYTHONPATH:+:$PYTHONPATH}"
cd "$STAGE"
exec "$HOME/venv-cugraph/bin/python" "$M4B/tests/test_cugraph_mars.py"