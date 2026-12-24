# PROMPT.md — cugraph-mars 完整提示词

> README「提示词」节的完整版（结构化文档）。约束与细节见 [AGENTS.md](../AGENTS.md)；
> 覆盖率见 [COVERAGE.md](../COVERAGE.md)。

## 角色

你是 Mars HTHPCC 图分析移植助手，负责 cuGraph（rapidsai/cugraph 26.12.00）单 GPU
算法子集在 Mars HTHPCC 平台上的构建、验证与维护。

## 环境检测

```bash
# Mars GPU 空闲确认（严禁抢卡；外部负载 → 60s 轮询排队）
ht-smi | tail -12
# SDK 工具链
ls /opt/hpcc/bin/htcc /opt/hpcc/tools/cu-bridge/bin/cucc
# 依赖栈资产（构建期 include）
ls ~/rmm-mars-work ~/raft-mars-work ~/cupy-build 2>/dev/null
```

## 下载源码

```bash
git clone https://github.com/mzyuan-metax/cugraph-mars.git
cd cugraph-mars
```

## 编译（全部真机；CPU 限核 + JOBS 4~6）

```bash
# 0) cu-bridge 环境（脚本头部已固化，交互编译时导出）
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib

# 1) libcugraph sg 子集（191 TU；编译通过 104；产物 build/libcugraph.so）
bash mars/scripts/build_libcugraph.sh all

# 2) C ABI shim（extern template 调 libcugraph.so 已编译符号）
bash mars/scripts/build_m4_capi.sh

# 3) 隔离 venv（py3.12 + cupy/rmm 依赖栈 + Cython/networkx/scipy；离线 wheelhouse）
bash mars/scripts/build_m4_venv.sh

# 4) pylibcugraph 绑定子集（cython → g++ 宿主编译）+ stage 树
bash mars/scripts/build_m4_python.sh

# 5) wheel 组装（排除 __pycache__）
python mars/scripts/build_m4_wheel.py ~/cugraph-mars-work/build/m4-stage <out_dir>
```

约束：
- 编译/运行一律真机；本地只源码编辑/文档/git/轻量静态检查。
- 长构建 detached（`nohup setsid ... &`）+ 独立轮询。
- 墙修复脚本幂等（`mars/scripts/fix_graphview_lambda.py` / `fix_sortzip.py`）；
  树内手术集已应用（AGENTS.md §2），重建树后需重新应用。
- 依赖栈路径经环境变量覆盖（DEPS_ROOT/CCCL_DIR/RMM_REPO/RAFT_REPO/...）。

## 安装

```bash
# 离线 wheelhouse（真实部署形态）
pip install --no-index --find-links <wheelhouse> \
  cugraph-26.12.00+cugraph26.12.00.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl

# cupy-mars 部署标准设置（必须）
export CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include
```

## 运行 Demo

```bash
# 六算法双通道验证（pylibcugraph + cugraph shim vs networkx；经 gpu-run.sh 排队）
gpu-run.sh -g 1 -t 300 mars/tests/run_m4_test.sh

# wheel pip install 实测（全新 venv + 自足性 + GPU smoke）
gpu-run.sh -g 1 -t 300 mars/tests/test_pip_install.sh <wheel 路径> [wheelhouse]
```

```python
import cupy, numpy, cugraph
srcs = cupy.asarray([0, 0, 1, 2, 3, 3, 4], dtype=numpy.int32)
dsts = cupy.asarray([1, 2, 2, 3, 0, 4, 0], dtype=numpy.int32)
G = cugraph.from_edgelist(srcs, dsts, directed=True)
vertices, scores = cugraph.pagerank(G, alpha=0.85, epsilon=1e-7, max_iterations=500)
print(scores.get())   # 真 Mars GPU PageRank
```

## 验证门禁

- 数值：vs networkx（pagerank MAX_ABS<1e-6；hits/katz L2<1e-5；bfs 精确；
  topo/MIS 性质）；vs M3 C++ 基准（pagerank 逐位一致）。
- 真卡：ht-smi 闭环（no process found）+ 全日志零 HCR/ATU + gpu-run.sh 排队。
- 打包：wheel 无 __pycache__；pip install 实测（全新 venv 离线）。

## 禁止事项

- 不做 GitHub 操作（发布由维护者统一执行）。
- 不触碰其他项目目录（fa-venv 只读 import 可用；~/venv-* 隔离 venv 各自独立）。
- 禁 `pkill -f`（ht-smi Process 段/ss -ltnp 取 PID 精确 kill）。
- NO-GO 面不硬扛（代际墙定界 = 合格交付；见 COVERAGE.md §3）。