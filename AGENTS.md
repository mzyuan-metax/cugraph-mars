# AGENTS.md — cugraph-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：cuGraph（rapidsai/cugraph）单 GPU 经典算法子集 → Mars HTHPCC 移植。
- **上游基线**：rapidsai/cugraph **26.12.00**（release/26.12 分支，tag v26.12.00）。
- **内部版本线 / mars 版本标识**：`cugraph26.12.00-hpcc3.10.2.6`（wheel 本地版本段
  `26.12.00+cugraph26.12.00.hpcc3.10.2.6`；本文件为仓内 SDK 版本号唯一载体）。
- **目标栈**：Mars HTHPCC（htcore1000 架构；htcc 工具链 + hc_runtime + cu-bridge
  nvcc→cucc→htcc 编译链；SDK 3.10.2.6）。
- **分支布局**：`main`（基线）+ `26.12.00`（版本分支）；孤儿单提交
  `Port cuGraph to Mars HTHPCC`；tag `v26.12.00`。
- **交付面**：六算法 GO 子集（pagerank/hits/katz/bfs/topological_sort/
  maximal_independent_set）+ pylibcugraph 契约绑定（8 Cython 模块）+ cugraph 高层
  shim + 单 wheel 自足打包。不支持面逐项定界：[COVERAGE.md](COVERAGE.md)。

## 2. 迁移规则与工具

- 迁移方法论见本地技能 `mars-hpcc-offline-build`（air-gapped 真机编译）与
  `mars-hpcc-github`（发布规范）；本仓无命名空间批量替换（上游源码直移 + 窄面手术）。
- **源码手术集（8 文件，树内已应用；幂等脚本在 `mars/scripts/`）**：
  | 文件 | 手术 | 里程碑 |
  |---|---|---|
  | `include/cugraph/prims/key_store.cuh` | 依赖模板名 `template` 关键字 ×2（EDG 宽/htcc 严） | M2 E1/C1 |
  | `include/cugraph/prims/kv_store.cuh` | 同上 ×1 + `rmm::exec_policy()` 无参→传作用域 stream（旧代 rmm 遗留） | M2 E1/W7 |
  | `include/cugraph/prims/property_op_utils.cuh` | `std::invoke_result`→`device_invoke_result` trait（`std::invoke`×`__device__` 失效） | M2 W8/C3-C4 |
  | `include/cugraph/prims/transform_reduce_v.cuh` | 同上消费点替换 | M2 W8 |
  | `src/traversal/sssp_impl.cuh` | lambda 捕获补全（引用局部 constexpr） | M2 C5 |
  | `include/cugraph/utilities/error_check_utils.cuh` | `is_invalid_input_vertex_pair_t::operator()` 值参→模板参 `PairT const&`（hcThrust zip-ref 消费链） | M3 W-GV |
  | `src/utilities/thrust_wrappers/sort.cu` | zip 实例化行剔除（`// M3-ZIP-WALL:` ×24；裸指针实例化保留） | M3 W-SORTZIP |
  | `src/utilities/thrust_wrappers/unique.cu` | 同上 ×24 | M3 W-SORTZIP |
- **vendored 兼容头（`mars/native/`，force-include）**：`mars_compat.hpp`（CUDART_INF
  宏 + extended-lambda probe 桩 + `__fns` vendoring）+ `cugraph_hczip_tuple_compat.h`
  （hcThrust zip-ref/thrust::tuple 的 std/cuda::std tuple 协议 shim + device invoke
  trait）。
- **依赖栈（编译期 include，仓外资产）**：CCCL 3.6（cccl-staged）、raft-mars 头+gen、
  rmm-mars 头+gen、cuco 手术树（NVIDIA/cuCollections 钉版 + M1 手术包 overlay）、
  rapids-logger/spdlog。路径经 `build_libcugraph.sh` / `build_m4_capi.sh` 头部环境变量
  覆盖（`DEPS_ROOT`/`CCCL_DIR`/`RMM_REPO`/`RAFT_REPO` 等）。
- **构建方式**：自定义构建 harness（`mars/scripts/build_libcugraph.sh`）——非上游
  CMake（上游需 CMake≥4.0 + rapids-cmake + CPM 网络拉取 + 真实 nvcc；air-gapped +
  cu-bridge 语境不可行）。

## 3. 目录结构

```
cugraph-mars/
├── cpp/                    上游 C++ 树（26.12.00 + §2 手术集；sg 子集 191 TU 定界）
├── python/                 上游 Python 树（原样保留——cugraph/pylibcugraph 上游参考；
│                           本移植交付面在 mars/ 下，不改动此树）
├── mars/
│   ├── native/             C ABI shim 源码 + vendored 兼容头 + sg 子集清单
│   ├── pylibcugraph/       pylibcugraph 契约绑定子集源码（8 .pyx/.pxd + 纯 Python 件）
│   ├── cugraph/            cugraph 高层 shim 源码（纯 Python，cupy 通道）
│   ├── scripts/            构建/修复/依赖安装脚本（build_libcugraph/build_m4_*/
│   │                       fix_graphview_lambda/fix_sortzip/install_deps）
│   ├── tests/              验证脚本（test_cugraph_mars/run_m4_test/test_pip_install）
│   ├── reports/            覆盖率清单（api-coverage/ops-coverage + 机器可读 CSV/JSON）
│   ├── PROMPT.md           完整提示词
│   ├── DEPS.md             依赖清单（单一事实源）
│   └── README.orig.md      上游 README 备份
├── COVERAGE.md             覆盖率总文档（算子/API/不支持清单）
└── README.md               仓库主入口（十节）
```

## 4. 构建指南

**路径口径**：`mars/scripts/build_*` 的默认路径指向验证工作区布局
（源码树 `~/cugraph-work/m4-build/`、构建树 `~/cugraph-mars-work/`、venv
`~/venv-cugraph`）——全新环境经环境变量覆盖（脚本头部均可覆盖：`M4B`/`W`/
`DEPS_ROOT`/`CCCL_DIR`/`RMM_REPO`/`RAFT_REPO`/`VENV`/`CUGRAPH_CPP` 等；
install_deps.sh 以参数接收 wheelhouse/venv）。本仓 `cpp/` + `mars/` 即源码
事实源（`CUGRAPH_CPP=<repo>/cpp`）。

**环境**（cu-bridge 标准口径；脚本头部已固化，可经环境变量覆盖）：

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib
```

**步骤**（全部真机；CPU 限核 `taskset -c 0-7 nice -n 10`，JOBS 4~6——机器共享时错峰）：

1. `bash mars/scripts/build_libcugraph.sh all` — libcugraph sg 子集（191 TU 清单
   `mars/native/sg_subset.txt`；编译通过 104/191=54.5%；产物 `build/libcugraph.so`
   90.0MB + `build/lib/libcugraph_sg.a` 127.3MB；rpath `$ORIGIN` 已烧入）。
2. `bash mars/scripts/build_m4_capi.sh` — C ABI shim（`build/libcugraph_mars_capi.so`
   ~276KB；extern template 调 libcugraph.so 已编译符号；纯宿主代码但经 cu-bridge
   nvcc 链——force-include 栈含 `__device__ __fns`，g++ 直编不可行）。
3. `bash mars/scripts/build_m4_venv.sh` — 隔离 venv `~/venv-cugraph`（py3.12 +
   cupy/rmm 依赖栈 + Cython/numpy/networkx/scipy；离线 wheelhouse 物料收集）。
4. `bash mars/scripts/build_m4_python.sh` — pylibcugraph 子集扩展模块
   （cython --cplus → g++ 宿主编译；无 CUDA 编译）+ stage 树
   `build/m4-stage/{pylibcugraph,cugraph}`（含 `_libs/` 原生库打包）。
5. `python mars/scripts/build_m4_wheel.py <stage> <out>` — wheel 组装（手动 zip；
   排除 `__pycache__`/`.pyc`——推送卫生）。

**关键构建口径**：

- include 栈 13 层（顺序即优先级）：build/gen → deps/shim2/shim → cccl-atomic-overlay
  → cccl-staged → cuco overlay → cuco 手术树 → raft-span-overlay → raft 头+gen →
  rapids-logger/spdlog → rmm 头+gen → cugraph include/src → fa-cudir → /opt/hpcc
  include 族。fa-cudir 旧树后端目录（detail/libcxx/include）禁上 -I（M1 固化）。
- 编译旗标：`nvcc -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -O1
  -fPIC -w` + `-DCUDA_VERSION=12020 -DCUDA_API_PER_THREAD_DEFAULT_STREAM
  -DCCCL_DISABLE_BF16_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT
  -DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DCCCL_IGNORE_DEPRECATED_CUDA_BELOW_12` 等。
- **rpath 旗标必须命令行内联单引号 `'$ORIGIN'`**（bash 剥引号保留字面 `$ORIGIN`）。
  勿放入双引号变量（`'\$ORIGIN'` 产生坏 RUNPATH——M3 harness 即此坑，靠
  LD_LIBRARY_PATH 兜底未暴露）。
- wheel `_libs/` 打包：`libcugraph.so`（90MB）+ `libcugraph_mars_capi.so` +
  `_librmm.so`（librmm.so 副本；RAPIDS SONAME 约定带下划线）+ `libcuda.so.1`
  （cu driver API 外观库，rmm-mars platform-build 产物，16KB，导出
  cuGetProcAddress[_v2]——cccl driver_api 运行期 dlopen 需要；经 libcugraph.so 的
  `$ORIGIN` RUNPATH 解析）。`libruntime_cu.so` 经 ldconfig（/opt/hpcc）系统级解析。

## 5. 已知问题与规避

| # | 现象 | 规避 |
|---|---|---|
| 1 | `import pylibcugraph` 即报 libcugraph.so undefined symbol（如 create_graph_from_edgelist） | CPython 扩展加载/ctypes.CDLL 用 RTLD_NOW 急结合，libcugraph.so 的 259 raw 未定义符号（被挡 TU 跨 TU 引用）load-time 即炸。`pylibcugraph/__init__.py` 已以 **RTLD_LAZY 预载** `_libs/`（_librmm→libcugraph→shim，句柄驻留）——扩展模块 NEEDED 从已加载对象解析，未定义符号保持未解析直到调用（GO 路径不触及）。**勿绕过 __init__ 直接 import 子模块** |
| 2 | 运行报 `Failed to load libcuda.so.1`（driver_api.h） | cccl driver_api 运行期 dlopen libcuda.so.1；wheel 已打包 `_libs/libcuda.so.1`（$ORIGIN 解析）。stage 树测试时 LD_LIBRARY_PATH 需含 rmm-mars platform-build（或直接用 wheel 安装态） |
| 3 | cupy 报 `hpcc build: set CUPY_HPCC_INCLUDE_PATH or CUDA_PATH` | cupy-mars 部署标准设置：`export CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include`（cu-bridge 头目录；cupy/_core/core.pyx 无默认值） |
| 4 | `cupy.lexsort` 报 `'tuple' object has no attribute 'ndim'` | cupy-mars lexsort 契约 = (k,N) 2D 数组（末行=主键），**非 numpy tuple 契约**；用 `cupy.lexsort(cupy.stack([k2, k1]))` |
| 5 | pip 显示版本 26.12.0（wheel 文件名 26.12.00） | PEP 440 release 段尾零规范化（pip 行为）；文件名保持任务书形态，pip 接受 |
| 6 | wheel 混入 __pycache__ | stage 后 import 测试会写 .pyc；组装脚本已排除（dirs 过滤 + .pyc skip）；构建后勿在 stage 内跑 import |
| 7 | louvain/leiden 报 "Graph must be weighted" 或 symbol lookup error | NO-GO 面（代际墙），非 bug——见 COVERAGE.md §3；传权也不追（edge_property buffer 系统 rabbit hole + 结论不变） |
| 8 | HTKW queue block timeout（~5min 自愈） | 瞬态竞争；错峰 + gpu-run.sh 排队，严禁抢卡 |

## 6. 验证状态

**真机实测**（Mars GPU 单卡，经 gpu-run.sh 排队；ht-smi 闭环 no process found；
全日志零 HCR/ATU）：

- **Python 层六算法双通道验证：21 PASS / 0 FAIL**（`mars/tests/test_cugraph_mars.py`）：
  - 通道 1 pylibcugraph：pagerank（vs networkx MAX_ABS=2.980e-08；**vs M3 C++
    harness 基准 0.000e+00 逐位一致**；顶点和=1.0）/ hits（L2 归一 HUB=1.032e-07、
    AUTH=1.670e-07）/ katz（L2=3.539e-08）/ bfs（DIST 精确 [0,1,1,2,3] + PRED
    合法）/ topological_sort（LEVEL [0,1,1,2,3] + 边约束全满足）/ MIS（{2,5} +
    独立 + 极大）
  - 通道 2 cugraph shim（from_edgelist cupy 通道）：六算法全绿（数值同通道 1）
  - **加权 pagerank 实证 PASS**（vs networkx weighted MAX_ABS=2.980e-08）——
    edge_property_view 单分区 raw-ptr 构造路径运行时可用
- **wheel pip install 实测 PASS**（`mars/tests/test_pip_install.sh`）：全新 venv
  离线安装（base deps + wheel）→ GPU smoke；**自足性实证**（LD_LIBRARY_PATH 不含
  platform-build——libcuda/_librmm 经 wheel `_libs/` $ORIGIN 解析）→ pagerank
  vs M3 基准 3.780e-10（float32 精度级）。
- **C++ 层基准**（M3，延续有效）：六算法真 GPU 全绿 + networkx 对拍全绿；
  编译覆盖 104/191 TU（54.5%）。
- 测试覆盖明细：`mars/reports/api-coverage.md`（函数 API）、
  `mars/reports/ops-coverage.md`（算子/图算法）、机器可读
  `mars/reports/coverage_data.{csv,json}`；复现入口 `mars/tests/`。

## 7. 已知限制/边界

1. **87/191 TU 被 hcThrust↔cuda::std::tuple 代际墙定界**（供应商工具链代际差：
   hcThrust 旧 10 参数 null_type 尾填充设计 vs 上游 CCCL 3.x 统一 tuple）。赋值族
   （member operator=）/iterator_traits/zip 消费链结构性不可 shim。候选修复路径
   A/B/C（shadow tuple 头 operator= / zip-输出点手术 / 厂商 hcThrust 升级 CCCL 3.x）
   见 COVERAGE.md §3。
2. **社区发现/链接预测/部分组件 NO-GO**（运行时）：louvain/leiden（compute_modularity/
   refine_clustering/graph_contraction 未定义 + 加权 gate）、jaccard 族（similarity
   未定义，symbol lookup error 实证）、wcc/scc/sssp/betweenness/eigenvector/
   core_number/k_core/triangle_count 等。**编译通过 ≠ 运行时自包含**（M3 关键修正）。
3. **绑定面 = int32 顶点/边 + float32 权重**；v64（int64）变体编译在库但未绑定
   未验证。加权：pagerank 已实证；katz 签名接受权重但 M4 未验证；hits 签名无权重
   参数（上游如此）。
4. **pylibcugraph 层 CSR/CSC 直入**；COO 边elist 入口 NotImplementedError（edgelist
   转换机 = NO-GO 面）——高层 `cugraph.from_edgelist` 用纯 cupy 原语转换可用。
   renumber/symmetrize/drop_self_loops/drop_multi_edges/edge 属性数组（除 float32
   权重外）不支持。
5. **方向语义**：pagerank/hits/katz 需 store_transposed=True（CSC 入邻接）；
   bfs/topological_sort/MIS 需 store_transposed=False（CSR 出邻接）。内部转置
   （transpose_storage）未编译——方向不匹配显式报错。
6. **生态死路**（评估定界 D1-D6）：ucxx（SDK UCX --with-cuda=no）、dask 分布式、
   多卡 mg（设备侧信令约束）、cuda-bindings 直接依赖（rmm-mars 替身层解决）、
   cudf.DataFrame 入口（cudf-mars 未启动）、HNSW/spectral_clustering（→cuvs）。
7. **libcugraph.so 259 raw 未定义符号**（被挡 TU 跨 TU 引用）：shared lib 合法未
   定义 + lazy binding——GO 路径不触及；调用即 symbol lookup error（NO-GO 面信号）。
   Python 层经 RTLD_LAZY 预载兼容（§5.1）。
8. **zip sort/unique NO-GO**（W-SORTZIP 剔除，无悬空引用）；消费 zip sort/unique
   的算法路径不可用。
9. 对拍网络规模 = 小型固定图（5-6 顶点，语义等价性验证）；大规模/随机图对拍 +
   性能基准 = 后续里程碑。

## 8. 相关技能

`mars-hpcc-offline-build`（air-gapped 真机编译运行方法论）、`mars-hpcc-github`
（发布规范）、`mars-hpcc-rmm` / `mars-hpcc-cupy`（依赖栈仓库）、`mars-hpcc-dev-cpp`
（Mars 设备侧编程）、`mars-hpcc-gpu-specs`（GPU 规格与移植优化速查）。