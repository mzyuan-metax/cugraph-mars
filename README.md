# cuGraph on Mars HTHPCC

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**cuGraph**（[rapidsai/cugraph](https://github.com/rapidsai/cugraph)）是 RAPIDS 生态的 GPU 图分析库，提供中心性、遍历、组件、社区发现、链接预测等数十种图算法的 GPU 加速实现（C++ 内核库 libcugraph + Cython 绑定 pylibcugraph + 高层 Python API cugraph）。本仓库将 cuGraph 26.12.00 的**单 GPU 经典算法子集**移植到 **Mars HTHPCC** 平台（htcc 工具链 + hc_runtime + Mars GPU），交付经真机验证的算法集合、pylibcugraph 契约绑定层与可安装 wheel。

- 上游仓库：https://github.com/rapidsai/cugraph
- 许可证：Apache-2.0（上游 LICENSE 保留于本仓库）
- 本仓库：https://github.com/mzyuan-metax/cugraph-mars.git

## 1. 概述

cuGraph 面向 GPU 图分析：以 CSR/CSC 稀疏结构承载图数据，内核为经典数据并行算法（frontier 遍历、直方图/排序、原子收缩、标签迭代），无 tensor-core/TMA 依赖——这使其成为 Mars HTHPCC 上可行度最高的 RAPIDS 库之一。

本移植交付 **M3 里程碑真机验证通过的算法子集**（Route A 部分 GO）：pagerank、hits、katz、bfs、topological_sort、maximal_independent_set 六算法在 Mars GPU 上执行全绿并与 networkx 参考实现对拍通过；绑定层为 pylibcugraph 契约的 Cython 子集（cupy 数组通道）+ cugraph 高层 shim（`import cugraph` 命名空间不变）。不支持面（社区发现/链接预测/部分组件等）为供应商工具链代际墙（hcThrust↔cuda::std::tuple）与生态死路（cudf/dask/多卡/ucxx），逐项定界见 [COVERAGE.md](COVERAGE.md) 与 `mars/reports/`。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| main | 26.12.00 | 六算法 GO 子集 + pylibcugraph 契约绑定 + wheel 交付 |

## 2. 特性

**支持（真机验证）**：

- 中心性/链接分析：PageRank（含加权图）、HITS、Katz centrality
- 遍历：单源 BFS（距离 + 前驱）
- DAG：拓扑排序（层级输出）
- 组件/独立集：最大独立集（随机化贪心，seed 确定性）
- 图构造：CSR/CSC offsets+indices 直入（int32 顶点/边、float32 权重可选）；cupy 边elist 输入（高层 `from_edgelist`，cupy 原语转换）
- 绑定契约：pylibcugraph（ResourceHandle/SGGraph/GraphProperties + 算法函数，cupy `__cuda_array_interface__` 通道）；cugraph 高层 shim（`import cugraph` 不变）
- 打包：单 wheel 自足（原生库随包，`$ORIGIN` rpath 解析；pip 离线安装实测）

**不支持（逐项原因与替代路径见 [COVERAGE.md](COVERAGE.md) §3 与 `mars/reports/`）**：

- 社区发现：louvain、leiden（tuple 赋值族墙：compute_modularity/refine_clustering 等未定义）
- 链接预测：jaccard/cosine/overlap/sorensen 及 all-pairs 变体（similarity 未定义，symbol lookup error 实证）
- 组件/核/中心性扩展：wcc、scc、sssp、ms_bfs、betweenness、eigenvector、core_number、k_core、triangle_count、ecg、k_truss、egonet、induced_subgraph、simple_cycles（代际墙/上下文依赖 bug）
- 采样/生成器/结构高级面：random walks、neighbor sampling、rmat/erdos_renyi 主生成器、create_graph_from_edgelist、symmetrize、shuffle、renumber（zip 消费链墙/未验证）
- 入口与生态：cudf.DataFrame 入口（cudf-mars 未启动）、dask 分布式、多卡、ucxx、spectral_clustering（cuvs 依赖）、HNSW（已移出 cuGraph）、libcugraph_etl（cudf 依赖）
- 参数面：personalization/initial_guess/precomputed 扩展参数、per-vertex betas、renumber/symmetrize/drop_* 图选项（绑定层显式 NotImplementedError）

## 3. 功能

核心功能：GPU 图算法计算（稀疏图 CSR/CSC 承载，cupy 数组进出）、资源/图对象生命周期管理（RAII 契约）、wheel 化分发。使用场景：大规模图中心性计算、图遍历、DAG 分析、独立集求解（单 Mars GPU，64GB HBM 承载大图）。

**测试覆盖情况**（本项目涉及的类别；清单见 `mars/reports/`，测试代码见 `mars/tests/`）：

- 算子（图算法）：GO 子集 6/6 算法真 Mars GPU 执行 + networkx 对拍全绿（21/21 断言通过）；Route A 全集覆盖率 6/40 = 15%（分组口径；族展开 6/60 = 10%——不支持面逐项定界，见 [COVERAGE.md](COVERAGE.md) §1-§2）
- 函数 API：交付面 12/12 = 100%（pylibcugraph 契约：4 核心 API + 6 算法函数 + 2 新增绑定）；上游全表面 8/66 pyx 模块 = 12.1%（其余为不支持/死路面，逐项见 `mars/reports/api-coverage.md`）

## 4. 提示词

完整提示词见 [mars/PROMPT.md](mars/PROMPT.md)。精简版（可复制）：

```bash
# 环境检测（Mars GPU 空闲 + SDK）
ht-smi | tail -8 && ls /opt/hpcc/bin/htcc

# 下载源码
git clone https://github.com/mzyuan-metax/cugraph-mars.git && cd cugraph-mars

# 编译（libcugraph 子集 → C ABI shim → pylibcugraph 绑定 → wheel；详见 AGENTS.md §4）
bash mars/scripts/build_libcugraph.sh all
bash mars/scripts/build_m4_capi.sh && bash mars/scripts/build_m4_venv.sh
bash mars/scripts/build_m4_python.sh
python mars/scripts/build_m4_wheel.py <stage_dir> <out_dir>

# 安装 + 运行 Demo（离线 wheelhouse）
pip install --no-index --find-links <wheelhouse> cugraph-26.12.00+cugraph26.12.00.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
bash mars/tests/run_m4_test.sh   # 或经 gpu-run.sh 排队执行
```

## 5. 编译

完整构建指南（环境变量、include 栈、墙修复台账）见 [AGENTS.md](AGENTS.md) §4。核心命令：

```bash
bash mars/scripts/build_libcugraph.sh all    # libcugraph sg 子集（104/191 TU → libcugraph.so）
bash mars/scripts/build_m4_capi.sh           # C ABI shim（libcugraph_mars_capi.so）
bash mars/scripts/build_m4_python.sh         # pylibcugraph 子集扩展模块 + wheel staging
python mars/scripts/build_m4_wheel.py <stage> <out>   # wheel 组装
```

前置条件：Mars HTHPCC 环境（htcc/cu-bridge 工具链 + CCCL/rmm/raft/cuco 依赖栈，路径经环境变量覆盖，默认值见脚本头部）。编译限核：`taskset -c 0-7 nice -n 10` + JOBS 4~6。

## 6. 验证

测试条件：Mars GPU（单卡）+ Python 3.12 venv（cupy-mars/rmm-mars 依赖栈）+ networkx/scipy（参考实现）。

```bash
# 六算法 Python 层验证（pylibcugraph + cugraph shim 双通道 vs networkx，M3 同图同容差）
gpu-run.sh -g 1 -t 300 mars/tests/run_m4_test.sh

# wheel pip install 实测（全新 venv 离线安装 + 自足性 + GPU smoke）
gpu-run.sh -g 1 -t 300 mars/tests/test_pip_install.sh <wheel 路径> [wheelhouse]
```

逐项验证数据见 [AGENTS.md](AGENTS.md) §6 与 `mars/reports/`。

## 7. 运行（Demo）

```python
import cupy, numpy, cugraph

# 边elist（cupy int32 device 数组）→ 图对象
srcs = cupy.asarray([0, 0, 1, 2, 3, 3, 4], dtype=numpy.int32)
dsts = cupy.asarray([1, 2, 2, 3, 0, 4, 0], dtype=numpy.int32)
G = cugraph.from_edgelist(srcs, dsts, directed=True)

# PageRank（真 Mars GPU）
vertices, scores = cugraph.pagerank(G, alpha=0.85, epsilon=1e-7, max_iterations=500)
print(scores.get())

# 其他：cugraph.hits / katz_centrality / bfs / topological_sort / maximal_independent_set
```

pylibcugraph 契约层用法（CSR/CSC 直入）见各模块 docstring 与 `mars/tests/test_cugraph_mars.py`。

## 8. Requirements

- **硬件**：Mars GPU（单卡；大图受 64GB HBM 承载）
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（htcc/cu-bridge 工具链 + hc_runtime）
- **Python**：3.12（cp312 wheel）
- **关键依赖**（精确版本锁定见 [mars/DEPS.md](mars/DEPS.md) 与 `mars/requirements.txt` 同源清单；安装脚本 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| [cupy-mars](https://github.com/mzyuan-metax/cupy-mars) | 14.3.0 | cupy 数组通道（`import cupy`） |
| [rmm-mars](https://github.com/mzyuan-metax/rmm-mars) | 26.12.00 | GPU 内存管理（_librmm.so 已随 wheel 打包） |
| [raft-mars](https://github.com/mzyuan-metax/raft-mars) | 26.12.00 | 基座原语（编译期依赖；运行期头文件内联） |
| networkx / scipy | 3.7 / 1.17 | 参考实现对拍（验证用） |

- **环境变量**：`CUPY_HPCC_INCLUDE_PATH`（cupy-mars 部署标准设置，指向 cu-bridge 头目录）；GPU 设备经 `CUDA_VISIBLE_DEVICES` 选择。

## 9. Release 情况

- 发布形态：孤儿单提交 + tag `v26.12.00`（与上游 tag 同名）+ 双分支（main / 26.12.00）。
- 预编译 wheel 附件：`cugraph-26.12.00+cugraph26.12.00.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`（单 wheel 自足：pylibcugraph 绑定 + cugraph shim + 原生库 `_libs/`）。
- Releases 页：https://github.com/mzyuan-metax/cugraph-mars/releases
- 许可与引用：Apache-2.0（上游 LICENSE）；引用请指向 rapidsai/cugraph 上游。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.