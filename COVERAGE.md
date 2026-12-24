# COVERAGE.md — cugraph-mars 覆盖率文档

> 用户强制交付物。三要素：① 算子覆盖率（GO 子集 / Route A 全集）② API 覆盖率
> （支持率 %，机器可读 `mars/reports/coverage_data.{csv,json}` + 人读表）
> ③ 不支持清单（逐项原因 + 替代路径 + 候选修复）。
> 验证口径见 §4；逐项清单见 `mars/reports/`；测试代码见 `mars/tests/`（可复现）。

## 0. 版本与基线

- **上游基线**：rapidsai/cugraph **26.12.00**（release/26.12，tag v26.12.00）。
- **钉版依赖**：cuco = NVIDIA/cuCollections（rapids-cmake 26.12 钉版 + M1 手术包）；
  raft/rmm = 26.12.00（raft-mars/rmm-mars 仓）；CCCL = 3.6（cccl-staged）；
  cupy = 14.3.0（cupy-mars 仓）。
- **Mars 环境**：HTHPCC SDK 3.10.2.6 / Mars GPU（htcore1000）/ cu-bridge
  nvcc→cucc→htcc 链。
- **交付形态**：wheel `cugraph-26.12.00+cugraph26.12.00.hpcc3.10.2.6-cp312`
  （pylibcugraph 绑定子集 + cugraph 高层 shim + 原生库自足打包）。

## 1. 算子覆盖率（图算法层面）

**分母口径**：Route A 算法全集 = 评估报告 §3.2 可行子集清单 + M2/M3 里程碑
编译/运行时验证清单。双口径：**分组 40 项**（族类计 1 项，本文表用）/
**族成员展开 60 项**（机器可读 `coverage_data.{csv,json}` 用）。
**分子口径**：GO = Python 绑定交付 + 真 Mars GPU 执行验证 + networkx 对拍通过。

### 1.1 GO 子集（6/40 = 15.0%；展开口径 6/60 = 10.0%）——本仓库交付面

| 算法 | 实例化 | 方向语义 | 验证（Python 层，M4） |
|---|---|---|---|
| **pagerank** | `<int32,int32,float,float,false>` | CSC（store_transposed=True） | vs nx MAX_ABS=2.980e-08；vs M3 基准 0.000e+00；**加权变体亦实证**（2.980e-08） |
| **hits** | `<int32,int32,float,false>` | CSC | L2 归一 HUB=1.032e-07 / AUTH=1.670e-07 |
| **katz_centrality** | `<int32,int32,float,float,false>` | CSC | L2=3.539e-08 |
| **bfs** | `<int32,int32,false>` | CSR（store_transposed=False） | DIST 精确 [0,1,1,2,3] + PRED 合法 |
| **topological_sort** | `<int32,int32,false>` | CSR | LEVEL [0,1,1,2,3] + 边约束全满足（**上游无 pyx 绑定，本仓新增**） |
| **maximal_independent_set** | `<int32,int32,false>` | CSR（symmetric） | {2,5} + 独立 + 极大（**上游无 pyx 绑定，本仓新增**） |

### 1.2 NO-GO / 未交付面（34/40；展开口径 54/60）——逐项见 §3

按簇汇总（明细 + 原因 + 替代路径 + 候选修复见 §3 与 `mars/reports/ops-coverage.md`）：

| 簇 | 项数 | 状态 |
|---|---|---|
| 中心性扩展（personalized_pagerank/betweenness/eigenvector） | 3 | NO-GO/未验证 |
| 遍历扩展（ms_bfs/sssp） | 2 | NO-GO（赋值族墙） |
| 组件（wcc/scc/connected_components） | 3 | NO-GO（zip 消费链/墙） |
| 核/三角形（core_number/k_core/ecg/k_truss/triangle_count） | 5 | NO-GO（core_number 族墙） |
| 社区发现（louvain/leiden） | 2 | NO-GO（赋值族 + 加权 gate） |
| 子图/环（induced_subgraph/egonet/simple_cycles） | 3 | NO-GO（extract_induced_subgraphs 墙） |
| 链接预测（jaccard/cosine/overlap/sorensen + all_pairs×4） | 8 | NO-GO（similarity 未定义，实证） |
| 树（MST） | 1 | 编译—运行时未验证—未绑定 |
| 采样（random_walks×3/neighbor_sampling×2/temporal/negative） | 7 | NO-GO/未验证（shuffle/zip 墙） |
| 生成器（rmat/erdos_renyi） | 2 | NO-GO（主生成器被墙；generator_tools 编译） |
| 布局/线性分配/转换（force_atlas2/hungarian/COOtoCSR） | 3 | 编译—运行时未验证 |
| 结构高级面（create_graph_from_edgelist/symmetrize/shuffle/renumber） | 4 | NO-GO（zip 消费链） |

### 1.3 生态死路（评估 §3.1 D1-D6，不计入算法分母）

ucxx（D1：SDK UCX --with-cuda=no）/ dask 分布式（D2）/ 多卡 mg（D3：设备侧信令
约束）/ cuda-bindings 直接依赖（D4：rmm-mars 替身层解决）/ cudf.DataFrame 入口
（D5：cudf-mars 未启动）/ HNSW+spectral_clustering（D6：→cuvs，26.12 唯一 cuvs
消费点已剔除）。逐项处置见 §3.4。

## 2. API 覆盖率（Python 层面）

### 2.1 交付面支持率（本仓库承诺面 = 100%）

| 层 | 交付 API | 支持率 |
|---|---|---|
| pylibcugraph 契约 | ResourceHandle / SGGraph / GraphProperties / exceptions.FailedToConvergeError / pagerank / hits / katz_centrality / bfs / topological_sort / maximal_independent_set（10 项） | **10/10 = 100%** |
| cugraph 高层 shim | Graph / from_edgelist / pagerank / hits / katz_centrality / bfs / topological_sort / maximal_independent_set（8 项） | **8/8 = 100%** |

### 2.2 上游全表面占比（诚实口径）

| 上游表面 | 总数 | 本仓交付 | 占比 | 说明 |
|---|---|---|---|---|
| pylibcugraph .pyx 模块 | 66 | 8（6 算法 + graphs + resource_handle） | 12.1% | 其余 = §3 不支持面（社区发现/链接预测/组件/采样/生成器等） |
| cugraph 顶层函数 | ~136 | 6（+ Graph/from_edgelist 新增） | 4.4% | 上游高层 = cudf 载体（D5 死路）；本仓 shim = cupy 通道等价入口 |
| 高层 cudf 入口 | 全部 | 0 | 0% | D5（cudf-mars 未启动）；替代 = cupy 通道 |

### 2.3 参数级覆盖（绑定面内）

- **核心参数 100%**：alpha/epsilon/max_iterations（pagerank）、tol/max_iter/
  normalized（hits）、alpha/beta/epsilon/max_iterations（katz）、sources/
  depth_limit（bfs）、seed（MIS）、store_transposed/is_symmetric（图构造）。
- **扩展参数 0%（显式 NotImplementedError，诚实缺口）**：personalization/
  initial_guess/precomputed_vertex_out_weight_*（pagerank）、initial_hubs_guess_*
  （hits）、betas（katz）、edge_id/edge_type/edge_start_time/edge_end_time/
  vertices 数组、renumber/symmetrize/drop_self_loops/drop_multi_edges、
  input_array_format="COO"（pylibcugraph 层）。
- **类型面**：int32 顶点/边 + float32 权重（v64/int64 变体编译在库但未绑定未
  验证）。
- **方向语义**：pagerank/hits/katz 需 CSC；bfs/topo/MIS 需 CSR（内部转置未编译，
  方向不匹配显式报错）。

### 2.4 机器可读数据

- `mars/reports/coverage_data.csv` — 逐 API/算法条目（name/layer/category/
  status/reason/alternative/fix_candidate）。
- `mars/reports/coverage_data.json` — 同数据结构化 + 汇总计数。
- 人读清单：`mars/reports/api-coverage.md`（函数 API）+
  `mars/reports/ops-coverage.md`（算子/图算法）。

## 3. 不支持清单（逐项：原因 + 替代路径 + 候选修复）

### 3.1 代际墙簇（hcThrust↔cuda::std::tuple 二体性，87/191 TU）

**根因**：上游 CCCL 3.x 中 thrust::tuple == cuda::std::tuple（类型统一）；本栈
hcThrust 为旧 10 参数 null_type 尾填充设计，与 cccl-staged 的 cuda::std::tuple
（变参）二体——cugraph 的 cuda::std::tuple 流入 hcThrust 机器时 traits/赋值/消费
链逐点断裂。赋值族（member operator=）结构性不可外部添加。

| 项 | 实证 | 替代路径 | 候选修复 |
|---|---|---|---|
| louvain | "Graph must be weighted" gate + compute_modularity/graph_contraction/compute_cluster_keys_and_values 未定义（common_methods_sg 被挡） | networkx.greedy_modularity_communities / label_loving（CPU） | A/B/C（§3.5） |
| leiden | refine_clustering（refine_sg 被挡，iterator_traits<cuda::std::tuple> 墙）+ compute_modularity 未定义 | networkx.algorithms.community.leiden 无 → greedy_modularity_communities（CPU） | A/B/C |
| jaccard/cosine/overlap/sorensen + all_pairs×4 | **symbol lookup error: similarity<int,int,float,false>（rc=127 实证）** | networkx.jaccard_coefficients 等（CPU，小图） | A/B/C |
| wcc/scc/connected_components | strongly_connected_components 等未定义（zip 消费链） | networkx.weakly_connected_components / scipy.sparse.csgraph.connected_components（CPU） | A/B/C |
| sssp/ms_bfs | 赋值墙（C5 捕获修复保留但后续撞赋值墙） | networkx.single_source_shortest_path_length / scipy.csgraph.shortest_path（CPU） | A/B/C |
| betweenness/eigenvector | tuple 墙 + transform_reduce_v void-return 上下文依赖 bug（M2 §6.3 四探针未独立复现） | networkx.betweenness_centrality / eigenvector_centrality（CPU） | A/B/C |
| core_number/k_core/ecg/triangle_count | core_number/extract_induced_subgraphs 未定义 | networkx.core_number / truss_closure（CPU） | A/B/C |
| egonet/induced_subgraph | extract_induced_subgraphs 未定义 | cupy/networkx 子图提取（CPU） | A/B/C |
| k_truss | truss 机器（k_truss 依赖 core_number 族） | networkx.k_truss（CPU） | A/B/C |
| simple_cycles | zip 消费链墙 | networkx.simple_cycles（CPU） | A/B/C |
| random_walks/node2vec/neighbor_sampling/temporal | shuffle_int_*/neighbor_sample 未定义 | cupy 原语自研（host 侧 networkx 兜底） | A/B/C |
| rmat/erdos_renyi 主生成器 | 主生成器被墙（generator_tools 编译通过） | networkx.gnm_random_graph / rmat 生成（CPU） | A/B/C |
| create_graph_from_edgelist/symmetrize/shuffle/renumber | zip 消费链墙 | cupy 原语转换（本仓 from_edgelist 即此路线）/ 预处理输入 | A/B/C |
| zip sort/unique | W-SORTZIP 剔除（无悬空引用） | 裸指针 sort/unique（已恢复） | A（shadow tuple 头） |

### 3.2 编译—运行时未验证面（C++ 在库，未入 M4 交付面）

| 项 | 状态 | 说明 |
|---|---|---|
| minimum_spanning_tree | TU 编译通过；运行时未验证；未绑定 | 后续里程碑候选（raft sparse 依赖面小） |
| negative_sampling | TU 编译通过；运行时未验证 | 同上 |
| force_atlas2 | TU 编译通过；hc_math_func_host_*（4 符号）缺口（仅 force_atlas2 引用，libhpcc_mathlib_host.so 存在未入 NEEDED 闭包）；运行时未验证 | 链接补 -lhpcc_mathlib_host 或 LD_PRELOAD 后可验证 |
| hungarian | TU 编译通过；运行时未验证 | 后续里程碑候选 |
| COOtoCSR | TU 编译通过；运行时未验证 | 后续里程碑候选 |

### 3.3 绑定面诚实缺口（技术可行但 M4 未交付）

| 项 | 原因 | 替代路径 |
|---|---|---|
| v64（int64 顶点/边）变体 | 编译在库（*_sg_v64_e64.cu）但未绑定未验证 | 后续里程碑（shim 加 v64 分发） |
| katz 加权 | 签名接受权重但 M4 未验证（pagerank 加权已实证同机制） | 补验证后升 GO |
| COO 入口（pylibcugraph 层） | edgelist 转换机 = NO-GO 面（create_graph_from_edgelist 被墙） | 高层 from_edgelist（纯 cupy 转换，已交付）/ 手动 CSR 转换 |
| renumber=True | renumber 机器被墙 | 稠密顶点输入（0..N-1）+ renumber=False |
| symmetrize/drop_self_loops/drop_multi_edges | 机器被墙/未验证 | 预处理输入（cupy 原语）/ is_symmetric 标志 |
| edge 属性数组（edge_id/edge_type/time/vertices） | 上游 edge_property buffer 系统多 GPU partition 风格构造（rabbit hole） | float32 权重已支持；其余暂缺 |

### 3.4 生态死路（D1-D6，评估 §3.1 定界不变）

| 项 | 原因 | 处置/替代 |
|---|---|---|
| ucxx（D1） | SDK UCX 1.20.1 --with-cuda=no（真机 ucx_info -v 实证）；ucxx README 要求 UCX CUDA transport | 死路；除非厂商重编 UCX-GPU。图数据全程 GPU，host 中转无意义 |
| dask 分布式（D2） | 运行时语义约束 + D1 + dask-cudf 前置 | 死路；单 GPU（64GB HBM 承载大图） |
| 多卡 mg（D3） | 设备侧跨 GPU 信令不可行；HCCL 主机侧重写≈新做且无业务假设 | 死路；编译期剔除 mg 变体（已做） |
| cuda-bindings 直接依赖（D4） | NVIDIA 官方 wheel 无 hc 对应 | cugraph 内面小（1 文件）；rmm-mars 绑定替身层解决 |
| cudf.DataFrame 入口（D5） | cudf-mars = W2 未启动 | 暂缓；cupy 通道（本仓交付面）；W2 后复评 |
| HNSW/spectral_clustering（D6） | HNSW 已移出 cugraph 归 cuvs；spectral 委派 cuvs::cluster::spectral（26.12 唯一 cuvs 消费点，构建期剔除） | 不在 cugraph 范围；spectral 替代 = sklearn.cluster.SpectralClustering（CPU） |
| libcugraph_etl | cudf 依赖（get_cudf.cmake） | 剔除（诚实缺口） |
| C ABI 层（cugraph_c，56 文件） | 未构建（模板实例化语境依赖完整上游 CMake 构建） | 本仓 C ABI shim（libcugraph_mars_capi）替代其角色 |

### 3.5 候选修复路径（代际墙根治，记录在案）

- **A**：shadow hcThrust `thrust/iterator/detail/tuple_of_iterator_references.h`
  追加 `operator=(const cuda::std::tuple<Us...>&)`（逐元素 tuple-protocol 赋值）
  ——解锁赋值族（16 TU 主簇）；对已交付 TU 有回归风险。
- **B**：cugraph zip-输出点手术（`cuda::std::make_tuple` → `thrust::make_tuple`，
  split-copy 等价）——解锁 zip 消费链簇。
- **C**：厂商 hcThrust 升级至 CCCL 3.x 代际（tuple 统一）——**根治**（对应
  GRAPH_SPIKE C3 观察项；已呈报 lead）。

## 4. 验证口径

- **数值对拍**：networkx 3.7（fa-venv 只读 / venv-cugraph 安装）参考实现；
  容差：pagerank MAX_ABS < 1e-6；hits/katz L2 归一 < 1e-5；bfs DIST 精确 +
  PRED 合法；topo 边约束；MIS 独立 + 极大性质（近似算法不逐值）。
- **对拍网络**：M3 同图（图 A 有向 5v7e / 图 B DAG 5v5e / 图 C 对称 6v7e）——
  语义等价性验证；大规模/随机图对拍 + 性能基准 = 后续里程碑。
- **真卡门禁**：ht-smi 闭环（no process found）+ gpu-run.sh 排队 + timeout 防假死；
  全日志零 HCR/ht_trap/xnack/ATU/cudaError。
- **复现入口**：`mars/tests/test_cugraph_mars.py`（双通道 21 断言）+
  `mars/tests/test_pip_install.sh`（wheel 安装 + 自足性 + GPU smoke）。
- **C++ 层基准延续**：M3 harness（extern template + libcugraph.so）六算法全绿 +
  对拍全绿（M3_REPORT §2-§3）；M4 Python 层与 M3 基准逐位一致（pagerank
  0.000e+00）。

## 5. 已知限制与已知坑

见 [AGENTS.md](AGENTS.md) §5（已知问题与规避）/ §7（已知限制/边界）。
