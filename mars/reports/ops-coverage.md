# 算子覆盖率清单（图算法/kernel 层面）— cugraph-mars

> 五类覆盖之「算子」类（本项目算子 = 图算法 GPU kernel）。机器可读：
> `coverage_data.csv` / `coverage_data.json`。测试代码：`mars/tests/`。
> 总文档：[COVERAGE.md](../../COVERAGE.md)。

## 覆盖率总结

- **GO 子集：6/6 = 100%**（分组口径；Route A 全集 6/40 = 15%，族展开 6/60 = 10%）。
- **编译覆盖（C++ 层）**：sg 子集 104/191 TU = 54.5%（M2 100 + M3 W-GV/W-SORTZIP
  恢复 4）；87/191 TU 被 hcThrust↔cuda::std::tuple 代际墙定界。
- GO 判定口径：Python 绑定交付 + 真 Mars GPU 执行验证 + networkx 对拍通过。

## 支持清单（GO 6 项）

| 算法 | 实例化签名 | 方向 | 验证结果（M4 Python 层） |
|---|---|---|---|
| pagerank | `cugraph::pagerank<int32,int32,float,float,false>`（tuple 返回） | CSC | MAX_ABS=2.980e-08 vs nx；0.000e+00 vs M3；SUM=1.0；45 iters 收敛；**加权实证** |
| hits | `cugraph::hits<int32,int32,float,false>`（hubs/auth 输出参数） | CSC | L2 HUB=1.032e-07 AUTH=1.670e-07 |
| katz_centrality | `cugraph::katz_centrality<int32,int32,float,float,false>` | CSC | L2=3.539e-08 |
| bfs | `cugraph::bfs<int32,int32,false>` | CSR | DIST 精确 [0,1,1,2,3] + PRED 合法 |
| topological_sort | `cugraph::topological_sort<int32,int32,false>` | CSR | LEVEL [0,1,1,2,3] + 边约束 |
| maximal_independent_set | `cugraph::maximal_independent_set<int32,int32,false>`（RngState） | CSR sym | {2,5} + 独立 + 极大 |

运行时覆盖确认（M3 延续 + M4 Python 层）：rmm allocator（device_uvector 分配/释放）、
warp64 内核执行（shfl 独立 32 组语义对这些 kernel 友好）、lazy binding（未调用面
不炸）、stderr 零 HCR/ATU。

## 不支持清单（逐项原因 + 替代路径 + 候选修复）

### 代际墙簇（87 TU 根因：hcThrust↔cuda::std::tuple 二体性）

| 算法 | 原因（实证） | 替代路径 | 候选修复 |
|---|---|---|---|
| louvain | compute_modularity/graph_contraction/compute_cluster_keys_and_values 未定义（common_methods_sg 被挡；赋值族 member operator= 不可 shim）+ "Graph must be weighted" gate | networkx.greedy_modularity_communities（CPU） | A/B/C |
| leiden | refine_clustering（iterator_traits<cuda::std::tuple> 墙）+ compute_modularity 未定义 | networkx.greedy_modularity_communities（CPU） | A/B/C |
| jaccard/cosine/overlap/sorensen + all_pairs×4 | all_pairs_similarity/similarity 未定义（**symbol lookup error rc=127 实证**） | networkx 对应（CPU，小图） | A/B/C |
| wcc/scc/connected_components | strongly_connected_components 等未定义（zip 消费链） | networkx/scipy.csgraph（CPU） | A/B/C |
| sssp/ms_bfs | 赋值族墙（C5 捕获修复保留但后续撞墙） | networkx/scipy.csgraph（CPU） | A/B/C |
| betweenness/eigenvector | tuple 墙 + transform_reduce_v void-return 上下文依赖 bug（M2 四探针未独立复现） | networkx（CPU） | A/B/C |
| core_number/k_core/ecg/k_truss/triangle_count | core_number/extract_induced_subgraphs 未定义（zip 消费链） | networkx（CPU） | A/B/C |
| induced_subgraph/egonet/simple_cycles | extract_induced_subgraphs / zip 链未定义 | cupy/networkx（CPU） | A/B/C |
| random_walks×3/neighbor_sampling×4/temporal | shuffle_int_*/neighbor_sample 未定义 | cupy 原语/networkx | A/B/C |
| rmat/erdos_renyi 主生成器 | 主生成器被墙（generator_tools 编译通过） | networkx（CPU） | A/B/C |
| create_graph_from_edgelist/symmetrize/shuffle/renumber | zip 消费链墙 | cupy 原语（from_edgelist 即此路线） | A/B/C |
| zip sort/unique | W-SORTZIP 剔除（无悬空引用） | 裸指针 sort/unique（已恢复） | A |

候选修复路径（COVERAGE.md §3.5）：A = shadow hcThrust tuple 头追加
cuda::std::tuple operator=；B = cugraph zip-输出点手术；C = 厂商 hcThrust 升级
CCCL 3.x（根治，已呈报）。

### 编译—运行时未验证面

| 算法 | 状态 | 说明 |
|---|---|---|
| minimum_spanning_tree | TU 编译通过；未验证未绑定 | 后续里程碑候选 |
| negative_sampling | TU 编译通过；未验证 | 后续里程碑候选 |
| force_atlas2 | TU 编译通过；hc_math_func_host_*（4 符号）缺口 | 链接补 -lhpcc_mathlib_host 后可验证 |
| hungarian | TU 编译通过；未验证 | 后续里程碑候选 |
| COOtoCSR | TU 编译通过；未验证 | 后续里程碑候选 |

### 生态死路（不计入算法分母）

ucxx（D1）/ dask（D2）/ 多卡 mg（D3）/ cuda-bindings 直接依赖（D4）/ cudf 入口
（D5）/ HNSW+spectral（D6，→cuvs）/ libcugraph_etl（cudf 依赖）——逐项见
COVERAGE.md §3.4。

## 验证口径

networkx 3.7 参考对拍（容差：pagerank MAX_ABS<1e-6；hits/katz L2<1e-5；bfs 精确；
topo/MIS 性质）；M3 同图（A 有向 5v7e / B DAG 5v5e / C 对称 6v7e）；真卡门禁
（ht-smi 闭环 + gpu-run.sh 排队 + 零 HCR）。复现：`mars/tests/test_cugraph_mars.py`。