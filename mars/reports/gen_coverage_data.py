#!/usr/bin/env python3
"""gen_coverage_data.py — 生成 mars/reports/coverage_data.{csv,json}（单一数据源）。

数据口径与 COVERAGE.md / mars/reports/{api,ops}-coverage.md 一致。
"""
import csv
import json
import os

# ---- algorithm capability entries (layer=algorithm) ----
# (name, status, reason, alternative, fix_candidate)
ALGOS = [
    # GO subset (6)
    ("pagerank", "go", "", "", ""),
    ("hits", "go", "", "", ""),
    ("katz_centrality", "go", "", "", ""),
    ("bfs", "go", "", "", ""),
    ("topological_sort", "go", "上游无 pyx 绑定；本仓新增绑定", "", ""),
    ("maximal_independent_set", "go", "上游无 pyx 绑定；本仓新增绑定", "", ""),
    # centrality extensions
    ("personalized_pagerank", "unsupported",
     "personalization+sort 路径未运行时验证（lazy binding 风险面）",
     "初版以 pagerank 基础面替代", "A/B/C"),
    ("betweenness_centrality", "unsupported",
     "hcThrust tuple 代际墙 + transform_reduce_v void-return 上下文依赖 bug",
     "networkx.betweenness_centrality（CPU）", "A/B/C"),
    ("eigenvector_centrality", "unsupported",
     "tuple 代际墙 + transform_reduce_v void-return bug",
     "networkx.eigenvector_centrality（CPU）", "A/B/C"),
    # traversal extensions
    ("ms_bfs", "unsupported", "tuple 赋值族墙（C5 捕获修复保留但后续撞赋值墙）",
     "networkx.multi_source_dijkstra / scipy.csgraph（CPU）", "A/B/C"),
    ("sssp", "unsupported", "tuple 赋值族墙",
     "networkx.single_source_shortest_path_length / scipy.csgraph（CPU）", "A/B/C"),
    # components
    ("weakly_connected_components", "unsupported", "tuple 代际墙（TU 被挡）",
     "networkx.weakly_connected_components（CPU）", "A/B/C"),
    ("strongly_connected_components", "unsupported",
     "strongly_connected_components 未定义（zip 消费链）",
     "networkx.strongly_connected_components（CPU）", "A/B/C"),
    ("connected_components", "unsupported", "wcc 族（无向变体）",
     "scipy.sparse.csgraph.connected_components（CPU）", "A/B/C"),
    # cores / triangles
    ("core_number", "unsupported", "core_number 未定义（zip 消费链）",
     "networkx.core_number（CPU）", "A/B/C"),
    ("k_core", "unsupported", "依赖 core_number（运行时 NO-GO；TU 编译通过）",
     "networkx.k_core（CPU）", "A/B/C"),
    ("ecg", "unsupported", "core_number 族墙", "networkx（CPU）", "A/B/C"),
    ("k_truss", "unsupported", "truss 机器（依赖 core_number 族）",
     "networkx.k_truss（CPU）", "A/B/C"),
    ("triangle_count", "unsupported", "zip/交集消费链墙",
     "networkx.triangles（CPU）", "A/B/C"),
    # community detection
    ("louvain", "unsupported",
     "tuple 赋值族（compute_modularity/graph_contraction/"
     "compute_cluster_keys_and_values 未定义）+ 加权 gate",
     "networkx.greedy_modularity_communities（CPU）", "A/B/C"),
    ("leiden", "unsupported",
     "iterator_traits<cuda::std::tuple> 墙（refine_clustering）+ "
     "compute_modularity 未定义",
     "networkx.greedy_modularity_communities（CPU）", "A/B/C"),
    # subgraph / cycles
    ("induced_subgraph", "unsupported", "extract_induced_subgraphs 未定义",
     "cupy/networkx 子图提取（CPU）", "A/B/C"),
    ("egonet", "unsupported", "extract_induced_subgraphs 未定义",
     "cupy/networkx ego 提取（CPU）", "A/B/C"),
    ("simple_cycles", "unsupported", "zip 消费链墙",
     "networkx.simple_cycles（CPU）", "A/B/C"),
    # link prediction
    ("jaccard_coefficients", "unsupported",
     "all_pairs_similarity/similarity 未定义（symbol lookup error 实证）",
     "networkx.jaccard_coefficients（CPU，小图）", "A/B/C"),
    ("cosine_coefficients", "unsupported", "similarity 同族未定义",
     "networkx.cosine_similarity（CPU）", "A/B/C"),
    ("overlap_coefficients", "unsupported", "similarity 同族未定义",
     "networkx（CPU）", "A/B/C"),
    ("sorensen_coefficients", "unsupported", "similarity 同族未定义",
     "networkx（CPU）", "A/B/C"),
    ("all_pairs_jaccard_coefficients", "unsupported", "all_pairs_similarity 同族",
     "networkx（CPU）", "A/B/C"),
    ("all_pairs_cosine_coefficients", "unsupported", "all_pairs_similarity 同族",
     "networkx（CPU）", "A/B/C"),
    ("all_pairs_overlap_coefficients", "unsupported", "all_pairs_similarity 同族",
     "networkx（CPU）", "A/B/C"),
    ("all_pairs_sorensen_coefficients", "unsupported", "all_pairs_similarity 同族",
     "networkx（CPU）", "A/B/C"),
    # tree
    ("minimum_spanning_tree", "compiled_unverified",
     "TU 编译通过；运行时未验证；未绑定", "后续里程碑候选", ""),
    # sampling
    ("uniform_random_walks", "unsupported", "shuffle/zip 消费链墙",
     "networkx.random_walk（CPU）", "A/B/C"),
    ("biased_random_walks", "unsupported", "shuffle/zip 消费链墙",
     "networkx.random_walk（CPU）", "A/B/C"),
    ("node2vec_random_walks", "unsupported", "shuffle/zip 消费链墙",
     "host 侧 node2vec（CPU）", "A/B/C"),
    ("homogeneous_uniform_neighbor_sample", "unsupported",
     "shuffle_int_* 未定义", "cupy 原语自研", "A/B/C"),
    ("homogeneous_biased_neighbor_sample", "unsupported",
     "shuffle_int_* 未定义", "cupy 原语自研", "A/B/C"),
    ("heterogeneous_uniform_neighbor_sample", "unsupported",
     "shuffle_int_* 未定义", "cupy 原语自研", "A/B/C"),
    ("heterogeneous_biased_neighbor_sample", "unsupported",
     "shuffle_int_* 未定义", "cupy 原语自研", "A/B/C"),
    ("temporal_neighbor_sampling", "unsupported", "neighbor_sample 被挡",
     "cupy 原语自研", "A/B/C"),
    ("negative_sampling", "compiled_unverified",
     "TU 编译通过；运行时未验证", "后续里程碑候选", ""),
    # generators
    ("generate_rmat_edgelist", "unsupported",
     "rmat 主生成器被墙（generator_tools 编译通过）",
     "networkx.random_degree_sequence_graph 等（CPU）", "A/B/C"),
    ("generate_rmat_edgelists", "unsupported", "rmat 主生成器被墙",
     "networkx（CPU）", "A/B/C"),
    ("erdos_renyi_generator", "unsupported", "主生成器被墙",
     "networkx.gnm_random_graph / erdos_renyi_graph（CPU）", "A/B/C"),
    # layout / linear assignment / converters
    ("force_atlas2", "compiled_unverified",
     "TU 编译通过；hc_math_func_host_*（4 符号）缺口（libhpcc_mathlib_host.so "
     "存在未入 NEEDED 闭包）；运行时未验证",
     "链接补 -lhpcc_mathlib_host 或 LD_PRELOAD 后可验证", ""),
    ("hungarian", "compiled_unverified", "TU 编译通过；运行时未验证",
     "scipy.optimize.linear_sum_assignment（CPU）", ""),
    ("coo_to_csr", "compiled_unverified", "TU 编译通过；运行时未验证",
     "cupy 原语转换（本仓 from_edgelist 即此路线）", ""),
    # structure advanced
    ("create_graph_from_edgelist", "unsupported", "zip 消费链墙",
     "cugraph.from_edgelist（纯 cupy 转换，已交付）", "A/B/C"),
    ("symmetrize_edgelist", "unsupported", "zip 消费链墙",
     "cupy concatenate + 去重（预处理）", "A/B/C"),
    ("shuffle_int_family", "unsupported", "zip 消费链墙", "cupy permutation",
     "A/B/C"),
    ("renumber_relabel_machinery", "unsupported", "renumber 机器被墙",
     "稠密顶点输入（0..N-1）+ renumber=False", "A/B/C"),
    # ecosystem dead ends
    ("spectral_clustering", "dead_end",
     "26.12 委派 cuvs::cluster::spectral（唯一 cuvs 消费点；构建期剔除）",
     "sklearn.cluster.SpectralClustering（CPU）", ""),
    ("hnsw", "out_of_scope", "已移出 cuGraph 归 cuvs", "cuvs 另行定界", ""),
    ("dask_distributed", "dead_end",
     "D2：运行时语义约束 + ucxx 死路 + dask-cudf 前置",
     "单 GPU（64GB HBM 承载大图）", ""),
    ("multi_gpu_mg", "dead_end",
     "D3：设备侧跨 GPU 信令不可行；HCCL 主机侧重写≈新做且无业务假设",
     "单 GPU", ""),
    ("ucxx", "dead_end",
     "D1：SDK UCX 1.20.1 --with-cuda=no（真机实证）；ucxx 要求 UCX CUDA transport",
     "死路（除非厂商重编 UCX-GPU）", ""),
    ("cudf_entry", "dead_end",
     "D5：cudf.DataFrame 载体（cudf-mars 未启动）",
     "cupy 通道（本仓交付面）；W2 后复评", ""),
    ("cuda_bindings_direct", "dead_end",
     "D4：NVIDIA 官方 wheel 无 hc 对应（cugraph 内面小：1 文件）",
     "rmm-mars 绑定替身层解决", ""),
    ("libcugraph_etl", "excluded", "cudf 依赖（get_cudf.cmake）", "剔除", ""),
]

# ---- API entries (layer=api) ----
APIS = [
    # pylibcugraph delivered surface (10)
    ("pylibcugraph.ResourceHandle", "go", "", "", ""),
    ("pylibcugraph.SGGraph", "go", "CSR/CSC 直入；COO/renumber/symmetrize/drop_* 不支持", "", ""),
    ("pylibcugraph.GraphProperties", "go", "is_multigraph=True 不支持", "", ""),
    ("pylibcugraph.exceptions.FailedToConvergeError", "go", "", "", ""),
    ("pylibcugraph.pagerank", "go", "personalization/initial_guess/precomputed 参数不支持", "", ""),
    ("pylibcugraph.hits", "go", "initial_hubs_guess 参数不支持", "", ""),
    ("pylibcugraph.katz_centrality", "go", "betas 参数不支持；加权签名接受未验证", "", ""),
    ("pylibcugraph.bfs", "go", "", "", ""),
    ("pylibcugraph.topological_sort", "go", "上游无此绑定；本仓新增", "", ""),
    ("pylibcugraph.maximal_independent_set", "go", "上游无此绑定；本仓新增", "", ""),
    # cugraph high-level shim (8)
    ("cugraph.Graph", "go", "cupy 边elist 载体（cudf 载体 D5 不支持）", "", ""),
    ("cugraph.from_edgelist", "go", "纯 cupy 原语转换（lexsort/searchsorted）", "", ""),
    ("cugraph.pagerank", "go", "", "", ""),
    ("cugraph.hits", "go", "", "", ""),
    ("cugraph.katz_centrality", "go", "", "", ""),
    ("cugraph.bfs", "go", "", "", ""),
    ("cugraph.topological_sort", "go", "", "", ""),
    ("cugraph.maximal_independent_set", "go", "", "", ""),
    # upstream surface not delivered (representative)
    ("pylibcugraph.MGGraph", "dead_end", "D3 多卡死路", "单 GPU", ""),
    ("pylibcugraph.comms（NCCL comms）", "dead_end", "D3 多卡死路", "单 GPU", ""),
    ("cugraph.dask.*（42 文件分布式镜像）", "dead_end", "D2 分布式死路", "单 GPU", ""),
    ("cugraph.read_edgelist（cudf 载体）", "dead_end", "D5 cudf 未启动",
     "cugraph.from_edgelist（cupy 通道）", ""),
    ("pylibcugraph 其余 58 .pyx（社区发现/链接预测/组件/采样/生成器/结构等）",
     "unsupported", "代际墙/未验证面（逐项见 algorithm 条目）",
     "见 algorithm 条目替代路径", "A/B/C"),
]

STATUS_ORDER = {"go": 0, "compiled_unverified": 1, "unsupported": 2,
                "dead_end": 3, "out_of_scope": 4, "excluded": 5}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for name, status, reason, alt, fix in ALGOS:
        rows.append({"name": name, "layer": "algorithm", "status": status,
                     "reason": reason, "alternative": alt,
                     "fix_candidate": fix})
    for name, status, reason, alt, fix in APIS:
        rows.append({"name": name, "layer": "api", "status": status,
                     "reason": reason, "alternative": alt,
                     "fix_candidate": fix})

    # CSV
    csv_path = os.path.join(here, "coverage_data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "name", "layer", "status", "reason", "alternative",
            "fix_candidate"])
        w.writeheader()
        w.writerows(rows)

    # JSON (structured + summary)
    def count(layer, status=None):
        return sum(1 for r in rows if r["layer"] == layer
                   and (status is None or r["status"] == status))

    algos_go = count("algorithm", "go")
    algos_total = count("algorithm")
    apis_go = count("api", "go")
    apis_total = count("api")
    data = {
        "baseline": {
            "upstream": "rapidsai/cugraph 26.12.00 (tag v26.12.00)",
            "mars_version_id": "cugraph26.12.00-hpcc3.10.2.6",
            "sdk": "HTHPCC SDK 3.10.2.6",
        },
        "summary": {
            "algorithms": {
                "route_a_total": algos_total,
                "go": algos_go,
                "go_rate_pct": round(100.0 * algos_go / algos_total, 1),
                "compiled_unverified": count("algorithm", "compiled_unverified"),
                "unsupported": count("algorithm", "unsupported"),
                "dead_end": count("algorithm", "dead_end"),
                "out_of_scope": count("algorithm", "out_of_scope"),
                "excluded": count("algorithm", "excluded"),
            },
            "api": {
                "delivered_total": apis_go,
                "delivered_rate_pct": 100.0,
                "upstream_pyx_modules_total": 66,
                "upstream_pyx_delivered": 8,
                "upstream_pyx_rate_pct": round(100.0 * 8 / 66, 1),
                "upstream_cugraph_top_functions_total": 136,
                "upstream_cugraph_top_delivered": 6,
                "upstream_cugraph_top_rate_pct": round(100.0 * 6 / 136, 1),
            },
            "generation_wall_tus": {"blocked": 87, "total_subset": 191,
                                    "compiled": 104},
        },
        "entries": rows,
    }
    json_path = os.path.join(here, "coverage_data.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)

    print(f"csv: {csv_path} ({len(rows)} rows)")
    print(f"json: {json_path}")
    print(f"algorithms: {algos_go}/{algos_total} GO "
          f"({data['summary']['algorithms']['go_rate_pct']}%)")
    print(f"api delivered: {apis_go}/{apis_go} = 100%")


if __name__ == "__main__":
    main()