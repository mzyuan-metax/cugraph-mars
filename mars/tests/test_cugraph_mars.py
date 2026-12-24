#!/usr/bin/env python3
"""test_cugraph_mars.py — M4 验证：cugraph-mars Python 层 6 算法 vs networkx。

经两条通道验证（语义等价延续 M3 networkx 对拍基准）：
  1. pylibcugraph 契约层（ResourceHandle/SGGraph + 6 算法函数，cupy 数组）
  2. cugraph 高层 shim（from_edgelist cupy 通道 → 同算法）

测试图（与 M3 完全一致）：
  A（有向 5v 7e 无 dangling 强连通）：(0,1),(0,2),(1,2),(2,3),(3,0),(3,4),(4,0)
    → pagerank / hits / katz / bfs
  B（DAG 5v 5e）：(0,1),(0,2),(1,3),(2,3),(3,4) → topological_sort
  C（对称 6v 7e 双三角+桥）：(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(2,3) → mis

容差（M3 口径）：pagerank MAX_ABS < 1e-6；hits/katz L2 归一 < 1e-5；
bfs DIST 精确 + PRED 合法；topo 边约束；mis 独立+极大性质。
附加（信息性）：加权 pagerank vs networkx（weighted 路径实证）。

运行（真机，经 gpu-run.sh）：CUDA_VISIBLE_DEVICES=1 gpu-run.sh -g 1 -t 300 \
    run_m4_test.sh
输出：机器可读 PASS/FAIL 行 + 汇总表；退出码 = 失败数。
"""
import math
import sys

import numpy as np

try:
    import networkx as nx
except ImportError:
    print("networkx missing — install networkx in the test venv")
    sys.exit(2)

import cupy

import pylibcugraph
import cugraph

FAILURES = []
RESULTS = []


def record(name, passed, detail=""):
    RESULTS.append((name, passed, detail))
    if not passed:
        FAILURES.append(name)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def l2(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def maxdiff(a, b):
    return float(max((abs(x - y) for x, y in zip(a, b)), default=float("nan")))


A_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 0), (3, 4), (4, 0)]
B_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
C_EDGES = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)]

GA = nx.DiGraph(A_EDGES)
GB = nx.DiGraph(B_EDGES)
GC = nx.Graph(C_EDGES)

# ---- M3 基准值（cugraph 真 GPU 已验证输出，networkx 对拍全绿）----
M3_PAGERANK = [0.244824514, 0.134050414, 0.247993261, 0.240794271, 0.132337570]
M3_BFS_DIST = [0, 1, 1, 2, 3]
M3_TOPO_LEVEL = [0, 1, 1, 2, 3]


def cupy_edges(edges):
    srcs = cupy.asarray([e[0] for e in edges], dtype=np.int32)
    dsts = cupy.asarray([e[1] for e in edges], dtype=np.int32)
    return srcs, dsts


def main():
    print("=" * 74)
    print("M4 cugraph-mars Python 层验证（pylibcugraph + cugraph shim vs networkx）")
    print("=" * 74)

    rh = pylibcugraph.ResourceHandle()

    # ================= pylibcugraph 契约层 =================
    print("\n--- 通道 1：pylibcugraph（ResourceHandle/SGGraph + cupy 数组）---")

    # -- pagerank（图 A，CSC）--
    try:
        # CSC 直入（M3 基准形态）：offsets/indices 与 M3 harness 一致
        offs = cupy.asarray([0, 2, 3, 5, 6, 7], dtype=np.int32)
        idxs = cupy.asarray([3, 4, 0, 0, 1, 2, 3], dtype=np.int32)
        props = pylibcugraph.GraphProperties(is_symmetric=False)
        G = pylibcugraph.SGGraph(rh, props, offs, idxs,
                                 store_transposed=True, input_array_format="CSR")
        vertices, scores = pylibcugraph.pagerank(
            rh, G, None, None, None, None, 0.85, 1e-7, 500, False)
        scores_h = scores.get()
        ref = [nx.pagerank(GA, alpha=0.85, max_iter=100, tol=1e-8)[v]
               for v in range(len(scores_h))]
        d_nx = maxdiff(scores_h, ref)
        d_m3 = maxdiff(scores_h, M3_PAGERANK)
        record("plc.pagerank vs networkx", d_nx < 1e-6, f"MAX_ABS={d_nx:.3e}")
        record("plc.pagerank vs M3 基准", d_m3 < 1e-6, f"MAX_ABS={d_m3:.3e}")
        record("plc.pagerank 顶点和", abs(float(scores_h.sum()) - 1.0) < 1e-6,
               f"SUM={float(scores_h.sum()):.9f}")
    except Exception as e:  # noqa: BLE001
        record("plc.pagerank", False, f"EXCEPTION: {e}")

    # -- hits（图 A，CSC）--
    try:
        offs = cupy.asarray([0, 2, 3, 5, 6, 7], dtype=np.int32)
        idxs = cupy.asarray([3, 4, 0, 0, 1, 2, 3], dtype=np.int32)
        props = pylibcugraph.GraphProperties(is_symmetric=False)
        G = pylibcugraph.SGGraph(rh, props, offs, idxs,
                                 store_transposed=True, input_array_format="CSR")
        vertices, hubs, auths = pylibcugraph.hits(
            rh, G, 1e-7, 500, None, None, True, False)
        hubs_h, auths_h = hubs.get(), auths.get()
        h_ref, a_ref = nx.hits(GA, max_iter=500, tol=1e-8)
        hr = [h_ref[v] for v in range(len(hubs_h))]
        ar = [a_ref[v] for v in range(len(auths_h))]
        dh = maxdiff(l2(hubs_h), l2(hr))
        da = maxdiff(l2(auths_h), l2(ar))
        record("plc.hits vs networkx", max(dh, da) < 1e-5,
               f"HUB={dh:.3e} AUTH={da:.3e} (L2)")
    except Exception as e:  # noqa: BLE001
        record("plc.hits", False, f"EXCEPTION: {e}")

    # -- katz（图 A，CSC）--
    try:
        offs = cupy.asarray([0, 2, 3, 5, 6, 7], dtype=np.int32)
        idxs = cupy.asarray([3, 4, 0, 0, 1, 2, 3], dtype=np.int32)
        props = pylibcugraph.GraphProperties(is_symmetric=False)
        G = pylibcugraph.SGGraph(rh, props, offs, idxs,
                                 store_transposed=True, input_array_format="CSR")
        vertices, values = pylibcugraph.katz_centrality(
            rh, G, None, 0.01, 1.0, 1e-7, 500, False)
        values_h = values.get()
        k_ref = nx.katz_centrality(GA, alpha=0.01, beta=1.0, max_iter=500,
                                   tol=1e-7)
        kr = [k_ref[v] for v in range(len(values_h))]
        d = maxdiff(l2(values_h), l2(kr))
        record("plc.katz vs networkx", d < 1e-5, f"L2={d:.3e}")
    except Exception as e:  # noqa: BLE001
        record("plc.katz", False, f"EXCEPTION: {e}")

    # -- bfs（图 A，CSR，src=0）--
    try:
        offs = cupy.asarray([0, 2, 3, 4, 6, 7], dtype=np.int32)
        idxs = cupy.asarray([1, 2, 2, 3, 0, 4, 0], dtype=np.int32)
        props = pylibcugraph.GraphProperties(is_symmetric=False)
        G = pylibcugraph.SGGraph(rh, props, offs, idxs,
                                 store_transposed=False, input_array_format="CSR")
        srcs = cupy.asarray([0], dtype=np.int32)
        dist, pred, vertices = pylibcugraph.bfs(
            rh, G, srcs, False, -1, True, False)
        dist_h = [int(x) for x in dist.get()]
        pred_h = [int(x) for x in pred.get()]
        sp = nx.single_source_shortest_path_length(GA, 0)
        ref = [sp.get(v, -1) for v in range(len(dist_h))]
        d = maxdiff(dist_h, ref)
        pred_ok = True
        for v in range(len(pred_h)):
            p = int(pred_h[v])
            if dist_h[v] == 0:
                pred_ok &= (p == -1)
            else:
                pred_ok &= (0 <= p < len(dist_h)) and GA.has_edge(p, v) \
                    and dist_h[p] + 1 == dist_h[v]
        record("plc.bfs DIST vs networkx", d == 0, f"DIST={dist_h}")
        record("plc.bfs PRED 合法", bool(pred_ok))
        record("plc.bfs vs M3 基准", list(dist_h) == M3_BFS_DIST)
    except Exception as e:  # noqa: BLE001
        record("plc.bfs", False, f"EXCEPTION: {e}")

    # -- topological_sort（图 B，DAG，CSR）--
    try:
        offs = cupy.asarray([0, 2, 3, 4, 5, 5], dtype=np.int32)
        idxs = cupy.asarray([1, 2, 3, 3, 4], dtype=np.int32)
        props = pylibcugraph.GraphProperties(is_symmetric=False)
        G = pylibcugraph.SGGraph(rh, props, offs, idxs,
                                 store_transposed=False, input_array_format="CSR")
        levels = pylibcugraph.topological_sort(rh, G)
        lv = [int(x) for x in levels.get()]
        edge_ok = all(lv[u] < lv[v] for (u, v) in B_EDGES)
        record("plc.topological_sort 边约束", edge_ok, f"LEVEL={lv}")
        record("plc.topological_sort vs M3 基准", lv == M3_TOPO_LEVEL)
    except Exception as e:  # noqa: BLE001
        record("plc.topological_sort", False, f"EXCEPTION: {e}")

    # -- maximal_independent_set（图 C，对称，CSR）--
    try:
        offs = cupy.asarray([0, 2, 4, 7, 10, 12, 14], dtype=np.int32)
        idxs = cupy.asarray([1, 2, 0, 2, 0, 1, 3, 2, 4, 5, 3, 5, 3, 4],
                            dtype=np.int32)
        props = pylibcugraph.GraphProperties(is_symmetric=True)
        G = pylibcugraph.SGGraph(rh, props, offs, idxs,
                                 store_transposed=False, input_array_format="CSR")
        mis = pylibcugraph.maximal_independent_set(rh, G, seed=0)
        S = sorted(int(x) for x in mis.get())
        indep = all(not GC.has_edge(u, v) for u in S for v in S if u != v)
        maximal = all(any(GC.has_edge(w, v) for v in S)
                      for w in GC.nodes if w not in S)
        record("plc.mis 独立性", indep, f"MIS={S}")
        record("plc.mis 极大性", maximal)
        record("plc.mis vs M3 基准 {2,5}", S == [2, 5])
    except Exception as e:  # noqa: BLE001
        record("plc.mis", False, f"EXCEPTION: {e}")

    # ================= cugraph 高层 shim =================
    print("\n--- 通道 2：cugraph shim（from_edgelist cupy 通道）---")

    # -- pagerank --
    try:
        srcs, dsts = cupy_edges(A_EDGES)
        G = cugraph.from_edgelist(srcs, dsts, directed=True)
        vertices, scores = cugraph.pagerank(G, alpha=0.85, epsilon=1e-7,
                                            max_iterations=500)
        scores_h = scores.get()
        ref = [nx.pagerank(GA, alpha=0.85, max_iter=100, tol=1e-8)[v]
               for v in range(len(scores_h))]
        d = maxdiff(scores_h, ref)
        d_m3 = maxdiff(scores_h, M3_PAGERANK)
        record("cg.pagerank vs networkx", d < 1e-6, f"MAX_ABS={d:.3e}")
        record("cg.pagerank vs M3 基准", d_m3 < 1e-6, f"MAX_ABS={d_m3:.3e}")
    except Exception as e:  # noqa: BLE001
        record("cg.pagerank", False, f"EXCEPTION: {e}")

    # -- hits --
    try:
        srcs, dsts = cupy_edges(A_EDGES)
        G = cugraph.from_edgelist(srcs, dsts, directed=True)
        vertices, hubs, auths = cugraph.hits(G, max_iterations=500,
                                             epsilon=1e-7)
        hubs_h, auths_h = hubs.get(), auths.get()
        h_ref, a_ref = nx.hits(GA, max_iter=500, tol=1e-8)
        hr = [h_ref[v] for v in range(len(hubs_h))]
        ar = [a_ref[v] for v in range(len(auths_h))]
        dh = maxdiff(l2(hubs_h), l2(hr))
        da = maxdiff(l2(auths_h), l2(ar))
        record("cg.hits vs networkx", max(dh, da) < 1e-5,
               f"HUB={dh:.3e} AUTH={da:.3e} (L2)")
    except Exception as e:  # noqa: BLE001
        record("cg.hits", False, f"EXCEPTION: {e}")

    # -- katz --
    try:
        srcs, dsts = cupy_edges(A_EDGES)
        G = cugraph.from_edgelist(srcs, dsts, directed=True)
        vertices, values = cugraph.katz_centrality(
            G, alpha=0.01, beta=1.0, epsilon=1e-7, max_iterations=500)
        values_h = values.get()
        k_ref = nx.katz_centrality(GA, alpha=0.01, beta=1.0, max_iter=500,
                                   tol=1e-7)
        kr = [k_ref[v] for v in range(len(values_h))]
        d = maxdiff(l2(values_h), l2(kr))
        record("cg.katz vs networkx", d < 1e-5, f"L2={d:.3e}")
    except Exception as e:  # noqa: BLE001
        record("cg.katz", False, f"EXCEPTION: {e}")

    # -- bfs --
    try:
        srcs, dsts = cupy_edges(A_EDGES)
        G = cugraph.from_edgelist(srcs, dsts, directed=True)
        dist, pred, vertices = cugraph.bfs(G, source=0)
        dist_h = [int(x) for x in dist.get()]
        sp = nx.single_source_shortest_path_length(GA, 0)
        ref = [sp.get(v, -1) for v in range(len(dist_h))]
        d = maxdiff(dist_h, ref)
        record("cg.bfs DIST vs networkx", d == 0, f"DIST={dist_h}")
    except Exception as e:  # noqa: BLE001
        record("cg.bfs", False, f"EXCEPTION: {e}")

    # -- topological_sort --
    try:
        srcs, dsts = cupy_edges(B_EDGES)
        G = cugraph.from_edgelist(srcs, dsts, directed=True)
        levels = cugraph.topological_sort(G)
        lv = [int(x) for x in levels.get()]
        edge_ok = all(lv[u] < lv[v] for (u, v) in B_EDGES)
        record("cg.topological_sort 边约束", edge_ok, f"LEVEL={lv}")
    except Exception as e:  # noqa: BLE001
        record("cg.topological_sort", False, f"EXCEPTION: {e}")

    # -- maximal_independent_set（无向）--
    try:
        srcs, dsts = cupy_edges(C_EDGES)
        G = cugraph.from_edgelist(srcs, dsts, directed=False)
        mis = cugraph.maximal_independent_set(G, seed=0)
        S = sorted(int(x) for x in mis.get())
        indep = all(not GC.has_edge(u, v) for u in S for v in S if u != v)
        maximal = all(any(GC.has_edge(w, v) for v in S)
                      for w in GC.nodes if w not in S)
        record("cg.mis 独立性+极大性", indep and maximal, f"MIS={S}")
    except Exception as e:  # noqa: BLE001
        record("cg.mis", False, f"EXCEPTION: {e}")

    # ================= 加权路径实证（信息性）================
    print("\n--- 附加：加权 pagerank 实证（weighted 路径，信息性）---")
    try:
        srcs, dsts = cupy_edges(A_EDGES)
        weights = cupy.asarray([1.0, 2.0, 1.0, 1.0, 3.0, 1.0, 1.0],
                               dtype=np.float32)
        G = cugraph.from_edgelist(srcs, dsts, directed=True, weights=weights)
        vertices, scores = cugraph.pagerank(G, alpha=0.85, epsilon=1e-7,
                                            max_iterations=500)
        scores_h = scores.get()
        GW = GA.copy()
        for (u, v), w in zip(A_EDGES, weights.get()):
            GW[u][v]["weight"] = float(w)
        ref = [nx.pagerank(GW, alpha=0.85, weight="weight", max_iter=100,
                           tol=1e-8)[v] for v in range(len(scores_h))]
        d = maxdiff(scores_h, ref)
        record("weighted pagerank vs networkx（信息性）", d < 1e-5,
               f"MAX_ABS={d:.3e}" + ("" if d < 1e-5 else "  ← 超出容差：weighted 路径记为缺口"))
    except Exception as e:  # noqa: BLE001
        record("weighted pagerank", False, f"EXCEPTION: {e}（weighted 路径记为缺口）")

    # ================= 汇总 =================
    print("\n" + "=" * 74)
    n_pass = sum(1 for _, p, _ in RESULTS if p)
    n_fail = len(FAILURES)
    print(f"汇总：{n_pass} PASS / {n_fail} FAIL / {len(RESULTS)} total")
    if FAILURES:
        print("失败项：" + ", ".join(FAILURES))
    print("=" * 74)
    return n_fail


if __name__ == "__main__":
    sys.exit(main())
