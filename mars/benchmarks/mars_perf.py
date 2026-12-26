#!/usr/bin/env python3
"""cugraph-mars perf baseline (graph algorithm latency on Mars GPU)."""
import statistics
import time

import cupy as cp
import numpy as np
import cugraph as cg

V, E = 20000, 200000
rng = np.random.default_rng(42)
src = rng.integers(0, V, E)
dst = rng.integers(0, V, E)
G = cg.from_edgelist(cp.asarray(src, dtype=cp.int32), cp.asarray(dst, dtype=cp.int32))
print(f"graph: V={V} E={E}")

def med(fn, iters=3):
    fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

t_pr = med(lambda: cg.pagerank(G, max_iterations=50, epsilon=1e-4))
t_hits = med(lambda: cg.hits(G, max_iterations=50, epsilon=1e-4))
t_bfs = med(lambda: cg.bfs(G, 0, depth_limit=10))
print(f"pagerank_ms={t_pr:.1f} hits_ms={t_hits:.1f} bfs_ms={t_bfs:.1f}")
print("CUGRAPH_PERF_OK")
