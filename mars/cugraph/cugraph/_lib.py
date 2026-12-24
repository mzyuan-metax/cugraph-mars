# SPDX-License-Identifier: Apache-2.0
#
# cugraph — Mars HTHPCC high-level API shim (cupy channel subset).
#
# Upstream cugraph (rapidsai/cugraph 26.12.00) carries graph data in
# cudf.DataFrame objects; the cudf carrier is outside the Mars subset
# (cudf-mars not started). This shim preserves the `import cugraph`
# namespace and the high-level algorithm ergonomics over the cupy
# device-array channel, routing to the pylibcugraph Mars subset.
#
# Documented deviations from upstream (see COVERAGE.md / AGENTS.md):
#   * Graph construction: cugraph.from_edgelist(srcs, dsts, ...) with cupy
#     int32 device arrays (upstream: cugraph.read_edgelist -> cudf, or
#     cugraph.Graph from a cudf table). Edge-list -> CSR/CSC conversion is
#     done here with cupy primitives (lexsort/searchsorted).
#   * Algorithm results: cupy device arrays (upstream: cudf.DataFrame with
#     'vertex'/'<algo>' columns).
#   * Supported algorithms: pagerank / hits / katz_centrality / bfs /
#     topological_sort / maximal_independent_set (the Mars-validated set).

import cupy
import numpy

import pylibcugraph

__all__ = [
    "Graph",
    "from_edgelist",
    "pagerank",
    "hits",
    "katz_centrality",
    "bfs",
    "topological_sort",
    "maximal_independent_set",
]

# ---------------------------------------------------------------------------
# device resource handle (module-level lazy singleton)
# ---------------------------------------------------------------------------

_HANDLE = None


def _get_handle():
    global _HANDLE
    if _HANDLE is None:
        _HANDLE = pylibcugraph.ResourceHandle()
    return _HANDLE


# ---------------------------------------------------------------------------
# graph object
# ---------------------------------------------------------------------------

class Graph:
    """
    A directed or undirected graph held as cupy device arrays.

    Construct via :func:`cugraph.from_edgelist` (edge-list input) or
    directly:

    Parameters
    ----------
    srcs, dsts : cupy int32 device arrays
        Edge endpoints (parallel arrays; one entry per edge).
    directed : bool (default True)
        False for undirected graphs (edges are stored in both directions
        and the graph is flagged symmetric).
    weights : cupy float32 device array, optional
        Per-edge weights (parallel to srcs/dsts).
    num_vertices : int, optional
        Vertex count (default: max vertex id + 1). Vertices are dense in
        [0, num_vertices).
    """

    def __init__(self, srcs, dsts, directed=True, weights=None,
                 num_vertices=None):
        for name, arr in (("srcs", srcs), ("dsts", dsts)):
            if not hasattr(arr, "__cuda_array_interface__"):
                raise TypeError(
                    f"{name} must be a cupy int32 device array")
            if arr.dtype != numpy.int32:
                raise TypeError(f"{name} must have dtype int32, got {arr.dtype}")
        if weights is not None:
            if not hasattr(weights, "__cuda_array_interface__"):
                raise TypeError("weights must be a cupy float32 device array")
            if weights.dtype != numpy.float32:
                raise TypeError(
                    f"weights must have dtype float32, got {weights.dtype}")
            if weights.shape[0] != srcs.shape[0]:
                raise ValueError(
                    "weights size must match the edge count "
                    f"({weights.shape[0]} != {srcs.shape[0]})")

        if num_vertices is None:
            num_vertices = int(max(int(srcs.max()) if srcs.shape[0] else -1,
                                   int(dsts.max()) if dsts.shape[0] else -1)) + 1
        num_vertices = int(num_vertices)
        if num_vertices <= 0:
            raise ValueError("num_vertices must be positive")
        if srcs.shape[0] and (int(srcs.max()) >= num_vertices or
                              int(dsts.max()) >= num_vertices):
            raise ValueError(
                "vertex ids must be dense in [0, num_vertices); pass "
                "num_vertices explicitly or renumber the edge list")

        self.srcs = srcs
        self.dsts = dsts
        self.weights = weights
        self.directed = bool(directed)
        self.num_vertices = num_vertices

        # oriented graph-view caches (built on demand)
        self._csc = None   # SGGraph for pagerank/hits/katz (CSC)
        self._csr = None   # SGGraph for bfs/topo/MIS (CSR)

    def __repr__(self):
        return (f"Graph(num_vertices={self.num_vertices}, "
                f"number_of_edges={self.srcs.shape[0]}, "
                f"directed={self.directed}, "
                f"weights={'yes' if self.weights is not None else 'no'})")

    # -- internal oriented-view builders ----------------------------------

    def _props(self, symmetric):
        return pylibcugraph.GraphProperties(is_symmetric=symmetric)

    def _build_csc(self):
        """CSC in-neighborhood view (pagerank/hits/katz orientation)."""
        if self._csc is None:
            nv = self.num_vertices
            if self.directed:
                srcs, dsts, weights = self.srcs, self.dsts, self.weights
            else:
                # undirected: store both directions
                srcs = cupy.concatenate([self.srcs, self.dsts])
                dsts = cupy.concatenate([self.dsts, self.srcs])
                weights = (cupy.concatenate([self.weights, self.weights])
                           if self.weights is not None else None)
            # sort by destination (primary), source (secondary)
            # cupy.lexsort contract: (k, N) array, LAST row = primary key
            order = cupy.lexsort(cupy.stack([srcs, dsts]))
            s_dsts, s_srcs = dsts[order], srcs[order]
            if weights is not None:
                weights = weights[order]
            offsets = cupy.searchsorted(s_dsts, cupy.arange(nv + 1,
                                                             dtype=numpy.int32))
            self._csc = pylibcugraph.SGGraph(
                _get_handle(), self._props(not self.directed),
                offsets.astype(numpy.int32), s_srcs.astype(numpy.int32),
                weight_array=weights, store_transposed=True,
                input_array_format="CSR")
        return self._csc

    def _build_csr(self):
        """CSR out-neighborhood view (bfs/topological_sort/MIS orientation)."""
        if self._csr is None:
            nv = self.num_vertices
            if self.directed:
                srcs, dsts, weights = self.srcs, self.dsts, self.weights
            else:
                srcs = cupy.concatenate([self.srcs, self.dsts])
                dsts = cupy.concatenate([self.dsts, self.srcs])
                weights = (cupy.concatenate([self.weights, self.weights])
                           if self.weights is not None else None)
            # cupy.lexsort contract: (k, N) array, LAST row = primary key
            order = cupy.lexsort(cupy.stack([dsts, srcs]))
            s_srcs, s_dsts = srcs[order], dsts[order]
            if weights is not None:
                weights = weights[order]
            offsets = cupy.searchsorted(s_srcs, cupy.arange(nv + 1,
                                                             dtype=numpy.int32))
            self._csr = pylibcugraph.SGGraph(
                _get_handle(), self._props(not self.directed),
                offsets.astype(numpy.int32), s_dsts.astype(numpy.int32),
                weight_array=weights, store_transposed=False,
                input_array_format="CSR")
        return self._csr


def from_edgelist(srcs, dsts, directed=True, weights=None, num_vertices=None):
    """
    Build a :class:`Graph` from edge-list cupy device arrays.

    Parameters
    ----------
    srcs, dsts : cupy int32 device arrays
        Edge endpoints (parallel arrays).
    directed : bool (default True)
        False for undirected graphs.
    weights : cupy float32 device array, optional
        Per-edge weights.
    num_vertices : int, optional
        Vertex count (default: max vertex id + 1).

    Returns
    -------
    Graph
    """
    return Graph(srcs, dsts, directed=directed, weights=weights,
                 num_vertices=num_vertices)


def _check_graph(G):
    if not isinstance(G, Graph):
        raise TypeError(
            "G must be a cugraph.Graph (build with cugraph.from_edgelist)")


# ---------------------------------------------------------------------------
# algorithms (Mars-validated set)
# ---------------------------------------------------------------------------

def pagerank(G, alpha=0.85, epsilon=1e-7, max_iterations=500):
    """
    Compute PageRank scores for all vertices.

    Parameters
    ----------
    G : Graph
    alpha : float (default 0.85)
        Damping factor.
    epsilon : float (default 1e-7)
        Convergence tolerance.
    max_iterations : int (default 500)
        Maximum power iterations.

    Returns
    -------
    (vertices, pagerank) : tuple of cupy device arrays
        ``pagerank`` is float32[num_vertices] summing to ~1.0.

    Raises
    ------
    pylibcugraph.exceptions.FailedToConvergeError
        If the solver does not converge within max_iterations.
    """
    _check_graph(G)
    return pylibcugraph.pagerank(
        _get_handle(), G._build_csc(),
        None, None, None, None,
        float(alpha), float(epsilon), int(max_iterations), False)


def hits(G, max_iterations=500, epsilon=1e-7, normalized=True):
    """
    Compute HITS hub and authority scores for all vertices.

    Returns
    -------
    (vertices, hubs, authorities) : tuple of cupy device arrays
    """
    _check_graph(G)
    return pylibcugraph.hits(
        _get_handle(), G._build_csc(),
        float(epsilon), int(max_iterations),
        None, None, bool(normalized), False)


def katz_centrality(G, alpha=0.01, beta=1.0, epsilon=1e-7,
                    max_iterations=500, normalized=True):
    """
    Compute Katz centrality for all vertices.

    Note: ``alpha`` must be smaller than the inverse of the largest
    eigenvalue of the adjacency matrix for convergence.

    Returns
    -------
    (vertices, katz) : tuple of cupy device arrays
    """
    _check_graph(G)
    return pylibcugraph.katz_centrality(
        _get_handle(), G._build_csc(),
        None,
        float(alpha), float(beta), float(epsilon), int(max_iterations),
        False, bool(normalized))


def bfs(G, source, direction_optimizing=False, depth_limit=-1):
    """
    Breadth-first search from ``source``.

    Returns
    -------
    (distances, predecessors, vertices) : tuple of cupy int32 arrays
        ``distances[v]`` = -1 for unreachable v.
    """
    _check_graph(G)
    src = cupy.asarray([source], dtype=numpy.int32)
    return pylibcugraph.bfs(
        _get_handle(), G._build_csr(),
        src, bool(direction_optimizing), int(depth_limit),
        True, False)


def topological_sort(G):
    """
    Topological levels of a DAG (level[u] < level[v] for every edge).

    Returns
    -------
    levels : cupy int32 device array (size = num_vertices)
    """
    _check_graph(G)
    return pylibcugraph.topological_sort(_get_handle(), G._build_csr(), False)


def maximal_independent_set(G, seed=0):
    """
    Maximal independent set of the graph vertices (randomized; deterministic
    for a given seed).

    Returns
    -------
    vertices : cupy int32 device array (variable size)
    """
    _check_graph(G)
    return pylibcugraph.maximal_independent_set(
        _get_handle(), G._build_csr(), seed)
