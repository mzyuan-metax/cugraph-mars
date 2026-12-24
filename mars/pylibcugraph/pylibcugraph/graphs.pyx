# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — graph objects (mirrors the upstream
# pylibcugraph/graphs.pyx SGGraph contract for the supported subset).
#
# Supported in the Mars subset:
#   * input_array_format="CSR" — direct offsets + indices device arrays
#     (the M3-validated construction path; store_transposed selects the
#     CSC/CSR graph-view orientation).
#   * weight_array — optional float32 per-edge weights (single partition).
#   * store_transposed / is_symmetric semantics identical to upstream.
#
# Unsupported (raise NotImplementedError; see mars/reports/api-coverage.md):
#   * input_array_format="COO" (edge-list conversion machinery),
#     renumber=True, symmetrize=True, drop_self_loops/drop_multi_edges,
#     edge_id/edge_type/time arrays, vertices_array, MGGraph.

# cython: language_level = 3

import numpy
import cupy

from libc.stdint cimport uintptr_t

from pylibcugraph._capi cimport (
    cugraph_mars_graph_t,
    cugraph_mars_graph_create,
    cugraph_mars_graph_destroy,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import (
    cai_data_ptr,
    assert_int32_array,
    assert_float32_array,
)
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graph_properties import GraphProperties


cdef class _GPUGraph:
    """Base class for graph objects (native graph-view pointer owner)."""

    def __dealloc__(self):
        if self.c_graph_ptr != NULL:
            cugraph_mars_graph_destroy(self.c_graph_ptr)
            self.c_graph_ptr = NULL


cdef class SGGraph(_GPUGraph):
    """
    RAII-style graph class for single-GPU APIs.

    The Mars subset constructs the graph view directly from CSR/CSC
    offsets + indices device arrays (the "CSR" input format). Vertices are
    assumed dense in [0, number_of_vertices).

    Parameters
    ----------
    resource_handle : ResourceHandle
        Handle to the underlying device resources.
    graph_properties : GraphProperties
        Intended graph properties (is_symmetric; is_multigraph must be False).
    src_or_offset_array : cupy int32 device array
        CSR/CSC offsets array (size = number_of_vertices + 1).
    dst_or_index_array : cupy int32 device array
        Neighbor indices array (size = number_of_edges).
    weight_array : cupy float32 device array, optional
        Per-edge weights (aligned with the indices array). None = unweighted.
    store_transposed : bool (default False)
        True = CSC in-neighborhood storage (required by pagerank/hits/
        katz_centrality); False = CSR out-neighborhood storage (required by
        bfs/topological_sort/maximal_independent_set).
    renumber : bool (default False)
        Unsupported in the Mars subset (must be False).
    do_expensive_check : bool (default False)
        Accepted for contract compatibility; the view-level cheap checks run
        regardless.
    input_array_format : str (default "COO")
        "CSR" = direct offsets/indices input (supported). "COO" (edge-list)
        is unsupported in the Mars subset.
    All remaining upstream parameters (edge_id_array, edge_type_array,
    edge_start_time_array, edge_end_time_array, vertices_array,
    drop_self_loops, drop_multi_edges, symmetrize) are accepted for
    signature compatibility and must be None/False (unsupported otherwise).

    Examples
    --------
    >>> import cupy, numpy, pylibcugraph
    >>> offsets = cupy.asarray([0, 2, 3, 5, 6, 7], dtype=numpy.int32)
    >>> indices = cupy.asarray([3, 4, 0, 0, 1, 2, 3], dtype=numpy.int32)
    >>> rh = pylibcugraph.ResourceHandle()
    >>> props = pylibcugraph.GraphProperties(is_symmetric=False)
    >>> G = pylibcugraph.SGGraph(rh, props, offsets, indices,
    ...                          store_transposed=True,
    ...                          input_array_format="CSR")
    """

    def __cinit__(self,
                  ResourceHandle resource_handle,
                  graph_properties,
                  src_or_offset_array,
                  dst_or_index_array,
                  weight_array=None,
                  store_transposed=False,
                  renumber=False,
                  do_expensive_check=False,
                  edge_id_array=None,
                  edge_type_array=None,
                  edge_start_time_array=None,
                  edge_end_time_array=None,
                  input_array_format="COO",
                  vertices_array=None,
                  drop_self_loops=False,
                  drop_multi_edges=False,
                  symmetrize=False):
        # ---- unsupported-parameter gates (honest, fail fast) ----
        if renumber:
            raise NotImplementedError(
                "renumber=True is unsupported in the Mars HTHPCC cugraph "
                "subset (vertex renumbering machinery is outside the "
                "validated subset); supply dense vertex ids in [0, N) and "
                "use renumber=False.")
        if symmetrize:
            raise NotImplementedError(
                "symmetrize=True is unsupported in the Mars HTHPCC cugraph "
                "subset; pre-symmetrize the edge data and set "
                "GraphProperties(is_symmetric=True).")
        if drop_self_loops or drop_multi_edges:
            raise NotImplementedError(
                "drop_self_loops/drop_multi_edges are unsupported in the "
                "Mars HTHPCC cugraph subset; preprocess the edge data.")
        if (edge_id_array is not None or edge_type_array is not None or
                edge_start_time_array is not None or
                edge_end_time_array is not None or vertices_array is not None):
            raise NotImplementedError(
                "edge_id/edge_type/edge_time/vertices arrays are unsupported "
                "in the Mars HTHPCC cugraph subset.")
        if input_array_format != "CSR":
            raise NotImplementedError(
                f"input_array_format={input_array_format!r} is unsupported "
                "in the Mars HTHPCC cugraph subset; only 'CSR' (direct "
                "offsets/indices input) is supported. For edge-list data, "
                "convert to CSR with cupy (lexsort + searchsorted) or use "
                "cugraph.from_edgelist (high-level shim).")
        if not isinstance(graph_properties, GraphProperties):
            raise TypeError(
                "graph_properties must be a pylibcugraph.GraphProperties")

        # ---- array validation (dtype + shape) ----
        assert_int32_array(src_or_offset_array, "src_or_offset_array")
        assert_int32_array(dst_or_index_array, "dst_or_index_array")
        assert_float32_array(weight_array, "weight_array", allow_none=True)

        cdef int n_offsets = src_or_offset_array.shape[0]
        cdef int n_indices = dst_or_index_array.shape[0]
        if n_offsets < 2:
            raise ValueError(
                "offsets array must have at least 2 entries "
                "(number_of_vertices + 1)")
        self.number_of_vertices = n_offsets - 1
        self.number_of_edges = n_indices
        self.store_transposed = bool(store_transposed)

        if weight_array is not None and weight_array.shape[0] != n_indices:
            raise ValueError(
                "weight_array size must match the indices array size "
                f"({weight_array.shape[0]} != {n_indices})")

        # ---- native graph-view construction (cheap size checks run here) ----
        cdef uintptr_t offsets_addr = cai_data_ptr(src_or_offset_array)
        cdef uintptr_t indices_addr = cai_data_ptr(dst_or_index_array)
        cdef uintptr_t weights_addr = 0
        cdef const void* offsets_ptr = <void*>offsets_addr
        cdef const void* indices_ptr = <void*>indices_addr
        cdef const void* weights_ptr = NULL
        if weight_array is not None:
            weights_addr = cai_data_ptr(weight_array)
            weights_ptr = <void*>weights_addr

        self.c_graph_ptr = cugraph_mars_graph_create(
            offsets_ptr, indices_ptr,
            self.number_of_vertices, self.number_of_edges,
            <int>self.store_transposed,
            <int>graph_properties.is_symmetric,
            weights_ptr)
        if self.c_graph_ptr == NULL:
            err = cugraph_mars_last_error()
            raise ValueError(
                "Failed to create the graph: " +
                err.decode("utf-8", errors="replace"))

        # keep references so the device buffers outlive the graph view
        self._offsets_ref = src_or_offset_array
        self._indices_ref = dst_or_index_array
        self._weights_ref = weight_array

    def __repr__(self):
        return (f"SGGraph(number_of_vertices={self.number_of_vertices}, "
                f"number_of_edges={self.number_of_edges}, "
                f"store_transposed={self.store_transposed})")
