# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — breadth-first search (mirrors the upstream
# pylibcugraph/bfs.pyx contract; cupy device-array channel).

# cython: language_level = 3

import cupy
import numpy

from libc.stdint cimport uintptr_t, int32_t

from pylibcugraph._capi cimport (
    cugraph_mars_bfs,
    cugraph_mars_free,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import (
    check_mars_error,
    cai_data_ptr,
    assert_int32_array,
    make_vertex_array,
)
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graphs cimport _GPUGraph


def bfs(ResourceHandle handle, _GPUGraph graph,
        sources, bint direction_optimizing, int32_t depth_limit,
        bint compute_predecessors, bint do_expensive_check):
    """
    Performs a breadth-first search starting from the provided sources.

    Mars subset notes
    -----------------
    * The graph must be CSR (``store_transposed=False``).
    * ``sources`` must be a cupy int32 device array of source vertex ids.
    * ``compute_predecessors`` is accepted for contract compatibility;
      predecessors are always computed (the backend kernel computes both
      outputs in a single pass).
    * ``depth_limit`` < 0 means no limit.

    Parameters
    ----------
    handle : ResourceHandle
        The resource handle managing device resources.
    graph : SGGraph
        The graph to operate on (CSR orientation).
    sources : cupy int32 device array
        Source vertex identifiers.
    direction_optimizing : bool
        Optimize traversal direction (forward/backward).
    depth_limit : int32
        Maximum search depth (< 0 = no limit).
    compute_predecessors : bool
        Accepted for contract compatibility (predecessors always computed).
    do_expensive_check : bool
        Accepted for contract compatibility.

    Returns
    -------
    (distances, predecessors, vertices) : tuple of cupy int32 device arrays
        ``distances[v]`` = shortest-path distance from the sources to v
        (-1 if unreachable); ``predecessors[v]`` = a predecessor of v on a
        shortest path (-1 if v is a source or unreachable); ``vertices``
        = dense vertex ids [0, N).
    """
    assert_int32_array(sources, "sources")

    cdef int nv = graph.number_of_vertices
    cdef object cupy_distances = cupy.zeros(nv, dtype=numpy.int32)
    cdef object cupy_predecessors = cupy.zeros(nv, dtype=numpy.int32)
    cdef uintptr_t dist_addr = cai_data_ptr(cupy_distances)
    cdef uintptr_t pred_addr = cai_data_ptr(cupy_predecessors)
    cdef uintptr_t src_addr = cai_data_ptr(sources)
    cdef int* dist_ptr = <int*>dist_addr
    cdef int* pred_ptr = <int*>pred_addr
    cdef const int* src_ptr = <const int*>src_addr
    cdef unsigned long long n_sources = sources.shape[0]

    cdef char* error_msg = NULL

    error_code = cugraph_mars_bfs(
        handle.c_handle_ptr,
        graph.c_graph_ptr,
        dist_ptr, pred_ptr,
        src_ptr, n_sources,
        <int>direction_optimizing,
        depth_limit,
        &error_msg)
    if error_code != 0 and error_msg != NULL:
        cugraph_mars_free(error_msg)
    check_mars_error(error_code, "bfs", cugraph_mars_last_error)

    cdef object cupy_vertices = make_vertex_array(nv)
    return (cupy_distances, cupy_predecessors, cupy_vertices)
