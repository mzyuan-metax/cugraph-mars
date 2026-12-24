# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — maximal independent set.
#
# NOTE: upstream 26.12 has no pylibcugraph binding for maximal_independent_set
# (the C++ entry point cugraph::maximal_independent_set exists and is
# validated on Mars); this module adds the binding following pylibcugraph
# conventions.

# cython: language_level = 3

import cupy
import numpy

from libc.stdint cimport uintptr_t

from pylibcugraph._capi cimport (
    cugraph_mars_maximal_independent_set,
    cugraph_mars_free,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import check_mars_error, cai_data_ptr
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graphs cimport _GPUGraph


def maximal_independent_set(ResourceHandle resource_handle,
                            _GPUGraph graph,
                            seed=0):
    """
    Compute a maximal independent set (MIS) of the graph vertices.

    A subset S of vertices is an independent set if no two vertices in S
    are adjacent; it is maximal if no vertex can be added to it while
    preserving independence. The backend algorithm is randomized (greedy
    moves); the result is deterministic for a given ``seed``.

    Mars subset notes
    -----------------
    * The graph must be CSR (``store_transposed=False``). For undirected
      semantics construct the graph symmetric (both edge directions stored
      and ``GraphProperties(is_symmetric=True)``).
    * Upstream 26.12 exposes no Python binding for this algorithm; this
      module is an added binding (Mars subset).

    Parameters
    ----------
    resource_handle : ResourceHandle
        Handle to the underlying device resources.
    graph : SGGraph
        The input graph (CSR orientation).
    seed : int (default 0)
        RNG seed for the randomized algorithm (deterministic per seed).

    Returns
    -------
    vertices : cupy int32 device array
        Vertex identifiers in the maximal independent set (variable size
        <= number_of_vertices).

    Examples
    --------
    >>> import cupy, numpy, pylibcugraph
    >>> offsets = cupy.asarray([0, 2, 4, 7, 10, 12, 14], dtype=numpy.int32)
    >>> indices = cupy.asarray([1, 2, 0, 2, 0, 1, 3, 2, 4, 5, 3, 5, 3, 4],
    ...                        dtype=numpy.int32)
    >>> rh = pylibcugraph.ResourceHandle()
    >>> props = pylibcugraph.GraphProperties(is_symmetric=True)
    >>> G = pylibcugraph.SGGraph(rh, props, offsets, indices,
    ...                          input_array_format="CSR")
    >>> mis = pylibcugraph.maximal_independent_set(rh, G)
    """
    cdef int nv = graph.number_of_vertices
    cdef object cupy_vertices = cupy.zeros(nv, dtype=numpy.int32)
    cdef uintptr_t out_addr = cai_data_ptr(cupy_vertices)
    cdef int* out_ptr = <int*>out_addr

    cdef int out_size = 0
    cdef char* error_msg = NULL

    error_code = cugraph_mars_maximal_independent_set(
        resource_handle.c_handle_ptr,
        graph.c_graph_ptr,
        out_ptr, nv, &out_size,
        <unsigned long long>(seed if seed is not None else 0),
        &error_msg)
    if error_code != 0 and error_msg != NULL:
        cugraph_mars_free(error_msg)
    check_mars_error(error_code, "maximal_independent_set",
                     cugraph_mars_last_error)

    return cupy_vertices[:out_size]
