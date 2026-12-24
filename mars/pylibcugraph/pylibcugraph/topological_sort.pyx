# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — topological sort levels.
#
# NOTE: upstream 26.12 has no pylibcugraph binding for topological_sort
# (the C++ entry point cugraph::topological_sort exists and is validated on
# Mars); this module adds the binding following pylibcugraph conventions.

# cython: language_level = 3

import cupy
import numpy

from libc.stdint cimport uintptr_t

from pylibcugraph._capi cimport (
    cugraph_mars_topological_sort,
    cugraph_mars_free,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import check_mars_error, cai_data_ptr
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graphs cimport _GPUGraph


def topological_sort(ResourceHandle resource_handle,
                     _GPUGraph graph,
                     bint do_expensive_check=False):
    """
    Compute a topological sorting of the vertices of a directed acyclic
    graph (DAG).

    For each vertex the returned level satisfies ``level[u] < level[v]``
    for every edge (u, v); disconnected vertices are assigned level 0.

    Mars subset notes
    -----------------
    * The graph must be CSR (``store_transposed=False``) and acyclic; a
      cyclic input raises a backend exception.
    * Upstream 26.12 exposes no Python binding for this algorithm; this
      module is an added binding (Mars subset).

    Parameters
    ----------
    resource_handle : ResourceHandle
        Handle to the underlying device resources.
    graph : SGGraph
        The input DAG (CSR orientation).
    do_expensive_check : bool (default False)
        Accepted for contract compatibility.

    Returns
    -------
    levels : cupy int32 device array
        Topological level per vertex (size = number_of_vertices).

    Examples
    --------
    >>> import cupy, numpy, pylibcugraph
    >>> offsets = cupy.asarray([0, 2, 3, 4, 5, 5], dtype=numpy.int32)
    >>> indices = cupy.asarray([1, 2, 3, 3, 4], dtype=numpy.int32)
    >>> rh = pylibcugraph.ResourceHandle()
    >>> props = pylibcugraph.GraphProperties()
    >>> G = pylibcugraph.SGGraph(rh, props, offsets, indices,
    ...                          input_array_format="CSR")
    >>> levels = pylibcugraph.topological_sort(rh, G)
    """
    cdef int nv = graph.number_of_vertices
    cdef object cupy_levels = cupy.zeros(nv, dtype=numpy.int32)
    cdef uintptr_t out_addr = cai_data_ptr(cupy_levels)
    cdef int* out_ptr = <int*>out_addr

    cdef int out_size = 0
    cdef char* error_msg = NULL

    error_code = cugraph_mars_topological_sort(
        resource_handle.c_handle_ptr,
        graph.c_graph_ptr,
        out_ptr, nv, &out_size,
        &error_msg)
    if error_code != 0 and error_msg != NULL:
        cugraph_mars_free(error_msg)
    check_mars_error(error_code, "topological_sort", cugraph_mars_last_error)

    if out_size != nv:
        # Truncate/expand defensively (backend writes one level per vertex).
        return cupy_levels[:out_size]
    return cupy_levels
