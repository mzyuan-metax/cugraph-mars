# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — HITS (mirrors the upstream
# pylibcugraph/hits.pyx contract; cupy device-array channel).

# cython: language_level = 3

import cupy
import numpy

from libc.stdint cimport uintptr_t

from pylibcugraph._capi cimport (
    cugraph_mars_hits,
    cugraph_mars_free,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import check_mars_error, cai_data_ptr, make_vertex_array
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graphs cimport _GPUGraph


def hits(ResourceHandle resource_handle,
         _GPUGraph graph,
         double tol,
         size_t max_iter,
         initial_hubs_guess_vertices,
         initial_hubs_guess_values,
         bint normalized,
         bint do_expensive_check):
    """
    Compute HITS hubs and authorities values for each vertex.

    The HITS algorithm computes two numbers for a node: authorities (node
    value based on incoming links) and hubs (node value based on outgoing
    links).

    Mars subset notes
    -----------------
    * The graph must be CSC (``store_transposed=True``).
    * ``initial_hubs_guess_*`` is unsupported (pass None); the hubs/
      authorities outputs are computed from the uniform initial guess.

    Parameters
    ----------
    resource_handle : ResourceHandle
        Handle to the underlying device resources.
    graph : SGGraph
        The input graph (CSC orientation).
    tol : double
        Convergence tolerance (epsilon).
    max_iter : size_t
        Maximum number of iterations.
    initial_hubs_guess_vertices, initial_hubs_guess_values : None
        Unsupported in the Mars subset (must be None).
    normalized : bool
        Whether to normalize the hub/authority vectors.
    do_expensive_check : bool
        Accepted for contract compatibility.

    Returns
    -------
    (vertices, hubs, authorities) : tuple of cupy device arrays
        ``hubs``/``authorities`` are float32[num_vertices]; ``vertices``
        is int32 (dense ids [0, N)).
    """
    if (initial_hubs_guess_vertices is not None or
            initial_hubs_guess_values is not None):
        raise NotImplementedError(
            "initial_hubs_guess_* are unsupported in the Mars HTHPCC "
            "cugraph subset (pass None).")

    cdef int nv = graph.number_of_vertices
    cdef object cupy_hubs = cupy.zeros(nv, dtype=numpy.float32)
    cdef object cupy_authorities = cupy.zeros(nv, dtype=numpy.float32)
    cdef uintptr_t hubs_addr = cai_data_ptr(cupy_hubs)
    cdef uintptr_t auth_addr = cai_data_ptr(cupy_authorities)
    cdef float* hubs_ptr = <float*>hubs_addr
    cdef float* auth_ptr = <float*>auth_addr

    cdef float norm = 0.0
    cdef unsigned long long iterations = 0
    cdef char* error_msg = NULL

    error_code = cugraph_mars_hits(
        resource_handle.c_handle_ptr,
        graph.c_graph_ptr,
        hubs_ptr, auth_ptr,
        tol, <unsigned long long>max_iter,
        0,  # has_initial_hubs_guess (unsupported path)
        <int>normalized,
        &norm, &iterations,
        &error_msg)
    if error_code != 0 and error_msg != NULL:
        cugraph_mars_free(error_msg)
    check_mars_error(error_code, "hits", cugraph_mars_last_error)

    cdef object cupy_vertices = make_vertex_array(nv)
    return (cupy_vertices, cupy_hubs, cupy_authorities)
