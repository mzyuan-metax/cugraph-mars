# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — Katz centrality (mirrors the upstream
# pylibcugraph/katz_centrality.pyx contract; cupy device-array channel).

# cython: language_level = 3

import cupy
import numpy

from libc.stdint cimport uintptr_t

from pylibcugraph._capi cimport (
    cugraph_mars_katz,
    cugraph_mars_free,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import check_mars_error, cai_data_ptr, make_vertex_array
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graphs cimport _GPUGraph


def katz_centrality(ResourceHandle resource_handle,
                    _GPUGraph graph,
                    betas,
                    double alpha,
                    double beta,
                    double epsilon,
                    size_t max_iterations,
                    bint do_expensive_check,
                    bint normalize=True):
    """
    Compute the Katz centrality for the nodes of the graph (relaxed Katz
    with O(n+m) complexity per iteration).

    Mars subset notes
    -----------------
    * The graph must be CSC (``store_transposed=True``).
    * ``betas`` (per-vertex beta values) is unsupported (pass None; the
      uniform ``beta`` argument is used).
    * ``normalize`` defaults to True (matches the upstream default
      behavior and the M3-validated configuration).

    Parameters
    ----------
    resource_handle : ResourceHandle
        Handle to the underlying device resources.
    graph : SGGraph
        The input graph (CSC orientation).
    betas : None
        Unsupported in the Mars subset (must be None).
    alpha : double
        Attenuation factor (must be less than 1 / largest eigenvalue of
        the adjacency matrix).
    beta : double
        Constant added at each iteration.
    epsilon : double
        Convergence tolerance.
    max_iterations : size_t
        Maximum number of iterations.
    do_expensive_check : bool
        Accepted for contract compatibility.
    normalize : bool (default True)
        Whether to normalize the output.

    Returns
    -------
    (vertices, values) : tuple of cupy device arrays
        ``values`` is float32[num_vertices]; ``vertices`` is int32.
    """
    if betas is not None:
        raise NotImplementedError(
            "betas (per-vertex beta values) are unsupported in the Mars "
            "HTHPCC cugraph subset (pass None; the uniform beta argument "
            "is used).")

    cdef int nv = graph.number_of_vertices
    cdef object cupy_values = cupy.zeros(nv, dtype=numpy.float32)
    cdef uintptr_t out_addr = cai_data_ptr(cupy_values)
    cdef float* out_ptr = <float*>out_addr

    cdef char* error_msg = NULL

    error_code = cugraph_mars_katz(
        resource_handle.c_handle_ptr,
        graph.c_graph_ptr,
        out_ptr,
        alpha, beta, epsilon, <unsigned long long>max_iterations,
        0,  # has_initial_guess (unsupported path)
        <int>normalize,
        &error_msg)
    if error_code != 0 and error_msg != NULL:
        cugraph_mars_free(error_msg)
    check_mars_error(error_code, "katz_centrality", cugraph_mars_last_error)

    cdef object cupy_vertices = make_vertex_array(nv)
    return (cupy_vertices, cupy_values)
