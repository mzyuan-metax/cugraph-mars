# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — pagerank (mirrors the upstream
# pylibcugraph/pagerank.pyx contract; cupy device-array channel).

# cython: language_level = 3

import cupy
import numpy

from libc.stdint cimport uintptr_t

from pylibcugraph._capi cimport (
    cugraph_mars_pagerank,
    cugraph_mars_free,
    cugraph_mars_last_error,
)
from pylibcugraph.utils import check_mars_error, cai_data_ptr, make_vertex_array
from pylibcugraph.resource_handle cimport ResourceHandle
from pylibcugraph.graphs cimport _GPUGraph
from pylibcugraph.exceptions import FailedToConvergeError


def pagerank(ResourceHandle resource_handle,
             _GPUGraph graph,
             precomputed_vertex_out_weight_vertices,
             precomputed_vertex_out_weight_sums,
             initial_guess_vertices,
             initial_guess_values,
             double alpha,
             double epsilon,
             size_t max_iterations,
             bint do_expensive_check,
             fail_on_nonconvergence=True):
    """
    Find the PageRank score for every vertex in a graph by computing an
    approximation of the PageRank eigenvector using the power method.

    Mars subset notes
    -----------------
    * The graph must be CSC (``store_transposed=True``) — the orientation
      validated for pagerank on Mars (no internal transposition support).
    * ``precomputed_vertex_out_weight_*`` / ``initial_guess_*`` are
      unsupported (pass None); a non-None value raises NotImplementedError.
    * Edge weights: pass ``weight_array`` when constructing the graph.

    Parameters
    ----------
    resource_handle : ResourceHandle
        Handle to the underlying device resources.
    graph : SGGraph
        The input graph (CSC orientation).
    precomputed_vertex_out_weight_vertices,
    precomputed_vertex_out_weight_sums,
    initial_guess_vertices,
    initial_guess_values : None
        Unsupported in the Mars subset (must be None).
    alpha : double
        Damping factor (standard value 0.85; must be in (0, 1)).
    epsilon : double
        Convergence tolerance.
    max_iterations : size_t
        Maximum number of power iterations.
    do_expensive_check : bool
        Accepted for contract compatibility.
    fail_on_nonconvergence : bool (default True)
        If True, raise FailedToConvergeError when the solver does not
        converge. If False, return (vertices, pageranks, converged).

    Returns
    -------
    (vertices, pageranks) : tuple of cupy device arrays
        ``pageranks`` is float32[num_vertices]; ``vertices`` is int32
        (dense ids [0, N)). With ``fail_on_nonconvergence=False`` the
        return is (vertices, pageranks, converged: bool).

    Examples
    --------
    >>> import cupy, numpy, pylibcugraph
    >>> offsets = cupy.asarray([0, 2, 3, 5, 6, 7], dtype=numpy.int32)
    >>> indices = cupy.asarray([3, 4, 0, 0, 1, 2, 3], dtype=numpy.int32)
    >>> rh = pylibcugraph.ResourceHandle()
    >>> props = pylibcugraph.GraphProperties()
    >>> G = pylibcugraph.SGGraph(rh, props, offsets, indices,
    ...                          store_transposed=True,
    ...                          input_array_format="CSR")
    >>> vertices, scores = pylibcugraph.pagerank(
    ...     rh, G, None, None, None, None, 0.85, 1e-7, 500, False)
    """
    if (precomputed_vertex_out_weight_vertices is not None or
            precomputed_vertex_out_weight_sums is not None or
            initial_guess_vertices is not None or
            initial_guess_values is not None):
        raise NotImplementedError(
            "precomputed_vertex_out_weight_* / initial_guess_* are "
            "unsupported in the Mars HTHPCC cugraph subset (pass None).")

    cdef int nv = graph.number_of_vertices
    cdef object cupy_scores = cupy.zeros(nv, dtype=numpy.float32)
    cdef uintptr_t out_addr = cai_data_ptr(cupy_scores)
    cdef float* out_ptr = <float*>out_addr

    cdef unsigned long long iterations = 0
    cdef int converged = 0
    cdef char* error_msg = NULL

    error_code = cugraph_mars_pagerank(
        resource_handle.c_handle_ptr,
        graph.c_graph_ptr,
        out_ptr,
        alpha, epsilon, <unsigned long long>max_iterations,
        &iterations, &converged,
        &error_msg)
    if error_code != 0 and error_msg != NULL:
        cugraph_mars_free(error_msg)
    check_mars_error(error_code, "pagerank", cugraph_mars_last_error)

    cdef object cupy_vertices = make_vertex_array(nv)

    if not fail_on_nonconvergence:
        return (cupy_vertices, cupy_scores, bool(converged))
    if not converged:
        raise FailedToConvergeError(
            "PageRank failed to converge within max_iterations.")
    return (cupy_vertices, cupy_scores)
