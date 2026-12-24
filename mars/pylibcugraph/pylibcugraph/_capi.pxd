# SPDX-License-Identifier: Apache-2.0
#
# Cython declarations for the Mars HTHPCC cugraph C ABI shim
# (cugraph_mars_capi.h). The shim exposes the M3-validated single-GPU
# algorithm subset of libcugraph through a stable C ABI.

from libc.stdint cimport uintptr_t

cdef extern from "cugraph_mars_capi.h":
    ctypedef struct cugraph_mars_handle_t
    ctypedef struct cugraph_mars_graph_t

    cugraph_mars_handle_t* cugraph_mars_handle_create()
    void cugraph_mars_handle_destroy(cugraph_mars_handle_t* handle)

    cugraph_mars_graph_t* cugraph_mars_graph_create(const void* offsets,
                                                    const void* indices,
                                                    int num_vertices,
                                                    int num_edges,
                                                    int store_transposed,
                                                    int is_symmetric,
                                                    const void* weights)
    void cugraph_mars_graph_destroy(cugraph_mars_graph_t* graph)
    const char* cugraph_mars_last_error()

    int cugraph_mars_pagerank(cugraph_mars_handle_t* handle,
                              cugraph_mars_graph_t* graph,
                              float* out_scores,
                              double alpha,
                              double epsilon,
                              unsigned long long max_iterations,
                              unsigned long long* out_iterations,
                              int* out_converged,
                              char** error_msg)

    int cugraph_mars_hits(cugraph_mars_handle_t* handle,
                          cugraph_mars_graph_t* graph,
                          float* hubs,
                          float* authorities,
                          double epsilon,
                          unsigned long long max_iterations,
                          int has_initial_hubs_guess,
                          int normalize,
                          float* out_norm,
                          unsigned long long* out_iterations,
                          char** error_msg)

    int cugraph_mars_katz(cugraph_mars_handle_t* handle,
                          cugraph_mars_graph_t* graph,
                          float* out_scores,
                          double alpha,
                          double beta,
                          double epsilon,
                          unsigned long long max_iterations,
                          int has_initial_guess,
                          int normalize,
                          char** error_msg)

    int cugraph_mars_bfs(cugraph_mars_handle_t* handle,
                         cugraph_mars_graph_t* graph,
                         int* distances,
                         int* predecessors,
                         const int* sources,
                         unsigned long long n_sources,
                         int direction_optimizing,
                         int depth_limit,
                         char** error_msg)

    int cugraph_mars_topological_sort(cugraph_mars_handle_t* handle,
                                      cugraph_mars_graph_t* graph,
                                      int* out_levels,
                                      int capacity,
                                      int* out_size,
                                      char** error_msg)

    int cugraph_mars_maximal_independent_set(cugraph_mars_handle_t* handle,
                                             cugraph_mars_graph_t* graph,
                                             int* out_vertices,
                                             int capacity,
                                             int* out_size,
                                             unsigned long long seed,
                                             char** error_msg)

    void cugraph_mars_free(void* ptr)
    const char* cugraph_mars_version()