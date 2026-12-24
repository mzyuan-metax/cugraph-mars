/*
 * cugraph_mars_capi.h — Mars HTHPCC cugraph thin C ABI shim (M4).
 *
 * Exposes the M3-validated single-GPU algorithm subset of libcugraph
 * (pagerank / hits / katz_centrality / bfs / topological_sort /
 * maximal_independent_set) through a stable C ABI.
 *
 * Design contract:
 *  - All array arguments are *device* pointers (e.g. cupy arrays via
 *    __cuda_array_interface__). The shim never copies host<->device.
 *  - Graph input is CSR/CSC (offsets + indices); vertex/edge types are
 *    int32; scores are float32. Vertices are assumed dense in [0, N).
 *  - Orientation contract (mirrors the upstream algorithm signatures):
 *      pagerank / hits / katz_centrality  -> store_transposed = 1 (CSC)
 *      bfs / topological_sort / MIS       -> store_transposed = 0 (CSR)
 *  - Every entry point returns 0 on success. On failure it returns a
 *    non-zero code and, when error_msg != NULL, stores a malloc'ed
 *    message that the caller must release with cugraph_mars_free().
 *  - Each call synchronizes its internal stream before returning, so
 *    output buffers are safe to consume immediately afterwards.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CUGRAPH_MARS_CAPI_H
#define CUGRAPH_MARS_CAPI_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cugraph_mars_handle_t cugraph_mars_handle_t;
typedef struct cugraph_mars_graph_t  cugraph_mars_graph_t;

/* ---- lifecycle ---- */

/* Create a device resource handle (single visible GPU; select the physical
 * device with CUDA_VISIBLE_DEVICES as usual). Returns NULL on failure. */
cugraph_mars_handle_t* cugraph_mars_handle_create(void);
void cugraph_mars_handle_destroy(cugraph_mars_handle_t* handle);

/* Create a graph view from device arrays.
 *   offsets/indices : int32 device arrays (CSR offsets or CSC offsets +
 *                     neighbor indices, matching store_transposed)
 *   num_vertices    : number of vertices (dense ids 0..N-1)
 *   num_edges       : number of edges (== offsets.size()-1 == indices.size()
 *                     for well-formed input)
 *   store_transposed: 1 -> CSC (in-neighborhood; pagerank/hits/katz),
 *                     0 -> CSR (out-neighborhood; bfs/topo/MIS)
 *   is_symmetric    : 1 -> graph is symmetric (undirected semantics, e.g. MIS)
 *   weights         : optional float device array of per-edge weights
 *                     (single partition; NULL = unweighted)
 * Returns NULL on failure (check via cugraph_mars_last_error()). */
cugraph_mars_graph_t* cugraph_mars_graph_create(const void* offsets,
                                                const void* indices,
                                                int num_vertices,
                                                int num_edges,
                                                int store_transposed,
                                                int is_symmetric,
                                                const void* weights);
void cugraph_mars_graph_destroy(cugraph_mars_graph_t* graph);

/* Message for the most recent graph_create failure (may be NULL).
 * Owned by the library; do not free. */
const char* cugraph_mars_last_error(void);

/* ---- algorithms (vertex_t = int32, weight_t = float) ---- */

/* PageRank (power method). out_scores: float[num_vertices].
 * out_iterations / out_converged may be NULL. */
int cugraph_mars_pagerank(cugraph_mars_handle_t* handle,
                          cugraph_mars_graph_t* graph,
                          float* out_scores,
                          double alpha,
                          double epsilon,
                          unsigned long long max_iterations,
                          unsigned long long* out_iterations,
                          int* out_converged,
                          char** error_msg);

/* HITS. hubs/authorities: float[num_vertices] (pre-allocated by caller).
 * out_norm / out_iterations may be NULL. */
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
                      char** error_msg);

/* Katz centrality. out_scores: float[num_vertices]. */
int cugraph_mars_katz(cugraph_mars_handle_t* handle,
                      cugraph_mars_graph_t* graph,
                      float* out_scores,
                      double alpha,
                      double beta,
                      double epsilon,
                      unsigned long long max_iterations,
                      int has_initial_guess,
                      int normalize,
                      char** error_msg);

/* Breadth-first search from sources. distances/predecessors:
 * int32[num_vertices] (pre-filled with -1 by the shim).
 * sources: int32 device array of length n_sources.
 * depth_limit < 0 means no limit. */
int cugraph_mars_bfs(cugraph_mars_handle_t* handle,
                     cugraph_mars_graph_t* graph,
                     int* distances,
                     int* predecessors,
                     const int* sources,
                     unsigned long long n_sources,
                     int direction_optimizing,
                     int depth_limit,
                     char** error_msg);

/* Topological sort levels. out_levels: int32[num_vertices];
 * out_size receives the number of entries written. */
int cugraph_mars_topological_sort(cugraph_mars_handle_t* handle,
                                  cugraph_mars_graph_t* graph,
                                  int* out_levels,
                                  int capacity,
                                  int* out_size,
                                  char** error_msg);

/* Maximal independent set (randomized; deterministic for a given seed).
 * out_vertices: int32[capacity] (capacity >= num_vertices);
 * out_size receives the set size. */
int cugraph_mars_maximal_independent_set(cugraph_mars_handle_t* handle,
                                         cugraph_mars_graph_t* graph,
                                         int* out_vertices,
                                         int capacity,
                                         int* out_size,
                                         unsigned long long seed,
                                         char** error_msg);

/* Release a string returned through a char** out-parameter. */
void cugraph_mars_free(void* ptr);

/* Library version string (upstream baseline version). */
const char* cugraph_mars_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* CUGRAPH_MARS_CAPI_H */