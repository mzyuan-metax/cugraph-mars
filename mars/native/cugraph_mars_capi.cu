/*
 * cugraph_mars_capi.cpp — implementation of the Mars HTHPCC cugraph C ABI shim.
 *
 * Host-only translation unit: it declares the M3-validated algorithm entry
 * points as `extern template` and resolves them against the prebuilt
 * libcugraph.so at load time (no local template instantiation, so no
 * cross-TU references into blocked TUs are inherited). This mirrors the
 * runtime harness proven in M3 (see cugraph-work/M3_REPORT.md §1.2).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cugraph_mars_capi.h"

#include <cugraph/algorithms.hpp>
#include <cugraph/graph_view.hpp>

#include <raft/core/handle.hpp>
#include <raft/random/rng_state.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/copy.h>
#include <thrust/fill.h>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

// ---------------------------------------------------------------------------
// extern template declarations (signatures mirror the explicit instantiations
// in *_sg_v32_e32.cu; runtime-validated in M3)
// ---------------------------------------------------------------------------

extern template class cugraph::graph_view_t<int32_t, int32_t, true, false>;   // CSC
extern template class cugraph::graph_view_t<int32_t, int32_t, false, false>;  // CSR

extern template std::tuple<rmm::device_uvector<float>, cugraph::centrality_algorithm_metadata_t>
cugraph::pagerank<int32_t, int32_t, float, float, false>(
  raft::handle_t const&, cugraph::graph_view_t<int32_t, int32_t, true, false> const&,
  std::optional<cugraph::edge_property_view_t<int32_t, float const*>>,
  std::optional<raft::device_span<float const>>,
  std::optional<std::tuple<raft::device_span<int32_t const>, raft::device_span<float const>>>,
  std::optional<raft::device_span<float const>>, float, float, size_t, bool);

extern template std::tuple<float, size_t> cugraph::hits<int32_t, int32_t, float, false>(
  raft::handle_t const&, cugraph::graph_view_t<int32_t, int32_t, true, false> const&,
  float* hubs, float* authorities, float epsilon, size_t max_iterations,
  bool has_initial_hubs_guess, bool normalize, bool do_expensive_check);

extern template void cugraph::katz_centrality<int32_t, int32_t, float, float, false>(
  raft::handle_t const&, cugraph::graph_view_t<int32_t, int32_t, true, false> const&,
  std::optional<cugraph::edge_property_view_t<int32_t, float const*>>, float const* betas,
  float* katz_centralities, float alpha, float beta, float epsilon, size_t max_iterations,
  bool has_initial_guess, bool normalize, bool do_expensive_check);

extern template void cugraph::bfs<int32_t, int32_t, false>(
  raft::handle_t const&, cugraph::graph_view_t<int32_t, int32_t, false, false> const&,
  int32_t* distances, int32_t* predecessors, int32_t const* sources, size_t n_sources,
  bool direction_optimizing, int32_t depth_limit, bool do_expensive_check);

extern template rmm::device_uvector<int32_t> cugraph::topological_sort<int32_t, int32_t, false>(
  raft::handle_t const&, cugraph::graph_view_t<int32_t, int32_t, false, false> const&,
  bool do_expensive_check);

extern template rmm::device_uvector<int32_t> cugraph::maximal_independent_set<int32_t, int32_t, false>(
  raft::handle_t const&, cugraph::graph_view_t<int32_t, int32_t, false, false> const&,
  raft::random::RngState& rng_state);

// ---------------------------------------------------------------------------
// internal types
// ---------------------------------------------------------------------------

namespace {

struct capi_graph {
  // raw device pointers (owned by the caller / cupy arrays)
  const int32_t* offsets{nullptr};
  const int32_t* indices{nullptr};
  const float* weights{nullptr};
  int32_t num_vertices{0};
  int32_t num_edges{0};
  bool store_transposed{false};
  bool is_symmetric{false};

  // constructed views (cheap: size checks only; mirrors the M3 harness)
  std::optional<cugraph::graph_view_t<int32_t, int32_t, true, false>> csc_view;
  std::optional<cugraph::graph_view_t<int32_t, int32_t, false, false>> csr_view;
};

thread_local std::string g_last_error;

void set_last_error(std::string msg) { g_last_error = std::move(msg); }

char* dup_cstr(const std::string& s)
{
  char* out = static_cast<char*>(std::malloc(s.size() + 1));
  if (out != nullptr) { std::memcpy(out, s.data(), s.size() + 1); }
  return out;
}

// Build the edge-property view for the optional weighted path (single SG
// partition: one pointer + the global edge count). Returns nullopt when
// unweighted.
std::optional<cugraph::edge_property_view_t<int32_t, float const*>>
make_weight_view(const capi_graph& g)
{
  if (g.weights == nullptr) { return std::nullopt; }
  return cugraph::edge_property_view_t<int32_t, float const*>{
    std::vector<float const*>{g.weights}, std::vector<int32_t>{g.num_edges}};
}

template <typename T>
void copy_out(raft::handle_t& handle, const T* src, size_t n, T* dst)
{
  if (n == 0) { return; }
  thrust::copy(rmm::exec_policy(handle.get_stream()),
               src, src + n, dst);
}

}  // namespace

// ---------------------------------------------------------------------------
// lifecycle
// ---------------------------------------------------------------------------

extern "C" cugraph_mars_handle_t* cugraph_mars_handle_create(void)
{
  try {
    // Single visible GPU: the physical device is selected with
    // CUDA_VISIBLE_DEVICES (same model as the M3 runtime harness).
    return reinterpret_cast<cugraph_mars_handle_t*>(
      new (std::nothrow) raft::handle_t());
  } catch (...) {
    set_last_error("cugraph_mars_handle_create failed");
    return nullptr;
  }
}

extern "C" void cugraph_mars_handle_destroy(cugraph_mars_handle_t* handle)
{
  delete handle;
}

extern "C" cugraph_mars_graph_t* cugraph_mars_graph_create(const void* offsets,
                                                           const void* indices,
                                                           int num_vertices,
                                                           int num_edges,
                                                           int store_transposed,
                                                           int is_symmetric,
                                                           const void* weights)
{
  try {
    if (offsets == nullptr || indices == nullptr) {
      set_last_error("cugraph_mars_graph_create: offsets/indices must not be NULL");
      return nullptr;
    }
    if (num_vertices <= 0 || num_edges < 0) {
      set_last_error("cugraph_mars_graph_create: invalid vertex/edge count");
      return nullptr;
    }

    auto* g = new (std::nothrow) capi_graph();
    if (g == nullptr) {
      set_last_error("cugraph_mars_graph_create: allocation failed");
      return nullptr;
    }
    g->offsets          = static_cast<const int32_t*>(offsets);
    g->indices          = static_cast<const int32_t*>(indices);
    g->weights          = static_cast<const float*>(weights);
    g->num_vertices     = static_cast<int32_t>(num_vertices);
    g->num_edges        = static_cast<int32_t>(num_edges);
    g->store_transposed = (store_transposed != 0);
    g->is_symmetric     = (is_symmetric != 0);

    raft::device_span<int32_t const> off_span(g->offsets, static_cast<size_t>(g->num_vertices) + 1);
    raft::device_span<int32_t const> idx_span(g->indices, static_cast<size_t>(g->num_edges));

    if (g->store_transposed) {
      cugraph::graph_view_meta_t<int32_t, int32_t, true, false> meta;
      meta.number_of_vertices      = g->num_vertices;
      meta.number_of_edges         = g->num_edges;
      meta.properties.is_symmetric  = g->is_symmetric;
      meta.properties.is_multigraph = false;
      g->csc_view.emplace(off_span, idx_span, meta);
    } else {
      cugraph::graph_view_meta_t<int32_t, int32_t, false, false> meta;
      meta.number_of_vertices      = g->num_vertices;
      meta.number_of_edges         = g->num_edges;
      meta.properties.is_symmetric  = g->is_symmetric;
      meta.properties.is_multigraph = false;
      g->csr_view.emplace(off_span, idx_span, meta);
    }
    set_last_error("");
    return reinterpret_cast<cugraph_mars_graph_t*>(g);
  } catch (std::exception const& e) {
    set_last_error(std::string("cugraph_mars_graph_create: ") + e.what());
    return nullptr;
  } catch (...) {
    set_last_error("cugraph_mars_graph_create: unknown exception");
    return nullptr;
  }
}

extern "C" void cugraph_mars_graph_destroy(cugraph_mars_graph_t* graph)
{
  delete reinterpret_cast<capi_graph*>(graph);
}

extern "C" const char* cugraph_mars_last_error(void) { return g_last_error.c_str(); }

// ---------------------------------------------------------------------------
// algorithms
// ---------------------------------------------------------------------------

extern "C" int cugraph_mars_pagerank(cugraph_mars_handle_t* handle,
                                     cugraph_mars_graph_t* graph,
                                     float* out_scores,
                                     double alpha,
                                     double epsilon,
                                     unsigned long long max_iterations,
                                     unsigned long long* out_iterations,
                                     int* out_converged,
                                     char** error_msg)
{
  if (error_msg != nullptr) { *error_msg = nullptr; }
  try {
    auto& h   = *reinterpret_cast<raft::handle_t*>(handle);
    auto& g   = *reinterpret_cast<capi_graph*>(graph);
    if (!g.csc_view.has_value()) {
      throw std::invalid_argument(
        "pagerank requires store_transposed=1 (CSC in-neighborhood graph)");
    }
    auto [d_scores, meta] = cugraph::pagerank<int32_t, int32_t, float, float, false>(
      h, *g.csc_view, make_weight_view(g), std::nullopt, std::nullopt, std::nullopt,
      static_cast<float>(alpha), static_cast<float>(epsilon),
      static_cast<size_t>(max_iterations), false);
    h.get_stream().sync();
    copy_out(h, d_scores.data(), d_scores.size(), out_scores);
    h.get_stream().sync();
    if (out_iterations != nullptr) { *out_iterations = meta.number_of_iterations_; }
    if (out_converged != nullptr) { *out_converged = meta.converged_ ? 1 : 0; }
    return 0;
  } catch (std::exception const& e) {
    set_last_error(e.what());
    if (error_msg != nullptr) { *error_msg = dup_cstr(e.what()); }
    return 1;
  } catch (...) {
    set_last_error("cugraph_mars_pagerank: unknown exception");
    if (error_msg != nullptr) { *error_msg = dup_cstr("cugraph_mars_pagerank: unknown exception"); }
    return 2;
  }
}

extern "C" int cugraph_mars_hits(cugraph_mars_handle_t* handle,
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
{
  if (error_msg != nullptr) { *error_msg = nullptr; }
  try {
    auto& h = *reinterpret_cast<raft::handle_t*>(handle);
    auto& g = *reinterpret_cast<capi_graph*>(graph);
    if (!g.csc_view.has_value()) {
      throw std::invalid_argument(
        "hits requires store_transposed=1 (CSC in-neighborhood graph)");
    }
    auto [norm, iters] = cugraph::hits<int32_t, int32_t, float, false>(
      h, *g.csc_view, hubs, authorities, static_cast<float>(epsilon),
      static_cast<size_t>(max_iterations), has_initial_hubs_guess != 0,
      normalize != 0, false);
    h.get_stream().sync();
    if (out_norm != nullptr) { *out_norm = norm; }
    if (out_iterations != nullptr) { *out_iterations = iters; }
    return 0;
  } catch (std::exception const& e) {
    set_last_error(e.what());
    if (error_msg != nullptr) { *error_msg = dup_cstr(e.what()); }
    return 1;
  } catch (...) {
    set_last_error("cugraph_mars_hits: unknown exception");
    if (error_msg != nullptr) { *error_msg = dup_cstr("cugraph_mars_hits: unknown exception"); }
    return 2;
  }
}

extern "C" int cugraph_mars_katz(cugraph_mars_handle_t* handle,
                                 cugraph_mars_graph_t* graph,
                                 float* out_scores,
                                 double alpha,
                                 double beta,
                                 double epsilon,
                                 unsigned long long max_iterations,
                                 int has_initial_guess,
                                 int normalize,
                                 char** error_msg)
{
  if (error_msg != nullptr) { *error_msg = nullptr; }
  try {
    auto& h = *reinterpret_cast<raft::handle_t*>(handle);
    auto& g = *reinterpret_cast<capi_graph*>(graph);
    if (!g.csc_view.has_value()) {
      throw std::invalid_argument(
        "katz_centrality requires store_transposed=1 (CSC in-neighborhood graph)");
    }
    cugraph::katz_centrality<int32_t, int32_t, float, float, false>(
      h, *g.csc_view, make_weight_view(g), nullptr, out_scores,
      static_cast<float>(alpha), static_cast<float>(beta), static_cast<float>(epsilon),
      static_cast<size_t>(max_iterations), has_initial_guess != 0, normalize != 0, false);
    h.get_stream().sync();
    return 0;
  } catch (std::exception const& e) {
    set_last_error(e.what());
    if (error_msg != nullptr) { *error_msg = dup_cstr(e.what()); }
    return 1;
  } catch (...) {
    set_last_error("cugraph_mars_katz: unknown exception");
    if (error_msg != nullptr) { *error_msg = dup_cstr("cugraph_mars_katz: unknown exception"); }
    return 2;
  }
}

extern "C" int cugraph_mars_bfs(cugraph_mars_handle_t* handle,
                                cugraph_mars_graph_t* graph,
                                int* distances,
                                int* predecessors,
                                const int* sources,
                                unsigned long long n_sources,
                                int direction_optimizing,
                                int depth_limit,
                                char** error_msg)
{
  if (error_msg != nullptr) { *error_msg = nullptr; }
  try {
    auto& h = *reinterpret_cast<raft::handle_t*>(handle);
    auto& g = *reinterpret_cast<capi_graph*>(graph);
    if (!g.csr_view.has_value()) {
      throw std::invalid_argument(
        "bfs requires store_transposed=0 (CSR out-neighborhood graph)");
    }
    auto stream = h.get_stream();
    // Mirror the M3 harness: pre-fill outputs with -1 (unreachable marker).
    thrust::fill(rmm::exec_policy(stream), distances,
                 distances + g.num_vertices, -1);
    thrust::fill(rmm::exec_policy(stream), predecessors,
                 predecessors + g.num_vertices, -1);
    const int32_t limit = (depth_limit < 0) ? std::numeric_limits<int32_t>::max()
                                            : static_cast<int32_t>(depth_limit);
    cugraph::bfs<int32_t, int32_t, false>(
      h, *g.csr_view, distances, predecessors, sources,
      static_cast<size_t>(n_sources), direction_optimizing != 0, limit, false);
    h.get_stream().sync();
    return 0;
  } catch (std::exception const& e) {
    set_last_error(e.what());
    if (error_msg != nullptr) { *error_msg = dup_cstr(e.what()); }
    return 1;
  } catch (...) {
    set_last_error("cugraph_mars_bfs: unknown exception");
    if (error_msg != nullptr) { *error_msg = dup_cstr("cugraph_mars_bfs: unknown exception"); }
    return 2;
  }
}

extern "C" int cugraph_mars_topological_sort(cugraph_mars_handle_t* handle,
                                             cugraph_mars_graph_t* graph,
                                             int* out_levels,
                                             int capacity,
                                             int* out_size,
                                             char** error_msg)
{
  if (error_msg != nullptr) { *error_msg = nullptr; }
  try {
    auto& h = *reinterpret_cast<raft::handle_t*>(handle);
    auto& g = *reinterpret_cast<capi_graph*>(graph);
    if (!g.csr_view.has_value()) {
      throw std::invalid_argument(
        "topological_sort requires store_transposed=0 (CSR out-neighborhood graph)");
    }
    auto d_levels = cugraph::topological_sort<int32_t, int32_t, false>(h, *g.csr_view, false);
    h.get_stream().sync();
    if (static_cast<int>(d_levels.size()) > capacity) {
      throw std::overflow_error("cugraph_mars_topological_sort: output capacity too small");
    }
    copy_out(h, d_levels.data(), d_levels.size(), out_levels);
    h.get_stream().sync();
    if (out_size != nullptr) { *out_size = static_cast<int>(d_levels.size()); }
    return 0;
  } catch (std::exception const& e) {
    set_last_error(e.what());
    if (error_msg != nullptr) { *error_msg = dup_cstr(e.what()); }
    return 1;
  } catch (...) {
    set_last_error("cugraph_mars_topological_sort: unknown exception");
    if (error_msg != nullptr) {
      *error_msg = dup_cstr("cugraph_mars_topological_sort: unknown exception");
    }
    return 2;
  }
}

extern "C" int cugraph_mars_maximal_independent_set(cugraph_mars_handle_t* handle,
                                                    cugraph_mars_graph_t* graph,
                                                    int* out_vertices,
                                                    int capacity,
                                                    int* out_size,
                                                    unsigned long long seed,
                                                    char** error_msg)
{
  if (error_msg != nullptr) { *error_msg = nullptr; }
  try {
    auto& h = *reinterpret_cast<raft::handle_t*>(handle);
    auto& g = *reinterpret_cast<capi_graph*>(graph);
    if (!g.csr_view.has_value()) {
      throw std::invalid_argument(
        "maximal_independent_set requires store_transposed=0 (CSR out-neighborhood graph)");
    }
    raft::random::RngState rng_state(seed);
    auto d_mis = cugraph::maximal_independent_set<int32_t, int32_t, false>(h, *g.csr_view, rng_state);
    h.get_stream().sync();
    if (static_cast<int>(d_mis.size()) > capacity) {
      throw std::overflow_error("cugraph_mars_maximal_independent_set: output capacity too small");
    }
    copy_out(h, d_mis.data(), d_mis.size(), out_vertices);
    h.get_stream().sync();
    if (out_size != nullptr) { *out_size = static_cast<int>(d_mis.size()); }
    return 0;
  } catch (std::exception const& e) {
    set_last_error(e.what());
    if (error_msg != nullptr) { *error_msg = dup_cstr(e.what()); }
    return 1;
  } catch (...) {
    set_last_error("cugraph_mars_maximal_independent_set: unknown exception");
    if (error_msg != nullptr) {
      *error_msg = dup_cstr("cugraph_mars_maximal_independent_set: unknown exception");
    }
    return 2;
  }
}

extern "C" void cugraph_mars_free(void* ptr) { std::free(ptr); }

extern "C" const char* cugraph_mars_version(void) { return "26.12.00"; }