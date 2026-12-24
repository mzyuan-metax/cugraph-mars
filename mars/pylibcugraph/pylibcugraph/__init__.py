# SPDX-License-Identifier: Apache-2.0
#
# pylibcugraph — Mars HTHPCC subset.
#
# Contract subset of the upstream pylibcugraph package (rapidsai/cugraph
# 26.12.00): the single-GPU algorithm set validated on Mars HTHPCC
# (pagerank / hits / katz_centrality / bfs / topological_sort /
# maximal_independent_set) over the cupy device-array channel.
#
# The native extensions bind to libcugraph via the thin C ABI shim
# (libcugraph_mars_capi.so, staged in pylibcugraph/_libs/ together with
# libcugraph.so and _librmm.so; resolved through DT_RUNPATH).
#
# Unsupported surface (NotImplementedError at the binding boundary; see
# mars/reports/api-coverage.md for the full list with reasons):
#   * multi-GPU (MGGraph, comms), cudf-based entry points
#   * COO edge-list input at this layer (use cugraph.from_edgelist or
#     convert to CSR with cupy), renumber, symmetrize, drop_self_loops,
#     drop_multi_edges, edge properties beyond float32 weights
#   * algorithms outside the validated set (community detection, link
#     prediction, components, etc. — see COVERAGE.md)

# ---------------------------------------------------------------------------
# Native library pre-load (mirrors upstream libcugraph.load_library()).
#
# The staged native libraries (pylibcugraph/_libs/: _librmm.so,
# libcugraph.so, libcugraph_mars_capi.so) are dlopen'd with RTLD_LAZY
# before the extension modules import. Rationale: the Mars subset
# libcugraph.so carries known-undefined cross-TU references into the
# non-compiled translation-unit subset (hcThrust tuple-generation wall;
# see COVERAGE.md). CPython's extension-module loader and ctypes.CDLL
# bind eagerly (RTLD_NOW), which cannot tolerate those; a lazy pre-load
# registers the libraries in the loader cache so the extension modules'
# DT_NEEDED dependencies resolve from the already-loaded objects, while
# the undefined references stay unresolved until (and unless) called —
# the validated algorithm paths never touch them.
# ---------------------------------------------------------------------------

import ctypes
import os

_libs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_libs")
_dlopen = ctypes.CDLL(None).dlopen  # the process image exports dlopen
_dlopen.restype = ctypes.c_void_p
_dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
_RTLD_LAZY = 0x1  # glibc; keep libraries out of the global symbol scope
_native_handles = []  # keep dlopen handles referenced for process lifetime
for _so_name in ("_librmm.so", "libcugraph.so", "libcugraph_mars_capi.so"):
    _so_path = os.path.join(_libs_dir, _so_name)
    _handle = _dlopen(_so_path.encode(), _RTLD_LAZY)
    if not _handle:
        raise OSError(
            f"Failed to pre-load {_so_name} from {_libs_dir} "
            "(check GPU availability and /opt/hpcc installation)")
    _native_handles.append(_handle)
del _so_name, _so_path, _handle

from pylibcugraph import exceptions

from pylibcugraph.graphs import SGGraph

from pylibcugraph.resource_handle import ResourceHandle

from pylibcugraph.graph_properties import GraphProperties

from pylibcugraph.pagerank import pagerank

from pylibcugraph.hits import hits

from pylibcugraph.katz_centrality import katz_centrality

from pylibcugraph.bfs import bfs

from pylibcugraph.topological_sort import topological_sort

from pylibcugraph.maximal_independent_set import maximal_independent_set

from pylibcugraph._version import __version__

__all__ = [
    "exceptions",
    "SGGraph",
    "ResourceHandle",
    "GraphProperties",
    "pagerank",
    "hits",
    "katz_centrality",
    "bfs",
    "topological_sort",
    "maximal_independent_set",
    "__version__",
]