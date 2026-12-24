# SPDX-License-Identifier: Apache-2.0

from pylibcugraph._capi cimport cugraph_mars_graph_t

cdef class _GPUGraph:
    cdef cugraph_mars_graph_t* c_graph_ptr

cdef class SGGraph(_GPUGraph):
    cdef public bint store_transposed
    cdef public int number_of_vertices
    cdef public int number_of_edges
    cdef public object _offsets_ref
    cdef public object _indices_ref
    cdef public object _weights_ref