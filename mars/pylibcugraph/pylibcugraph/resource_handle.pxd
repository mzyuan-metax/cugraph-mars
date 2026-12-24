# SPDX-License-Identifier: Apache-2.0

from pylibcugraph._capi cimport cugraph_mars_handle_t

cdef class ResourceHandle:
    cdef cugraph_mars_handle_t* c_handle_ptr