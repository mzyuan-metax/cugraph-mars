# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — resource handle (mirrors upstream
# pylibcugraph/resource_handle.pyx contract).

# cython: language_level = 3

from pylibcugraph._capi cimport (
    cugraph_mars_handle_t,
    cugraph_mars_handle_create,
    cugraph_mars_handle_destroy,
)


cdef class ResourceHandle:
    """
    RAII-style resource handle class to manage individual create/free calls
    and the corresponding pointer to the underlying device resources.

    The Mars subset owns a single device resource handle built on the visible
    GPU(s); select the physical device with ``CUDA_VISIBLE_DEVICES`` as usual.

    Parameters
    ----------
    handle : object, optional
        Unsupported in the Mars subset (external handle injection). Must be
        None; a non-None value raises NotImplementedError.
    """

    def __cinit__(self, handle=None):
        if handle is not None:
            raise NotImplementedError(
                "ResourceHandle(handle=...) external handle injection is "
                "unsupported in the Mars HTHPCC subset; construct with no "
                "arguments (the handle is created on the visible device).")
        self.c_handle_ptr = cugraph_mars_handle_create()
        if self.c_handle_ptr == NULL:
            raise RuntimeError(
                "Failed to create the device resource handle (check GPU "
                "availability with ht-smi and CUDA_VISIBLE_DEVICES).")

    def __dealloc__(self):
        if self.c_handle_ptr != NULL:
            cugraph_mars_handle_destroy(self.c_handle_ptr)
            self.c_handle_ptr = NULL