# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — shared interop helpers (pure Python).
#
# Mirrors the role of upstream pylibcugraph/utils.pyx: device-array interop
# between cupy arrays (via __cuda_array_interface__) and the C ABI shim, plus
# error mapping. The Mars subset is int32-vertex / float32-weight typed; all
# arrays are device arrays.
#
# Kept as pure Python (def-level) so the compiled extension modules need no
# cross-module native symbol resolution.

import numpy


def decode_last_error(last_error_fn) -> str:
    """Read the thread-local last-error message from the shim."""
    raw = last_error_fn()
    if not raw:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def check_mars_error(code, api_name, last_error_fn):
    """Raise on a non-zero shim return code, mapping to Python exceptions.

    Orientation/argument mistakes raised as std::invalid_argument by the shim
    carry the substring 'requires' and are mapped to ValueError (user error);
    everything else maps to RuntimeError.
    """
    if code == 0:
        return
    msg = decode_last_error(last_error_fn)
    if not msg:
        msg = f"non-zero return from {api_name}"
    if "requires" in msg or "invalid" in msg.lower():
        raise ValueError(f"{api_name}: {msg}")
    raise RuntimeError(f"{api_name}: {msg}")


def cai_data_ptr(obj):
    """Extract the device pointer of a __cuda_array_interface__ object."""
    if not hasattr(obj, "__cuda_array_interface__"):
        raise TypeError(
            "object does not support __cuda_array_interface__ "
            "(expected a cupy device array)")
    cai = obj.__cuda_array_interface__
    data = cai["data"]
    # data = (ptr, stream_ptr_or_None, owner)
    return data[0]


def assert_float32_array(obj, var_name, allow_none=False):
    if obj is None:
        if allow_none:
            return
        raise TypeError(f"{var_name} must be a cupy float32 device array")
    if not hasattr(obj, "__cuda_array_interface__"):
        raise TypeError(f"{var_name} must be a cupy float32 device array")
    if obj.dtype != numpy.float32:
        raise TypeError(
            f"{var_name} must have dtype float32, got {obj.dtype}")


def assert_int32_array(obj, var_name, allow_none=False):
    if obj is None:
        if allow_none:
            return
        raise TypeError(f"{var_name} must be a cupy int32 device array")
    if not hasattr(obj, "__cuda_array_interface__"):
        raise TypeError(f"{var_name} must be a cupy int32 device array")
    if obj.dtype != numpy.int32:
        raise TypeError(
            f"{var_name} must have dtype int32, got {obj.dtype}")


def make_vertex_array(n):
    """Dense vertex-id array [0, n) as a cupy int32 device array.

    The Mars subset operates on dense vertex identifiers; algorithms return
    vertex ids in this canonical form.
    """
    import cupy
    return cupy.arange(n, dtype=numpy.int32)