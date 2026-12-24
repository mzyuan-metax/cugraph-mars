#!/usr/bin/env python3
"""build_m4_wheel.py — M4 wheel 组装（真机；无构建依赖，手动 zip 组装）。

cugraph-26.12.00+cugraph26.12.00.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
内容 = $BUILD/m4-stage/（build_m4_python.sh 产物）：
  pylibcugraph/（编译模块 + 纯 Python 件 + _libs/ 原生库）
  cugraph/（高层 shim）

用法：python3 build_m4_wheel.py <stage_dir> <out_dir>
"""
import base64
import hashlib
import os
import sys
import zipfile

NAME = "cugraph"
VERSION = "26.12.00+cugraph26.12.00.hpcc3.10.2.6"
TAG = "cp312-cp312-linux_x86_64"

METADATA = f"""Metadata-Version: 2.1
Name: {NAME}
Version: {VERSION}
Summary: cuGraph GPU graph analytics - Mars HTHPCC subset (validated algorithm set)
Home-page: https://github.com/rapidsai/cugraph
Project-URL: Documentation, https://github.com/rapidsai/cugraph/tree/main/python/cugraph
License: Apache-2.0
Keywords: graph analytics GPU Mars HTHPCC
Requires-Python: >=3.12
Requires-Dist: cupy>=14.0
Requires-Dist: numpy>=1.26
Description-Content-Type: text/markdown

cugraph Mars HTHPCC subset: single-GPU graph algorithms (pagerank, hits,
katz_centrality, bfs, topological_sort, maximal_independent_set) over the
cupy device-array channel, bound through the pylibcugraph contract subset.
See COVERAGE.md for the supported/unsupported surface.
"""

WHEEL = f"""Wheel-Version: 1.0
Generator: cugraph-mars-m4
Root-Is-Purelib: false
Tag: {TAG}
"""


def record_line(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{arcname},sha256={digest},{len(data)}"


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    stage, out_dir = sys.argv[1], sys.argv[2]
    if not os.path.isdir(stage):
        print(f"stage dir not found: {stage}")
        return 1
    os.makedirs(out_dir, exist_ok=True)

    dist_info = f"{NAME}-{VERSION}.dist-info"
    wheel_path = os.path.join(out_dir, f"{NAME}-{VERSION}-{TAG}.whl")

    entries = []  # (arcname, bytes)
    for root, dirs, files in os.walk(stage):
        # push hygiene: never ship __pycache__ (PYTHONDONTWRITEBYTECODE
        # convention; stale .pyc in wheels cause version-skew import bugs)
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in sorted(files):
            if f.endswith(".pyc"):
                continue
            full = os.path.join(root, f)
            rel = os.path.relpath(full, stage)
            with open(full, "rb") as fh:
                entries.append((rel.replace(os.sep, "/"), fh.read()))

    records = [record_line(arc, data) for arc, data in entries]
    records.append(record_line(f"{dist_info}/METADATA", METADATA.encode()))
    records.append(record_line(f"{dist_info}/WHEEL", WHEEL.encode()))
    # RECORD itself: no hash, no size (PEP 376 convention)
    records.append(f"{dist_info}/RECORD,,")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as zf:
        for arc, data in entries:
            zf.writestr(arc, data)
        zf.writestr(f"{dist_info}/METADATA", METADATA)
        zf.writestr(f"{dist_info}/WHEEL", WHEEL)
        record_body = "\n".join(records) + "\n"
        zf.writestr(f"{dist_info}/RECORD", record_body)

    size = os.path.getsize(wheel_path)
    sha = hashlib.sha256(open(wheel_path, "rb").read()).hexdigest()
    print(f"wheel: {wheel_path}")
    print(f"size:  {size} bytes ({size / 1e6:.1f} MB)")
    print(f"sha256: {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())