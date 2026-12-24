#!/usr/bin/env python3
"""
fix_sortzip.py — M3 墙修复 W-SORTZIP（sort.cu/unique.cu zip 实例化剔除，保裸指针 sort/unique）。

背景（真机符号级勘察 + mis 运行时实证，2026-12-24）：
  sort.cu / unique.cu 被 tuple 墙挡整个 TU——`CUGRAPH_{SORT,UNIQUE}_ZIP_INST(zip_*)` 实例化
  `sort_impl/unique_impl<thrust::zip_iterator<cuda::std::tuple<...>>>` → hcThrust tuple 机器
  （tuple_size/tuple_meta_transform 递归 tail_type/head_type）消费 cuda::std::tuple 断裂
  （hcThrust↔cuda::std::tuple 代际二体性，M2_REPORT §3 墙族）。**但同 TU 的裸指针实例化
  （sort_impl/unique_impl<int32_t*/uint32_t*/int64_t*>，thrust::sort/unique 直接消费）本可编译**——
  仅被 zip 实例化拖垮 → 整 TU 剔除 → 裸指针 sort_impl/unique_impl 亦未定义。
  mis 运行时实证：symbol lookup error: undefined symbol sort_impl<int*>（mis 调用裸指针 sort）。

修复（窄面；zip 实例化注释剔除，裸指针实例化保留）：
  `CUGRAPH_{SORT,UNIQUE}_ZIP_INST(zip_*);` 行 → `// M3-ZIP-WALL: ...` 行注释。
  zip sort/unique 保持 NO-GO（代际墙，候选路径 M2_REPORT §3.3 A/B/C）；裸指针 sort/unique 恢复
  （mis/pagerank-personalization/topological_sort-check 等消费面解锁）。**不掩盖墙**：zip 面
  仍为未定义符号（调用即 symbol lookup error = NO-GO 实证信号），裸指针面真实恢复。
  消费面安全：本 M3 验证子集（mis/pagerank/bfs/katz/hits/topo）均不触及 zip sort/unique。

幂等 + 计数自检（M2 手术纪律）。用法：python3 fix_sortzip.py <sort.cu> <unique.cu>
"""
import sys

if len(sys.argv) != 3:
    sys.exit("usage: fix_sortzip.py <sort.cu> <unique.cu>")

MARK = "// M3-ZIP-WALL: "

total_new = 0
for path, macro in ((sys.argv[1], "CUGRAPH_SORT_ZIP_INST"), (sys.argv[2], "CUGRAPH_UNIQUE_ZIP_INST")):
    text = open(path).read()
    lines = text.splitlines(keepends=True)
    out, n_new, n_already = [], 0, 0
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith(macro + "(zip_"):
            indent = ln[: len(ln) - len(stripped)]
            out.append(indent + MARK + stripped)  # 注释剔除（行注释禁用宏调用）
            n_new += 1
        elif stripped.startswith(MARK + macro + "(zip_"):
            out.append(ln)
            n_already += 1
        else:
            out.append(ln)
    new = "".join(out)
    if n_new == 0 and n_already > 0:
        print(f"W-SORTZIP: {path} already patched (idempotent; {n_already} zip calls commented)")
        continue
    if n_new == 0 and n_already == 0:
        sys.exit(f"FATAL: {path} 未找到 {macro}(zip_*) 调用——源结构已变，人工复核")
    open(path, "w").write(new)
    # 自检：裸指针实例化保留（template CUGRAPH_EXPORT ... sort_impl/unique_impl<指针>）
    plain_kept = new.count("template CUGRAPH_EXPORT") > 0
    assert plain_kept, f"{path} 裸指针实例化疑似丢失"
    assert (MARK + macro) in new
    total_new += n_new
    print(f"W-SORTZIP: {path} commented {n_new} zip instantiations (plain instantiations kept)")

print(f"W-SORTZIP: done (total newly commented = {total_new})")