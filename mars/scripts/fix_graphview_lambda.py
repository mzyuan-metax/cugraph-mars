#!/usr/bin/env python3
"""
fix_graphview_lambda.py — M3 墙修复 W-GV（graph_view tuple 消费链窄修）。

背景（真机符号级勘察，2026-12-24）：
  graph_view_sg_v32_e32.cu / graph_view_sg_v64_e64.cu 被单一 tuple 墙挡：
  include/cugraph/utilities/error_check_utils.cuh:39
    is_invalid_input_vertex_pair_t<vertex_t>::operator()(cuda::std::tuple<vertex_t,vertex_t>)
  经 thrust::count_if(zip_iterator<tuple<const v*, const v*>>, ...) 消费——hcThrust zip
  解引用产物 = thrust::detail::tuple_of_iterator_references<const v&, const v&>，与
  cuda::std::tuple 二体（无隐式转换；上游 CCCL 3.x thrust::tuple==cuda::std::tuple 故
  天然收）。→ graph_view_t 构造体 + compute_in/out_degrees/compute_number_of_edges/
  count_self_loops/has_edge 全 TU 未定义 → pagerank/bfs/mis/topological_sort/
  negative_sampling/maximal_independent_moves 常规路径跨 TU 引用无解析（M3 运行时真缺口）。

修复（窄面 C 系手术先例；语义不变）：
  operator() 值参 cuda::std::tuple<vertex_t,vertex_t> → 模板参 PairT const&。
  函数体仅消费 cuda::std::get<0>/<1>(pair)——M2 W1 shim（cugraph_hczip_tuple_compat.h）
  已为 tuple_of_iterator_references 与 thrust::tuple 两族提供 cuda::std::get 重载
  （转发 thrust::get）→ 模板化后 zip-ref 与 cuda::std::tuple 两消费面通吃。
  后向兼容：模板 operator() 收旧值参签名一切实参（cuda::std::tuple 仍走 cccl get）。

幂等 + 计数自检（M2 手术纪律）。用法：python3 fix_graphview_lambda.py <error_check_utils.cuh>
"""
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else None
if not PATH:
    sys.exit("usage: fix_graphview_lambda.py <error_check_utils.cuh>")

OLD = "  __device__ bool operator()(cuda::std::tuple<vertex_t, vertex_t> pair) const"
NEW = ("  template <typename PairT>\n"
       "  __device__ bool operator()(PairT const& pair) const")

text = open(PATH).read()

if NEW in text:
    # 幂等重跑：已手术。自检 template operator() 在位 + 旧值参签名已无。
    assert "operator()(PairT const& pair)" in text
    assert OLD not in text
    print(f"W-GV: already patched (idempotent) — {PATH}")
    sys.exit(0)

n = text.count(OLD)
if n != 1:
    sys.exit(f"FATAL: W-GV 目标行计数异常（expect 1, got {n}）——源结构已变，人工复核")

text = text.replace(OLD, NEW)
open(PATH, "w").write(text)

# 自检：手术后就位
t2 = open(PATH).read()
assert "template <typename PairT>" in t2
assert "operator()(PairT const& pair) const" in t2
assert OLD not in t2
# 函数体 get 消费面未被误伤（cuda::std::get<0>/<1>(pair) 仍在）
assert "cuda::std::get<0>(pair)" in t2 and "cuda::std::get<1>(pair)" in t2
print(f"W-GV: patched OK — {PATH} (operator() 模板化；get<0>/get<1> 消费面保留)")