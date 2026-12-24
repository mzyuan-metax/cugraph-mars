#pragma once
#ifndef CUDART_INF_FP16
#define CUDART_INF_FP16 __ushort_as_half((unsigned short)0x7C00U)
#endif
#ifndef CUDART_INF_BF16
#define CUDART_INF_BF16 __ushort_as_bfloat16((unsigned short)0x7F80U)
#endif
// raft 先例（MARS-PATCH-S17）：extended-lambda host-query probe 桩
#ifndef __nv_is_extended_device_lambda_closure_type
#define __nv_is_extended_device_lambda_closure_type(...) false
#endif
// W-__fns：CUDA 13 内建 __fns（find-next-set，位图第 n 个置位）——hccl coop.h:271
// 同语义实现 vendoring（bridge 11.6 代头无此内建；cugraph mask_utils.cuh:56,69 /
// per_v_transform_reduce_e.cuh:2438,2534,2582 消费面——full_run4 16 TU 首错）。
// mask_utils.cu 先编译通过 = 其模板未实例化 __fns 路径（延迟查找掩盖）。
// hccl/hccl_device/coop.h 不在 sg 子集 include 闭包（NCCL/mg 路径，已剔除）——
// 无同 TU 重定义冲突；若未来命中 = 明确重定义错（届时处置）。
__device__ inline int __fns(uint64_t v, int base, int offset)
{
  auto n = base + offset;
  while (--n > 0) {
    v &= v - 1;
  }
  return __ffsll(v) - 1;  // ffs is 1-based
}
