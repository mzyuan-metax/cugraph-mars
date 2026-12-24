#!/usr/bin/env bash
# build_cugraph.sh — libcugraph sg 子集编译 harness（M2；真机 cu-bridge 链；CPU 限核）
#
# 用法（真机 ~/cugraph-mars-work/）：
#   ./build_cugraph.sh pilot     # 试点 TU（栈验证：utility_wrappers_32_common + thrust fill）
#   ./build_cugraph.sh all       # 全子集（191 TU；continue-on-error；汇总报告）
#   ./build_cugraph.sh link      # 归档 .a + 链接 libcugraph.so
#   JOBS=4 ./build_cugraph.sh all
#
# 布局（~/cugraph-mars-work/）：
#   src/cugraph-src/cpp/    cugraph 树（26.12.00 上游原样；子集清单 sg_subset.txt 定界）
#   cuco-surgery-tree/      cuco 手术树（apply_surgery.sh 物化——M1 交付包）
#   build/{gen,obj,logs,lib} 生成头/对象/日志/产物
# 复用资产（只读）：
#   ~/rmm-mars-work/deps/{shim,shim2,rapids-logger,spdlog,cccl}
#   ~/rmm-mars-work/repo/rmm-mars/{cpp/include,build/gen}   rmm C++ 头
#   ~/raft-mars-work/{src/cpp/include,build/gen,cccl-staged} raft 头+CCCL 3.6 staged
#   ~/cugraph-work/cuco-surgery/{overlay-hash,overlay-include}  cuco overlay（M1 包）
#   ~/fa-cudir（cu-bridge：nvcc→cucc→htcc；include/cccl CCCL 3.x 树）
set -u

export CUDA_HOME=${CUDA_HOME:-$HOME/fa-cudir}
export HPCC_PATH=${HPCC_PATH:-/opt/hpcc}
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}

W=${W:-$HOME/cugraph-mars-work}
HOME_DIR=$HOME
CUGRAPH_CPP=$W/src/cugraph-src/cpp
DEPS=${DEPS_ROOT:-$HOME/rmm-mars-work/deps}
CCCL=${CCCL_DIR:-$HOME/raft-mars-work/cccl-staged}
RMM_REPO=${RMM_REPO:-$HOME/rmm-mars-work/repo/rmm-mars}
RAFT_REPO=${RAFT_REPO:-$HOME/raft-mars-work/src}
RAFT_GEN=${RAFT_GEN:-$HOME/raft-mars-work/build/gen}
SURG=${SURG:-$HOME/cugraph-work/cuco-surgery}
CUCO_TREE=${CUCO_TREE:-$W/cuco-surgery-tree}
BUILD=$W/build
LIM="taskset -c 0-7 nice -n 10"
JOBS=${JOBS:-4}
LIST=$W/sg_subset.txt

CXX=${CXX:-g++}

# ---- 编译口径 ----
# cugraph 上游：C++20/CUDA20；--expt-extended-lambda --expt-relaxed-constexpr；
# CUDA_API_PER_THREAD_DEFAULT_STREAM；RAFT_HIDE_DEPRECATION_WARNINGS。
# M2 口径 -O1（编译打通里程碑；运行时性能= M3）。-Werror 系旗标剥离（上游
# -Werror=cross-execution-space-call 等对 htcc 代际头不友好——记录在案）。
# CCCL_IGNORE_DEPRECATED_CUDA_BELOW_12：cccl-staged compiler.h CUDA<12 政策门（cu-bridge 报
# 11.6）——cudf 线同名先例（ps 实证其构建旗标）；cccl-staged 3.x 内容代际在 htcc 下可用
# （raft D2/D3 实证），政策门非能力墙。
DEF="-DCUDA_VERSION=12020 -DCUDA_API_PER_THREAD_DEFAULT_STREAM \
-DRAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO \
-DCCCL_DISABLE_BF16_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT \
-DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DRAFT_HIDE_DEPRECATION_WARNINGS \
-DCCCL_IGNORE_DEPRECATED_CUDA_BELOW_12"
NVCC_FLAGS="-std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -O1 -fPIC -w"
CXX_FLAGS="-std=c++20 -O1 -fPIC -w"

# ---- include 栈（顺序即优先级；铁律：fa-cudir 旧树后端目录 detail/libcxx/include 禁上 -I）----
#  1. build/gen          cugraph 生成头（version_config ×2）+ mars_compat（force-include）
#  2. deps/shim2         影子 __cuda_runtime.h + bridge compat（遮蔽 fa-cudir 同名头）
#  3. deps/shim          影子 cuda/memory_resource 伞形
#  3.5 cccl-atomic-overlay E3 修复：cccl-staged cuda_ptx_generated.h（供应商 Mars 补丁件）
#                        const_cast<Target*>(__ptr) 类型双关非法（unsigned long*→ull* 等——
#                        LP64 无关类型）→ 统一 reinterpret_cast<Target*>(const_cast<_Type*>(__ptr))
#                        （const 签名 195 处先脱 const 再双关；非 const 225 处 const_cast 为
#                        no-op 链）。420 处全量 sed；2978 行整文件遮蔽（钉版+diff 自检）。
#                        ★ 供应商补丁 bug——呈报 lead（cccl-staged 源修复建议）。
#  4. cccl-staged        CCCL 3.6（cuda/std 真头；raft 构建同款——D2 cugraph 消费面实证）。
#                        ★ M2 决策：不用 cuco 手术包的 overlay-hash（cuda::hash shim）——
#                        cccl-staged 原生携带真 cuda::hash（cuda/__functional/hash.h：
#                        murmurhash3_32/xxhash_32/xxhash_64 全枚举；cugraph 引用 xxhash_64
#                        1 处，shim 枚举无此项）+ 真 cuda::maximum/minimum（overlay-hash 顶替
#                        <cuda/functional> 会丢二者——pilot 墙 W1 实证）+ proclaim_return_type。
#                        真实现解析期已由 raft D2 实证（cuda/functional 在 raft 头消费面内）。
#  5. overlay-include    cccl 缺项补齐：cuda/graph_spike_ext（cuco P1-B5 硬依赖：mul_hi+
#                        static_for）+ cuda/barrier 占位桩（mbarrier PTX 墙；cugraph/cuco
#                        均不消费 barrier——cuco P1-B4 门控关）。注：stream/utility/iterator/
#                        std/algorithm 各 overlay 项被 cccl-staged 真头遮蔽（cccl 在前）——
#                        保留仅为 cuco 独立构建口径一致性。
#  6. cuco 手术树        P1/P2 手术后 cuco（M1 交付）
#  6.5 raft-span-overlay W2 修复：raft/core/span.hpp 转换构造 enable_if 缺 ::type（上游
#                        typo→约束失效→libstdc++ 11 variant 实例化函数体→硬 error；
#                        探针实证 ::type 修复安全：mutable→const 保留/跨数值 SFINAE 出）
#  6.6 cugraph 源码手术 C1/E1：EDG 严格性——依赖模板名 template 关键字（nvcc/EDG 宽、
#                        clang/htcc 严）。3 处：key_store.cuh×2（cuco_set_type::ref_type<）
#                        + kv_store.cuh×1（cuco_map_type::ref_type<）。sed 幂等。
#  7. raft 头+gen        raft cpp/include + 生成头（version_config/logger_macros）
#  8. rapids-logger/spdlog
#  9. rmm 头+gen         rmm cpp/include + build/gen
# 10. cugraph include    公开头
# 11. cugraph src        私有头（源码 #include "detail/..." 相对 src）
# 12. fa-cudir           桥（cuda_runtime.h→wcuda*、hc* 底座头）
# 13. /opt/hpcc/include  hcThrust/hcCUB + hc* 底座（thrust/cub 解析到 SDK=raft 决策；
#                        SDK thrust 无 ABI namespace magic——cudf 线那组 THRUST_* 旗标
#                        不适用本栈，grep 实证零命中）
INC="-I$BUILD/gen \
-I$DEPS/shim2 -I$DEPS/shim \
-I$W/cccl-atomic-overlay \
-I$CCCL \
-I$SURG/overlay-include \
-I$CUCO_TREE/include \
-I$W/raft-span-overlay \
-I$RAFT_REPO/cpp/include -I$RAFT_GEN \
-I$DEPS/rapids-logger/include -I$DEPS/spdlog/include \
-I$RMM_REPO/cpp/include -I$RMM_REPO/build/gen \
-I$CUGRAPH_CPP/include -I$CUGRAPH_CPP/src \
-I$CUDA_HOME/include \
-I$HPCC_PATH/include -I$HPCC_PATH/include/hcr -I$HPCC_PATH/include/hctx \
-I$HPCC_PATH/include/common -I$HPCC_PATH/include/hcsolver -I$HPCC_PATH/include/hcblas \
-I$HPCC_PATH/include/hcrand -I$HPCC_PATH/include/hcsparse"
# W1 shim（hcThrust zip-ref tuple 协议补齐——探针实证：hcThrust 无协议特化 + cccl get
# 非协议通用；shim 提供 std/cuda::std tuple_size/tuple_element 特化 + get 重载转发 thrust::get）
FORCE_INC="-include $BUILD/gen/mars_compat.hpp -include $W/cugraph_hczip_tuple_compat.h"

# ---- 链接面（libraft.so 同款：hc 数学库 + librmm + libruntime_cu + libraft）----
RAFT_BUILD=${RAFT_BUILD:-$HOME/raft-mars-work/build}
LDFLAGS="-L$HPCC_PATH/lib -lruntime_cu -lhcblas -lhcblasLt -lhcsolver -lhcsparse \
-L$RMM_REPO/build -l:librmm.so \
-L$RAFT_BUILD -l:libraft.so"

mkdir -p $BUILD/gen/cugraph $BUILD/gen/cugraph_c $BUILD/obj $BUILD/logs $BUILD/lib

MODE="${1:-all}"

# ---- [0] 生成头 ----
gen_headers() {
  cat > $BUILD/gen/cugraph/version_config.hpp <<'HPP'
#pragma once
#define CUGRAPH_VERSION_MAJOR 26
#define CUGRAPH_VERSION_MINOR 12
#define CUGRAPH_VERSION_PATCH 0
#ifndef CUGRAPH_VERSION
#define CUGRAPH_VERSION "26.12.0"
#endif
HPP
  cat > $BUILD/gen/cugraph_c/version_config.hpp <<'HPP'
#pragma once
#define CUGRAPH_C_VERSION_MAJOR 26
#define CUGRAPH_C_VERSION_MINOR 12
#define CUGRAPH_C_VERSION_PATCH 0
#ifndef CUGRAPH_C_VERSION
#define CUGRAPH_C_VERSION "26.12.0"
#endif
HPP
  cat > $BUILD/gen/mars_compat.hpp <<'HEOF'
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
HEOF
  # ---- W2：raft span.hpp enable_if ::type 修复 overlay（从 raft 树 sed 生成，防漂移）----
  mkdir -p $W/raft-span-overlay/raft/core
  # run3 教训：原行尾 ::value>> 的两个 > 分别闭 enable_if< 与 template<——
  # 替换必须保两个 >（::value>::type>）；run3 首版丢一个 > → template 未闭 → 语法炸。
  sed 's/is_allowed_extent_conversion_t<OtherExtent, Extent>::value>>/is_allowed_extent_conversion_t<OtherExtent, Extent>::value>::type>/' \
    $RAFT_REPO/cpp/include/raft/core/span.hpp > $W/raft-span-overlay/raft/core/span.hpp
  local ndiff
  ndiff=$(diff $RAFT_REPO/cpp/include/raft/core/span.hpp $W/raft-span-overlay/raft/core/span.hpp | grep -c '^[<>]')
  if [ "$ndiff" -ne 2 ]; then
    echo "FATAL: span overlay 与原树差异 != 1 行（实际 diff 行 $ndiff）——raft span.hpp 结构已变，人工复核"
    exit 1
  fi
  grep -q 'is_allowed_extent_conversion_t<OtherExtent, Extent>::value>::type>' $W/raft-span-overlay/raft/core/span.hpp \
    || { echo "FATAL: span overlay ::type> 未就位"; exit 1; }

  # ---- E3：cccl-staged cuda_ptx_generated.h const_cast 类型双关 bug 修复 overlay ----
  # 供应商 Mars 补丁件（"Mars HTHPCC port: native/volatile fallback"）：const_cast<Target*>(__ptr)
  # 在 _Type 与 Target 非同一类型时非法（LP64：unsigned long*→ull* 等）。
  # run5 教训：_Type 自身可带 volatile 限定（_Type=volatile unsigned int 实例化——atomicCAS
  # b32 路径）→ 脱限定必须走 std::remove_cv_t<_Type>（const_cast 唯一能脱 cv 限定符，
  # 对 const/volatile/无限定三种 __ptr 形态统一成立），再 reinterpret_cast 类型双关
  # （双关语义=原子位操作类型 pun，上游 PTX 原语义等价）。
  mkdir -p $W/cccl-atomic-overlay/cuda/std/__atomic/functions
  sed -E 's/const_cast<([A-Za-z ]+)\*>\(__ptr\)/reinterpret_cast<\1*>\(const_cast<std::remove_cv_t<_Type>\*>\(__ptr\)\)/g' \
    $CCCL/cuda/std/__atomic/functions/cuda_ptx_generated.h \
    > $W/cccl-atomic-overlay/cuda/std/__atomic/functions/cuda_ptx_generated.h
  local AOVL=$W/cccl-atomic-overlay/cuda/std/__atomic/functions/cuda_ptx_generated.h
  local nfix ncc
  nfix=$(grep -oF 'const_cast<std::remove_cv_t<_Type>*>(__ptr)' "$AOVL" | wc -l)
  ncc=$(grep -oF 'const_cast' "$AOVL" | wc -l)
  if [ "$nfix" -ne "$ncc" ] || [ "$nfix" -lt 400 ]; then
    echo "FATAL: atomic overlay 修复不完整（safe-form=$nfix total-const_cast=$ncc）——上游文件结构已变，人工复核"
    exit 1
  fi

  # ---- W5：cccl-staged __atomic/types/common.h __atomic_memcmp PTX mov.b64 asm 移除 ----
  # "=l" 64 位约束 = htcc asm 墙（htcc asm 仅 32 位整型）+ cu-bridge 无 PTX 指令级翻译
  # （mov.b64 不可译——工作区已知全谱）。asm 用途=padding 字节比较的指针 laundering
  # （防编译器消元 padding）——对比较语义非必需；device 分支改 reinterpret_cast 直读
  # （host 分支本就 memcmp）。__atomic/ 树 asm 全谱=仅此 1 处（grep 实证）。
  mkdir -p $W/cccl-atomic-overlay/cuda/std/__atomic/types
  python3 - "$CCCL/cuda/std/__atomic/types/common.h" \
             "$W/cccl-atomic-overlay/cuda/std/__atomic/types/common.h" <<'PYEOF'
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
old = 'asm("mov.b64 %0, %2;\\n mov.b64 %1, %3;" : "=l"(__lhs_c), "=l"(__rhs_c) : "l"(__lhs), "l"(__rhs));'
new = ('__lhs_c = reinterpret_cast<unsigned char const*>(__lhs); '
       '__rhs_c = reinterpret_cast<unsigned char const*>(__rhs); '
       '/* Mars HTHPCC port: PTX mov.b64 asm laundering removed (htcc 32-bit asm wall; '
       'comparison semantics unchanged) */')
assert text.count(old) == 1, f"mov.b64 asm line count != 1 ({text.count(old)})"
open(dst, 'w').write(text.replace(old, new))
print("W5 common.h overlay OK")
PYEOF
  grep -qE 'asm\("mov\.b64' $W/cccl-atomic-overlay/cuda/std/__atomic/types/common.h \
    && { echo "FATAL: W5 overlay 仍含 mov.b64 asm 调用"; exit 1; } || true

  # ---- C1/E1：cugraph 源码手术（EDG 严格性——依赖模板名 template 关键字；3 处）----
  local f1=$CUGRAPH_CPP/include/cugraph/prims/key_store.cuh
  local f2=$CUGRAPH_CPP/include/cugraph/prims/kv_store.cuh
  sed -i 's/typename ViewType::cuco_set_type::ref_type</typename ViewType::cuco_set_type::template ref_type</g' "$f1"
  sed -i 's/typename ViewType::cuco_map_type::ref_type</typename ViewType::cuco_map_type::template ref_type</g' "$f2"
  local ntpl
  ntpl=$(cat "$f1" "$f2" | grep -c 'template ref_type')
  [ "$ntpl" -eq 3 ] || { echo "FATAL: C1 手术计数异常（template ref_type=$ntpl，预期 3）"; exit 1; }

  # ---- C2/W7：kv_store.cuh:702 无参 rmm::exec_policy() → exec_policy(stream) ----
  # rmm 26.12 exec_policy 仅 explicit exec_policy(cuda::stream_ref, mr=default)（无默认
  # stream 参数——上游 rmm 逐字节一致核验）；cugraph 该处为旧代 rmm（exec_policy 可默认
  # 构造）遗留形态。同函数 708 行 exec_policy(stream) 已编译通过（stream 类型转换无问题）
  # → 就地传作用域 stream（语义等价或更优：显式流 vs 默认流）。全 cugraph 仅此 1 处
  # 无参调用（grep 实证）。
  sed -i 's/cugraph::sequence(rmm::exec_policy(),/cugraph::sequence(rmm::exec_policy(stream),/' "$f2"
  local nexec
  nexec=$(grep -c 'rmm::exec_policy()' "$f2" || true)
  [ "$nexec" -eq 0 ] || { echo "FATAL: C2 手术残留无参 exec_policy（$nexec）"; exit 1; }

  # ---- C3/C4/W8：裸 std::invoke_result / std::is_invocable_v → cugraph::detail::device_* ----
  # htcc + libstdc++ 11：std::invoke/std::invoke_result/std::is_invocable 对 __device__
  # operator() 失败（probe_inv6 S6 实证；直接调用表达式合法 S4/自定义 trait S7）——
  # cugraph functor 全 __device__ → prim 栈类型计算级联崩塌。C3（run2 前）只换
  # invoke_result×4；run2 后 is_invocable_v×2 漏网 = "no matching function for call to
  # object" 族主因（cast_edge_op_bool_to_integer::operator() enable_if 失活——
  # property_op_utils.cuh:99；intersection_op_result_type 偏特化失活——:61）。
  # 消费点全集：invoke_result×4（transform_reduce_v.cuh:166/property_op_utils.cuh:36,67/
  # kv_store.cuh:499）+ is_invocable_v×2（property_op_utils.cuh:61,99）。
  # cuda::std::invoke_result（cccl 自实现）不受累——负向断言保护。trait 定义于
  # cugraph_hczip_tuple_compat.h（force-include 全 TU）。
  python3 - "$CUGRAPH_CPP" <<'PYEOF'
import re, sys
root = sys.argv[1]
files = ["include/cugraph/prims/transform_reduce_v.cuh",
         "include/cugraph/prims/property_op_utils.cuh",
         "include/cugraph/prims/kv_store.cuh"]
pat_ir = re.compile(r'(?<!cuda::)std::invoke_result(_t)?')
pat_iq = re.compile(r'(?<!cuda::)std::is_invocable_v')
n_ir = n_iq = 0
for rel in files:
    p = root + "/" + rel
    t = open(p).read()
    t, n1 = pat_ir.subn(lambda m: 'cugraph::detail::device_invoke_result' + (m.group(1) or ''), t)
    t, n2 = pat_iq.subn('cugraph::detail::device_is_invocable_v', t)
    if n1 or n2:
        open(p, 'w').write(t)
    n_ir += n1; n_iq += n2
print(f"C3/C4 surgery: invoke_result={n_ir} is_invocable_v={n_iq} replaced")
if 0 < n_ir < 4 or 0 < n_iq < 2:
    sys.exit(f"FATAL: C3/C4 计数异常（ir={n_ir}, iq={n_iq}）——源结构已变，人工复核；0=幂等重跑")
PYEOF
  [ $? -eq 0 ] || { echo "FATAL: C3/C4 手术失败"; exit 1; }
  local ninv
  ninv=$(grep -rn "cugraph::detail::device_invoke_result\|cugraph::detail::device_is_invocable_v" "$CUGRAPH_CPP/include/cugraph/prims/" | wc -l)
  [ "$ninv" -ge 6 ] || { echo "FATAL: C3/C4 残留检查异常（$ninv < 6）"; exit 1; }

  # ---- C5/sssp：lambda 捕获局部 constexpr（EDG 宽/clang-htcc 严）----
  # sssp_impl.cuh:223 lambda [source_vertex] 引用局部 auto constexpr invalid_distance/
  # invalid_vertex（:215-216）未捕获——htcc/clang "cannot be implicitly captured in a
  # lambda with no capture-default"（EDG 上游宽松）。加捕获=语义不变（常值拷贝）。
  # 全文件唯一 [source_vertex] lambda（grep 实证）。
  local f5="$CUGRAPH_CPP/src/traversal/sssp_impl.cuh"
  sed -i 's/\[source_vertex\] __device__(auto v)/[source_vertex, invalid_distance, invalid_vertex] __device__(auto v)/' "$f5"
  local n5
  n5=$(grep -c 'invalid_distance, invalid_vertex' "$f5" || true)
  [ "$n5" -ge 1 ] || { echo "FATAL: C5 sssp 捕获手术未生效"; exit 1; }
  echo "[0] generated headers OK (span-overlay W2 + atomic-overlay E3/W5 + C1/C2/C3/C4/C5 surgery)"
}

# ---- 单 TU 编译 ----
compile_one() {
  local rel="$1"
  local flat=$(echo "$rel" | tr '/' '_'); flat=${flat%.cu}; flat=${flat%.cpp}
  local obj=$BUILD/obj/$flat.o log=$BUILD/logs/$flat.log
  [ -f "$obj" ] && [ "$obj" -nt "$CUGRAPH_CPP/$rel" ] && return 0   # 已编译且新于源码
  cd $CUGRAPH_CPP
  if [[ "$rel" == *.cu ]]; then
    $LIM nvcc $NVCC_FLAGS $DEF $FORCE_INC $INC -c "$rel" -o "$obj" > "$log" 2>&1
  else
    $LIM $CXX $CXX_FLAGS $DEF $FORCE_INC $INC -c "$rel" -o "$obj" > "$log" 2>&1
  fi
  local rc=$?
  cd $W
  return $rc
}
export -f compile_one
export BUILD CUGRAPH_CPP DEF FORCE_INC INC NVCC_FLAGS CXX_FLAGS LIM

run_set() {
  local listfile="$1"
  local total fail
  total=$(wc -l < "$listfile")
  echo "[*] compiling $total TUs (JOBS=$JOBS) ..."
  # 并行池；continue-on-error；结果写 build/logs/_summary.txt
  cat "$listfile" | xargs -P "$JOBS" -I{} bash -c '
    rel="{}"
    if compile_one "$rel"; then echo "OK $rel"; else echo "FAIL $rel"; fi
  ' > $BUILD/logs/_runResults.txt 2>&1
  grep -c '^OK' $BUILD/logs/_runResults.txt > /dev/null 2>&1
  local ok failn
  ok=$(grep -c '^OK' $BUILD/logs/_runResults.txt || true)
  failn=$(grep -c '^FAIL' $BUILD/logs/_runResults.txt || true)
  echo "[*] RESULT: OK=$ok FAIL=$failn / $total"
  echo "OK=$ok FAIL=$failn TOTAL=$total" > $BUILD/logs/_summary.txt
  if [ "$failn" -gt 0 ]; then
    echo "--- failures ---"
    grep '^FAIL' $BUILD/logs/_runResults.txt | head -40
    echo "--- first error lines per failing TU (up to 8 TUs) ---"
    grep '^FAIL' $BUILD/logs/_runResults.txt | head -8 | while read -r _ rel; do
      flat=$(echo "$rel" | tr '/' '_'); flat=${flat%.cu}; flat=${flat%.cpp}
      echo "== $rel =="
      grep -E "error" $BUILD/logs/$flat.log | head -5
    done
  fi
}

do_pilot() {
  cat > $BUILD/pilot_list.txt <<'EOF'
src/detail/utility_wrappers_32_common.cu
src/utilities/thrust_wrappers/fill.cu
src/structure/relabel_sg_v32_e32.cu
EOF
  run_set $BUILD/pilot_list.txt
}

do_link() {
  echo "[*] linking ..."
  local nobj=$(ls $BUILD/obj/*.o 2>/dev/null | wc -l)
  echo "    objects: $nobj"
  rm -f $BUILD/lib/libcugraph_sg.a
  ar rcs $BUILD/lib/libcugraph_sg.a $BUILD/obj/*.o
  echo "    libcugraph_sg.a: $(stat -c%s $BUILD/lib/libcugraph_sg.a) bytes"
  # libcugraph.so：单 .so 合并（common+sg+mtmg-sg）；shared library 容忍未定义符号
  # （graph_view_mg 之外的潜在缺口——上游自身亦 --allow-shlib-undefined）
  $LIM $CXX -shared -o $BUILD/libcugraph.so $BUILD/obj/*.o \
    -Wl,-soname,libcugraph.so $LDFLAGS \
    -Wl,-rpath,'$ORIGIN' -Wl,-rpath,'$ORIGIN/../..' -Wl,-rpath,$HPCC_PATH/lib64 \
    -Wl,-rpath,$RAFT_BUILD -Wl,-rpath,$RMM_REPO/build \
    > $BUILD/logs/link.log 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "    libcugraph.so: $(stat -c%s $BUILD/libcugraph.so) bytes"
  else
    echo "    LINK FAIL (rc=$rc) — see build/logs/link.log"
    grep -E "error|undefined" $BUILD/logs/link.log | head -20
  fi
  return $rc
}

case "$MODE" in
  pilot) gen_headers; do_pilot ;;
  all)   gen_headers; run_set "$W/sg_subset.txt" ;;
  list)  gen_headers; run_set "${2:?usage: $0 list <file>}" ;;
  link)  do_link ;;
  *) echo "usage: $0 [pilot|all|list <file>|link]"; exit 2 ;;
esac
