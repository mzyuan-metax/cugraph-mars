/*
 * cugraph_hczip_tuple_compat.h — M2 墙修复 W1（+E2 扩展）：hcThrust tuple 协议补齐。
 *
 * 背景（真机探针实证，2026-12-24）：
 *   - hcThrust（SDK thrust 端口，旧代际）**无任何 tuple 协议特化**：
 *     std::tuple_size / cuda::std::tuple_size 对 thrust::tuple 与
 *     thrust::detail::tuple_of_iterator_references（zip 解引用产物）均未定义
 *     （探针 probe_zip.cu / probe_get.cu）；
 *   - cccl-staged（CCCL 3.6）的 cuda::std::get **非 tuple-协议通用**（对带协议特化的
 *     自定义类型仍拒）；std::get 同理（仅 std::tuple/pair/array）；
 *   - 唯一可用访问面 = thrust::get<I>（探针实证）。
 *   消费面：
 *   a) cugraph 629 处 cuda::std::get< 中 zip-ref 消费点（graph_view_impl/coarsen_graph/
 *      remove_multi_edges/utility_wrappers compute_maximum_vertex_id lambda 等）；
 *   b) cuco detail/pair/traits.hpp is_cuda_std_pair_like 判据 = cuda::std::get<0/1> 可调用
 *      + cuda::std::tuple_size 定义 + ==2 → hcThrust 下 thrust::tuple 全判 false →
 *      open_addressing_ref_impl.cuh:1678 "hail mary" .first/.second 分支实例化硬 error
 *      （relabel 探针实证——NVIDIA 栈经 CCCL 集成 thrust 协议特化走 pair 分支）。
 *
 * 处置：为 thrust::tuple<Ts...> 与 thrust::detail::tuple_of_iterator_references<Ts...> 提供
 *   std/cuda::std 的 tuple_size/tuple_element 特化 + std/cuda::std::get 重载
 *   （get 转发 thrust::get——hcThrust 在位路径）。NVIDIA thrust 上游对 thrust::tuple
 *   做 std::tuple_size 特化 = 同模式先例。
 *
 * 使用：force-include（-include，经 build_cugraph.sh FORCE_INC）；shim 自含 include
 * （thrust/tuple.h + cuda/std/tuple），include 守护保证与 TU 后续 include 无冲突。
 */
#ifndef CUGRAPH_HCZIP_TUPLE_COMPAT_H
#define CUGRAPH_HCZIP_TUPLE_COMPAT_H

#include <thrust/tuple.h>
#include <thrust/pair.h>
#include <thrust/iterator/zip_iterator.h>
#include <cuda/std/tuple>
#include <cuda/std/utility>

#include <cstddef>
#include <iterator>
#include <type_traits>

namespace cuda {
namespace std {

// hcThrust thrust::tuple = 固定 10 参数设计（null_type 尾部填充）——
// thrust::tuple<int,int> 实为 tuple<int,int,null_type×8>（探针 probe_pair.cu 实证：
// sizeof...(Ts)=10 → tuple_size 必须计非 null_type 元素数，否则 cuco pair-like
// 判据 tuple_size==2 恒 false → "hail mary" .first/.second 分支硬 error）。
template <class... Ts>
struct tuple_non_null_count_impl : std::integral_constant<std::size_t, 0>
{
};
template <class T0, class... Rest>
struct tuple_non_null_count_impl<T0, Rest...>
  : std::integral_constant<std::size_t,
                           (std::is_same<T0, thrust::null_type>::value ? 0 : 1) +
                             tuple_non_null_count_impl<Rest...>::value>
{
};

// I-th 类型手动提取（hcThrust thrust::tuple 无 std::tuple_element 特化——探针实证；
// zip-ref 与 thrust::tuple 两族共用；null_type 填充在尾部→I<count 时按位提取正确）
template <std::size_t I, class T0, class... Rest>
struct zip_nth_type
{
  using type = T0;
};
template <std::size_t I, class T0, class T1, class... Rest>
struct zip_nth_type<I, T0, T1, Rest...>
{
  using type = typename zip_nth_type<I - 1, T1, Rest...>::type;
};

// ---- tuple 协议特化 1/2：thrust::tuple<Ts...>（E2：cuco pair-like 判据 + get 消费）----
template <class... Ts>
struct tuple_size<thrust::tuple<Ts...>>
  : std::integral_constant<std::size_t, tuple_non_null_count_impl<Ts...>::value>
{
};

template <std::size_t I, class... Ts>
struct tuple_element<I, thrust::tuple<Ts...>>
{
  using type = typename zip_nth_type<I, Ts...>::type;
};

// cuda::std::get 重载（cccl get 非协议通用——探针实证；限定名调用 cuda::std::get 命中）
template <std::size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(thrust::tuple<Ts...>& t) noexcept
{
  return thrust::get<I>(t);
}
template <std::size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(thrust::tuple<Ts...> const& t) noexcept
{
  return thrust::get<I>(t);
}

// ---- tuple 协议特化 2/2：hcThrust zip reference（W1）----
template <class... Ts>
struct tuple_size<thrust::detail::tuple_of_iterator_references<Ts...>>
  : std::integral_constant<std::size_t, sizeof...(Ts)>
{
};

template <std::size_t I, class... Ts>
struct tuple_element<I, thrust::detail::tuple_of_iterator_references<Ts...>>
{
  using iter_type = typename zip_nth_type<I, Ts...>::type;
  using type      = typename std::iterator_traits<iter_type>::reference;
};

template <std::size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(thrust::detail::tuple_of_iterator_references<Ts...>& t) noexcept
{
  return thrust::get<I>(t);
}
template <std::size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(thrust::detail::tuple_of_iterator_references<Ts...> const& t) noexcept
{
  return thrust::get<I>(t);
}

// ---- tuple 协议特化 3/2：thrust::pair<T0,T1>（hcThrust pair 无 cccl get 重载——
// cuda::std::get<0>(thrust::pair<...>) 消费面；上游 CCCL 3.x thrust::pair 与
// cuda::std::pair 统一故天然可用。vertex_frontier.cuh:907 等 16 TU 命中。）----
template <class T0, class T1>
struct tuple_size<thrust::pair<T0, T1>> : std::integral_constant<std::size_t, 2>
{
};

template <std::size_t I, class T0, class T1>
struct tuple_element<I, thrust::pair<T0, T1>>
{
  using type = std::conditional_t<I == 0, T0, T1>;
};

template <std::size_t I, class T0, class T1>
__host__ __device__ constexpr decltype(auto)
get(thrust::pair<T0, T1>& p) noexcept
{
  if constexpr (I == 0) return (p.first); else return (p.second);
}
template <std::size_t I, class T0, class T1>
__host__ __device__ constexpr decltype(auto)
get(thrust::pair<T0, T1> const& p) noexcept
{
  if constexpr (I == 0) return (p.first); else return (p.second);
}
template <std::size_t I, class T0, class T1>
__host__ __device__ constexpr decltype(auto)
get(thrust::pair<T0, T1>&& p) noexcept
{
  if constexpr (I == 0) return static_cast<T0&&>(p.first);
  else return static_cast<T1&&>(p.second);
}

}  // namespace std
}  // namespace cuda

// ---- std:: 协议特化 + get 重载（std::get on thrust::tuple/zip-ref 消费面；
//      NVIDIA thrust 对 thrust::tuple 做 std::tuple_size 特化 = 同模式先例）----
namespace std {

template <class... Ts>
struct tuple_size< ::thrust::tuple<Ts...>>
  : integral_constant<size_t, ::cuda::std::tuple_non_null_count_impl<Ts...>::value>
{
};

template <size_t I, class... Ts>
struct tuple_element<I, ::thrust::tuple<Ts...>>
{
  using type = typename ::cuda::std::tuple_element<I, ::thrust::tuple<Ts...>>::type;
};

template <size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(::thrust::tuple<Ts...>& t) noexcept
{
  return ::thrust::get<I>(t);
}
template <size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(::thrust::tuple<Ts...> const& t) noexcept
{
  return ::thrust::get<I>(t);
}

template <class... Ts>
struct tuple_size< ::thrust::detail::tuple_of_iterator_references<Ts...>>
  : integral_constant<size_t, sizeof...(Ts)>
{
};

template <size_t _Indx, class... Ts>
struct tuple_element<_Indx, ::thrust::detail::tuple_of_iterator_references<Ts...>>
{
  using type = typename ::cuda::std::tuple_element<_Indx,
                                                   ::thrust::detail::tuple_of_iterator_references<Ts...>>::type;
};

template <size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(::thrust::detail::tuple_of_iterator_references<Ts...>& t) noexcept
{
  return ::thrust::get<I>(t);
}
template <size_t I, class... Ts>
__host__ __device__ constexpr decltype(auto)
get(::thrust::detail::tuple_of_iterator_references<Ts...> const& t) noexcept
{
  return ::thrust::get<I>(t);
}

// thrust::pair 协议（std:: 面）
template <class T0, class T1>
struct tuple_size< ::thrust::pair<T0, T1>> : integral_constant<size_t, 2>
{
};

template <size_t I, class T0, class T1>
struct tuple_element<I, ::thrust::pair<T0, T1>>
{
  using type = typename ::cuda::std::tuple_element<I, ::thrust::pair<T0, T1>>::type;
};

template <size_t I, class T0, class T1>
__host__ __device__ constexpr decltype(auto)
get(::thrust::pair<T0, T1>& p) noexcept
{
  if constexpr (I == 0) return (p.first); else return (p.second);
}
template <size_t I, class T0, class T1>
__host__ __device__ constexpr decltype(auto)
get(::thrust::pair<T0, T1> const& p) noexcept
{
  if constexpr (I == 0) return (p.first); else return (p.second);
}
template <size_t I, class T0, class T1>
__host__ __device__ constexpr decltype(auto)
get(::thrust::pair<T0, T1>&& p) noexcept
{
  if constexpr (I == 0) return static_cast<T0&&>(p.first);
  else return static_cast<T1&&>(p.second);
}

}  // namespace std

// ---- W8：device functor invoke_result 等价 trait ----
// 实证（probe_inv5/6.cu 真机）：htcc + libstdc++ 11 下 std::invoke/std::invoke_result
// 对 __device__ operator() 失败（S6 "no matching function for call to 'invoke'"→
// invoke_result SFINAE 吞空→下游 "no type named 'type'" 级联）；直接调用表达式合法
// （S4 decltype 过）。cugraph functor 全 __device__ → prim 栈类型计算级联崩塌
// （121 FAIL 主因族）。等价 trait（S7 实证）替换 cugraph 4 处裸 std::invoke_result
// 消费点（build_cugraph.sh C3 手术；cuda::std::invoke_result 不受累——cccl 自实现）。
namespace cugraph {
namespace detail {

template <class F, class... Args>
struct device_invoke_result
{
  using type = decltype(cuda::std::declval<F&>()(cuda::std::declval<Args>()...));
};

template <class F, class... Args>
using device_invoke_result_t = typename device_invoke_result<F, Args...>::type;

// W8/C4：device-aware is_invocable——std::is_invocable 基于 std::invoke，htcc +
// libstdc++ 11 下对 __device__ functor 恒 false（probe_inv6 S6 同根）→ enable_if /
// 偏特化 SFINAE 静默失活 → "no matching function for call to object" /
// "no type named 'type'" 级联（cast_edge_op_bool_to_integer::operator() 等）。
// 直接调用表达式检测=device 上下文合法（probe S4/S7 实证）；host 上下文 false=现状
// 同构（device-only 函数 host 侧本就不被调用，逐上下文分歧无害）。
// run3/run4 教训：①参数包后不得再跟模板参数（"pack must be the last"）；②变参主模板
// +偏特化追加 void_t 实参="cannot be deduced"（检测表达式依赖 Args... 与实参匹配循环）。
// 可行结构：Args... 经 bundle 打包为单一类型参数（从 bundle 结构推断，无循环），
// 检测 void_t<...> 作 gate 的独立默认尾参（ill-formed → 偏特化不匹配 → 主模板 false，
// 干净 SFINAE）。
template <class... Ts>
struct device_args_bundle
{
};

template <class F, class B, class Enable = void>
struct device_is_invocable_gate : std::false_type
{
};
template <class F, class... Args>
struct device_is_invocable_gate<F, device_args_bundle<Args...>,
                                cuda::std::void_t<decltype(cuda::std::declval<F&>()(cuda::std::declval<Args>()...))>>
  : std::true_type
{
};

template <class F, class... Args>
struct device_is_invocable : device_is_invocable_gate<F, device_args_bundle<Args...>>
{
};
template <class F, class... Args>
inline constexpr bool device_is_invocable_v =
  device_is_invocable_gate<F, device_args_bundle<Args...>>::value;

}  // namespace detail
}  // namespace cugraph

#endif  // CUGRAPH_HCZIP_TUPLE_COMPAT_H