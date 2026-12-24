# DEPS.md — cugraph-mars 依赖清单（单一事实源）

> C++/Python 混合项目依赖清单。精确版本锁定；安装脚本 `mars/scripts/install_deps.sh`
> （离线感知）。上游原有依赖清单（python/*/pyproject.toml、cpp/CMakeLists.txt）
> 保留原位（源码原始结构），本文件为 Mars 移植交付面的依赖事实源。

## 运行时依赖（wheel 安装面）

| 依赖 | 版本 | 来源 | 说明 |
|---|---|---|---|
| Python | 3.12（cp312） | 系统/conda | wheel 标签 cp312 |
| cupy | 14.3.0+cupy14.3.0.hpcc3.10.2.6 | [cupy-mars](https://github.com/mzyuan-metax/cupy-mars) | cupy 数组通道（`import cupy`）；依赖 cuda-pathfinder==1.*,>=1.3.4 |
| cuda-pathfinder | 1.10.1 | cupy 依赖 | 纯 Python |
| numpy | 2.2.6 | 通用 | cupy/pylibcugraph 数组 dtype |
| networkx | 3.7 | 通用 | 验证参考实现（非运行时硬依赖） |
| scipy | 1.17.1 | 通用 | networkx pagerank/hits 参考路径依赖（验证用） |

## 随 wheel 打包的原生库（pylibcugraph/_libs/）

| 库 | 大小 | 来源 | 说明 |
|---|---|---|---|
| libcugraph.so | ~90MB | 本仓构建（build_libcugraph.sh） | sg 子集 104/191 TU；SONAME=libcugraph.so；RUNPATH $ORIGIN |
| libcugraph_mars_capi.so | ~276KB | 本仓构建（build_m4_capi.sh） | C ABI shim；extern template 调 libcugraph.so |
| _librmm.so | ~1MB | [rmm-mars](https://github.com/mzyuan-metax/rmm-mars)（librmm.so 副本） | RAPIDS SONAME 约定（带下划线）；NEEDED libruntime_cu |
| libcuda.so.1 | 16KB | rmm-mars platform-build 产物 | cu driver API 外观库（导出 cuGetProcAddress[_v2]）；cccl driver_api 运行期 dlopen |
| libruntime_cu.so | 系统 | /opt/hpcc（ldconfig） | hc_runtime 兼容运行时（平台级，不打包） |

## 编译期依赖（构建 libcugraph/shim 时；仓外资产）

| 依赖 | 版本/来源 | 说明 |
|---|---|---|
| CCCL | 3.6（cccl-staged） | thrust/cub/libcudacxx（含供应商 Mars 补丁） |
| raft | 26.12.00（[raft-mars](https://github.com/mzyuan-metax/raft-mars) 头+gen） | 基座原语（core/util/random + sparse 子集） |
| rmm | 26.12.00（[rmm-mars](https://github.com/mzyuan-metax/rmm-mars) 头+gen） | GPU 内存管理 |
| cuco | NVIDIA/cuCollections（rapids-cmake 26.12 钉版 + M1 手术包 overlay） | 哈希表原语 |
| rapids-logger / spdlog | 26.12 线 | 日志 |
| dlpack | 头文件 | utils 互操作（上游 get_dlpack.cmake 同源） |
| htcc / cu-bridge | HTHPCC SDK 3.10.2.6（/opt/hpcc + fa-cudir） | 编译链 nvcc→cucc→htcc |
| Cython | 3.3.2 | pylibcugraph 绑定编译（构建期） |
| g++ | 系统（11+） | pyx 生成 C++ 宿主编译 + .so 链接 |

## 环境变量（部署标准设置）

| 变量 | 值 | 说明 |
|---|---|---|
| `CUPY_HPCC_INCLUDE_PATH` | `$CUDA_HOME/include`（cu-bridge 头目录） | cupy-mars 必须设置（core.pyx 无默认值） |
| `CUDA_VISIBLE_DEVICES` | 目标 GPU 序号 | 设备选择（单 GPU 场景） |
| `LD_LIBRARY_PATH` | `/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib` | 平台库（libruntime_cu 经 ldconfig 亦可） |

## 不依赖（诚实定界）

- cudf / pylibcudf（D5 未启动）；dask-cuda / dask-cudf / raft-dask（D2）；
  ucxx（D1）；cuvs（spectral/HNSW 剔除）；cuda-bindings 直接依赖（D4，rmm-mars
  替身层解决）；nvcomp（cugraph 无引用）。