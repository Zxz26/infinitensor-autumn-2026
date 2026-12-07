# HANDOFF.md — 当前进度、权威数据与下一步

> **最后更新**：2026-12-07（北京时间）
> **当前状态**：昇腾 910B2 与沐曦 C500 已封板。天垓 150 已完成 Stage 2B-1 三仓接入和 64-token 冒烟，待主控审阅。原生基线见 §3.9，首轮端到端数据见 §3.11。

---

## 1. 六平台进度总览

| 平台 | 目录 | 状态 | 当前说明 |
| --- | --- | --- | --- |
| **华为昇腾（Ascend 910B2）** | `platforms/ascend/` | **已封板** | 全链路优化、9 场景泛化矩阵、Logits 验证与 2 轮独立审计全部通过，本地完整归档 |
| **天数智芯（Iluvatar）** | `platforms/iluvatar/` | **Stage 2B-1 已实测，待审阅** | 原生基线 §3.9，独立原型 §3.10，三仓接入、严格消融与正确性 §3.11 |
| **沐曦（MetaX）** | `platforms/metax/` | **已封板** | 六个 slot-9 算子、独立 worker 流，权威数据见 §3.8 |
| **摩尔线程（Moore）** | `platforms/moore/` | 待启动 | 目录已预建 |
| **海光（Hygon）** | `platforms/hygon/` | 待启动 | 目录已预建 |
| **英伟达（NVIDIA）** | — | 暂缓 | 独立算力审批慢，暂不阻塞国产平台推进 |

---

## 2. 昇腾 910B2 封板权威数据（单一事实源）

> **评测配置**：Ascend 910B2 1×64 GB，openEuler 24.03 `aarch64`，CANN `9.0.0`，PyTorch / `torch_npu 2.10.0`，`MiniCPM-V-2_6`（BF16），Paged KV Cache `64×256`，`prefix_caching=False`，`enable_graph=False`，`ignore_eos=True`，输入 `radar_final.png`（`1822×1314`），1 warmup + 5 次实测中位数。

### 2.1 固定基准与严格 0-九齿消融对比

| 版本 | 生成长度 | Total (ms) | TTFT (ms) | Decode (ms) | TPOT (ms/tok) | Decode 吞吐 (tok/s) | 相对基线 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **(A) 冻结 Baseline** | 64 tok | 1866.66 | 472.20 | 1118.90 | 17.76 | 56.31 | 1.00× |
| **(B) 严格 0-NT**（视觉融合+巨页+零同步，关九齿） | 64 tok | 1421.89 | 236.27 | 907.41 | 14.40 | 69.43 | 1.31× |
| **(C) 完整九齿终版（`dav-c220-vec`）** | 64 tok | **1396.65** | **236.12** | **885.29** | **14.05** | **71.16** | **Total 1.34× / TTFT 2.00× / Decode +26.4%** |
| **(A) 冻结 Baseline** | 128 tok | 2997.51 | 472.31 | 2253.05 | 17.74 | 56.37 | 1.00× |
| **(B) 严格 0-NT**（`INFINI_OPS_DISABLE_NINETOOTHED=1`） | 128 tok | 2337.18 | 236.76 | 1837.39 | 14.47 | 69.12 | 1.28× |
| **(C) 完整九齿终版（`dav-c220-vec`）** | 128 tok | **2303.71** | **236.67** | **1795.75** | **14.14** | **70.72** | **Total 1.30× / TTFT 2.00× / Decode +25.5%** |

- **严格 0-NT 下的纯九齿净收益**（`(B) → (C)`，关闭九齿后 0 个九齿核函数被调用）：64 tok 净省 **`-25.24 ms`**（Decode `-0.35 ms/tok`），128 tok 净省 **`-33.47 ms`**（Decode `-0.33 ms/tok`）。
- **单算子微基准代表增益（vs ACLNN, BF16）**：`RoPE T=1` **7.22×**（`27.07 → 3.75 µs`）、`FusedAddRmsNorm` **1.80×**、`SiluAndMul` **1.57×**、`Gelu none` **1.46×**、`Add` 较上游九齿 **4,675×**（实测带宽 `1,435 GB/s`）。

### 2.2 9 场景泛化评测矩阵（严格 0-NT vs 完整 NT，3 次中位数）

| 场景 | Total: 0-NT → NT (变化) | TPOT: 0-NT → NT (ms) | 总吞吐: 0-NT → NT (tok/s) |
| --- | --- | --- | --- |
| `1_square_448x448_64tok` (B=1) | `970.1 → 953.6 ms` (+1.70%) | `14.22 → 13.95` | `66.0 → 67.1` |
| `2_highres_1822x1314_64tok` (B=1) | `1417.6 → 1420.2 ms` (-0.18%) | `14.40 → 14.06` | `45.1 → 45.1` |
| `3_panoramic_2000x400_64tok` (B=1) | `1219.0 → 1217.5 ms` (+0.13%) | `14.30 → 13.95` | `52.5 → 52.6` |
| `4_multi_image_2imgs_64tok` (B=1) | `1552.0 → 1556.4 ms` (-0.28%) | `14.43 → 14.09` | `41.2 → 41.1` |
| `5_text_only_128tok` (B=1) | `1829.7 → 1783.6 ms` (+2.52%) | `14.19 → 13.84` | `70.0 → 71.8` |
| `6a_batch2_uniform_img_64tok` (B=2) | `1071.3 → 1019.6 ms` (**+4.83%**) | `15.04 → 14.22` | `119.5 → 125.5` |
| `6b_batch4_uniform_text_64tok` (B=4) | `1028.8 → 966.3 ms` (**+6.08%**) | `15.72 → 14.75` | `248.8 → 264.9`（Decode **271.2**） |
| `6c_batch2_hetero_text_64tok` (B=2) | `1226.5 → 1144.0 ms` (**+6.73%**) | `19.01 → 17.72` | `104.4 → 111.9` |
| `7_long_gen_highres_256tok` (B=1) | `4187.6 → 4128.5 ms` (+1.41%) | `14.42 → 14.09` | `61.1 → 62.0` |

> **关键结论**：Decode TPOT **9/9 全胜**；并发场景（`B=2/4`）端到端总耗时纯九齿净提速 **+4.83% ~ +6.73%**；高清单图场景（`2`/`4`）在严格 0-NT 对比下 TTFT 存在轻微波动，总耗时持平（`-0.2%` 内），纯 Decode 稳定领先 `0.34 ms/tok`。

### 2.3 正确性与两轮独立审计验证状态

- **赛题模型 `MiniCPM-V-2_6` Teacher-Forcing Logits**（对称 argmax/sampler + trace 长度校验，见 [minicpmv-logits-verify.json](platforms/ascend/results/minicpmv-logits-verify.json)）：
  - 图文 128-tok（`radar_final.png`）：100% 有限值，argmax 对齐 **`126/128`**，余弦相似度均值 **`0.999972`**（最低 `0.999113`），仅有的 2 处分歧均为 BF16 1-ULP 平局（`ref_margin = 0.25 / 0.0`）。
  - 纯文本 64-tok：argmax 对齐 **`63/64`**，余弦相似度均值 **`0.999968`**（最低 `0.999655`），唯一分歧 `ref_margin = 0.25`。
- **算子与回归全通过**：
  - 视觉 `FlashAttnWithKvcache` vs CPU FP32：BF16 `max_err = 0.000383`，FP16（`NT_ON` 与 `NT_OFF` 双路径）均 **`0.000069` PASS**。
  - 7 项 FP16 九齿算子 vs ACLNN 误差 `0.000000–0.000732` 全 PASS。
  - `Qwen2.5-0.5B` 静态 + 分页回归 **`42/42 PASS`**；`ninetoothed` 官方 `pytest test_ascendc_backend.py` **`2/2 PASS`**。
- **两轮独立代码审计全部闭环**：涵盖 FP16 打包类型与 `ACL_FLOAT16` 回退、RoPE `IsContiguous()` 校验、严格 0-NT 门控（含显式 slot-9）、`infer_engine.cpp` `is_contiguous()` 校验、视觉 FA 拒绝非空 `cache_seqlens`、`SiluAndMul` 前导维度校验、`WorkspacePool` Release 安全异常、`ccec` 缓存键指纹、`ascendc_vec.py` 非浮点 `cast` 与 `-inf` 常量安全回退、`dav-c220-mix` 幂等归一。

### 2.4 本地产物清单（均已 SHA-256 校验落盘）

- **昇腾三仓终版补丁（合计 4,416 行，`git diff --check` 零告警，`src/base/` 0 改动）**：
  - [ninetoothed-ascendc-vectorized.patch](platforms/ascend/patches/ninetoothed-ascendc-vectorized.patch)（1,700 行）
  - [infiniops-ascend-full.patch](platforms/ascend/patches/infiniops-ascend-full.patch)（2,611 行）
  - [infinilm-ascend-minicpmv-opt.patch](platforms/ascend/patches/infinilm-ascend-minicpmv-opt.patch)（105 行）
- **昇腾评测与校验 JSON**：
  - [minicpmv-baseline-ascend.json](platforms/ascend/results/minicpmv-baseline-ascend.json) · [minicpmv-ablation-nont-ascend.json](platforms/ascend/results/minicpmv-ablation-nont-ascend.json) · [minicpmv-opt-ascend.json](platforms/ascend/results/minicpmv-opt-ascend.json)
  - [minicpmv-logits-verify.json](platforms/ascend/results/minicpmv-logits-verify.json) · [gen-matrix-NT_ON.json](platforms/ascend/results/gen-matrix-NT_ON.json) · [gen-matrix-NT_OFF.json](platforms/ascend/results/gen-matrix-NT_OFF.json)
- **跨平台通用脚本**：
  - [bench-minicpmv-baseline.py](scripts/bench-minicpmv-baseline.py) · [bench-generalization-matrix.py](scripts/bench-generalization-matrix.py) · [verify-minicpmv-logits.py](scripts/verify-minicpmv-logits.py)

---

## 3. 沐曦 C500 封板数据与技术依据

### 3.1 环境与构建

单卡 C500，65,536 MiB，驱动 `3.9.35`，MACA `3.8.4.9`，mxcc `1.0.0 (890c70f3aa)`，架构 `xcore1000`。Ubuntu 24.04.1、Python 3.12.11、PyTorch `2.10.0+metax3.8.4.1`、Triton `3.6.0+metax3.8.4.1`，BF16 实测可用。InfiniLM 接受 `metax`，PyTorch 使用 `cuda`。源码、虚拟环境、权重、缓存及日志位于独立数据盘 `/data/infinitensor-metax`。

六仓均为 `CONTEXT.md` §3.2 的精确 SHA。InfiniCore 为聚合仓，RT、CCL（MCCL）、Ops、LM 均已完成 Release 构建和安装，NineToothed 0.26.0 已可编辑安装。Ops 使用 `WITH_METAX=ON`、`WITH_LINKED=ON`、`WITH_NINETOOTHED=OFF`。MiniCPM-V 分页 prefill/decode 使用上游对镜像 flash-attn 2.6.3 的链接实现。构建配置选用已有 provider，避开无关 MoE 依赖；通过 cu-bridge include、OpenMP/运行库链接和 LM 的 MACA include 解决构建兼容问题。业务源码补丁为零。该镜像应先导入 `torch` 再加载 InfiniLM，以避免进程退出时报 double free；三个通用脚本均已处理。基线进程映射库与 SDK 安装件、LM 打包件 SHA-256 均为 `3486558d1a1322adda872826e45c523bd55727357c7f7352d067ea5eefad54f2`。[环境、权重指纹和编译命令](platforms/metax/results/stage1-metax.json) · [Ops 构建配置](platforms/metax/results/metax-ops.json)

### 3.2 固定图文基准与正确性

ModelScope 的 `OpenBMB/MiniCPM-V-2_6` BF16，固定中文提示词与 `radar_final.png`，B=TP=1，Paged KV `64×256`，关闭 prefix cache 和 graph，忽略 EOS。两组各 1 次预热、5 次实测，表中各列均单独取中位数。TTFT 沿用昇腾脚本口径，计首个 engine step，不含图像预处理；Decode 分别含 63 和 127 步。[原始五轮、完整样例 token IDs](platforms/metax/results/minicpmv-baseline-metax.json)

| 输出 | Total (ms) | TTFT (ms) | Decode (ms) | TPOT (ms/tok) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 tok | 2191.62 | 1035.47 | 950.10 | 15.08 | 66.31 |
| 128 tok | 3151.73 | 1036.68 | 1910.57 | 15.04 | 66.47 |

同卡 PyTorch 参考使用 BF16、SDPA、单 beam、关闭采样、`repetition_penalty=1.0`；核对原始 logits argmax 与实际所选 token。两端的输入 token ID 和强制历史逐项一致，所有步 logits 有限。图文 702 个输入 token，强制历史下 argmax 与 sampler 均为 **126/128**，余弦均值 **0.999959**、最低 **0.999272**。自由生成从零基步 61 首次分歧；强制历史的分歧在步 61、73，参考前两名间隔分别为 0、0.125。纯文本 38 个输入 token，自由生成及强制历史均为 **64/64**，余弦均值 **0.999964**、最低 **0.999867**。官方容差待公布。[逐项对照](platforms/metax/results/minicpmv-logits-metax.json)

### 3.3 九齿通路与热点

- **Triton**：九齿 BF16 加法，tile=128、长度 1,027（含尾块），C500 上与 PyTorch 逐元素完全相等。
- **CUDA → mxcc**：九齿生成的原始 `.cu` 直接编译缺 `cuda_runtime.h`；加入 MACA cu-bridge 后，`using namespace nvcuda` 映射到未声明的 `mxmaca`。编译时注入空 namespace，并链接 `mcruntime` 和 `runtime_cu`，以 `--offload-arch=xcore1000` 构建，C++ 启动和回读 **1,027/1,027** 完全一致。九齿默认 CUDA JIT 在此镜像仍需要适配编译器发现。此证据限于 BF16 add。[九齿探针](scripts/metax/probe-add.py) · [C++ 启动校验](scripts/metax/check-add.cpp)
- **Profiler**：`mcTracer 3.8.4.9-00717f5` 已采到设备核、拷贝、运行时 API 及 MCTX 步边界。PyTorch profiler 枚举出 CPU/CUDA；PATH 中未发现 `mcprof`、`mctrace` 或 `nsys`。独立 trace 采用同一图文输入、4 tok，预热一次后取 1 个 prefill 和 3 个 decode step。[压缩原始 trace](platforms/metax/results/minicpmv-metax-mctracer.json.gz) · [复现入口](scripts/metax/profile-steps.py)
- **视觉**：`minicpmv_model.cpp` 将 paged 后端传入 `siglip_vision.cpp`，视觉 Attention 走两次 Gemm 与中间 Softmax。实测 prefill 最耗时的是视觉 patch 卷积 `ConvKernel`（429.29 ms），Softmax 核合计 118.81 ms；该次 trace 的 prefill step 为 1047.24 ms。
- **分页与带宽**：`paged_attn.cpp` 向 slot 16 的 flash-attn 传设备长度张量。3 个 decode step 各有 370 个设备核、38 次 `mcStreamSynchronize`，各仅 1 次 8 B D2H；轨迹未呈现每层一次的 D2H+同步对。按每 token 读取 14.138 GB 解码投影与 lm_head 权重估算，冻结的 64/128 tok 分别为 **937/940 GB/s**，约为本卡理论峰值 **1843.2 GB/s** 的 **51%**（设备报告 1.8 GHz、4096 bit、DDR）。仅计每步 113 个 GEMV 核，中位合计 9.386 ms，约 **1506 GB/s（82%）**。两者均为按权重字节推算的有效带宽；剩余时间包括其他设备核和调度。

在保留数据盘的实例上复现（首次重建按 §3.1 的构建配置，并从 ModelScope 获取同指纹权重）：

```bash
source /data/infinitensor-metax/env.sh
R=platforms/metax/results
python scripts/verify-minicpmv-logits.py dump_pytorch --device metax
python scripts/verify-minicpmv-logits.py compare_native --device metax --out "$R/minicpmv-logits-metax.json"
python scripts/bench-minicpmv-baseline.py --device metax --device-name 'MetaX C500 (1x64 GiB, MACA 3.8.4.9)' --out "$R/minicpmv-baseline-metax.json"
mcTracer --mctx --odname logs/replay-profile python scripts/metax/profile-steps.py
python scripts/metax/probe-add.py triton --out-dir build/probe-triton
python scripts/metax/probe-add.py cuda --out-dir build/cuda-src
echo 'namespace mxmaca {}' >build/cuda-src/compat.hpp
mxcc -x maca --offload-arch=xcore1000 -I"$MACA_PATH/tools/cu-bridge/include" -include build/cuda-src/compat.hpp -c build/cuda-src/stage1_add.cu -o build/cuda-src/add.o
mxcc -I"$MACA_PATH/include/mcr" scripts/metax/check-add.cpp build/cuda-src/add.o -L"$MACA_PATH/lib" -lmcruntime -lruntime_cu -o build/cuda-src/check-add
build/cuda-src/check-add
```

### 3.4 Stage 2A-1 离线 trace 与源码溯源

- **同步**。Decode step 5/6/7 各 38 次。Step 6 的 #1–8 跟随 8 次输入 H2D，#9–36 每层一次，均处于 split-KV combine 和 ATen transpose copy 两次提交之间，#37 等待 8 B token 回读，#38 为 worker 收尾。主机同步共 9.591 ms，与设备活动重叠 6.680 ms，窗口内 GPU 空闲 2.911 ms，其中逐层部分 2.822 ms。28 个 combine 结束到 transpose 启动的间隙合计 3.216 ms，与前一口径重叠。实际可省时间待对照实测。离线轨迹将逐层等待定位到 linked 调用边界，直接调用者见 §3.5 的实捕栈。[输入搬运顺序](https://github.com/InfiniTensor/InfiniLM/blob/3a630d18024f781d58450ada534c9318ac3c04f9/csrc/engine/infer_engine.cpp#L430-L437) · [H2D 与 D2H 等待](https://github.com/InfiniTensor/InfiniLM/blob/3a630d18024f781d58450ada534c9318ac3c04f9/csrc/runtime/runtime.cc#L343-L375) · [worker 收尾](https://github.com/InfiniTensor/InfiniLM/blob/3a630d18024f781d58450ada534c9318ac3c04f9/csrc/engine/rank_worker.cpp#L1045-L1047) · [分页提交](https://github.com/InfiniTensor/InfiniLM/blob/3a630d18024f781d58450ada534c9318ac3c04f9/csrc/layers/attention/backends/paged_attn.cpp#L81-L96) · [MetaX provider](https://github.com/InfiniTensor/InfiniOps/blob/3eceb3d2991e791591b841075ed169989fd1f16b/src/linked/torch/metax/ops/flash_attn_with_kvcache/flash_attn.cc#L35-L41) · [结果拷贝](https://github.com/InfiniTensor/InfiniOps/blob/3eceb3d2991e791591b841075ed169989fd1f16b/src/linked/torch/ops/flash_attn_with_kvcache.h#L155-L167)
- **热点**。Prefill 按两条设备轨的活动时长求和，Conv、mcBLAS GEMM、Softmax、Add、Copy 五族覆盖 95.22%。Decode 非 GEMV 首位为 FusedAddRmsNorm，56 次共 0.984 ms。运行 `python scripts/metax/analyze-mctracer.py` 可从 §3.3 压缩轨迹重建全部排名、114 条同步明细与设备时间并集。[解析脚本](scripts/metax/analyze-mctracer.py) · [结构化结果](platforms/metax/results/stage2a1-offline-metax.json)
- **九齿 CUDA**。元素核默认每块 256 线程、每线程一个元素；合作归约支持 warp shuffle 和共享内存；WMMA 路径用共享 tile，256 线程中仅首 warp 执行矩阵指令。通用元素核未见显式打包访存，C500 上目前仅 BF16 add 已验证。接入需放开 MetaX 构建条件、为目标算子生成并经 mxcc 编译 CUDA 源、适配 launch ABI 并注册 MetaX slot 9、保留原生回退和严格禁用开关。当前归约实现限末维 1024，MiniCPM-V 文本隐藏维 3584 还需整行归约与精度验证。[CUDA emitter](https://github.com/InfiniTensor/NineToothed/blob/4295e9c767805b619418f9ab8d0692f186772b1b/src/ninetoothed/backends/emitters/cuda.py) · [CMake 构建条件](https://github.com/InfiniTensor/InfiniOps/blob/3eceb3d2991e791591b841075ed169989fd1f16b/CMakeLists.txt#L424-L430) · [生成产物接入](https://github.com/InfiniTensor/InfiniOps/blob/3eceb3d2991e791591b841075ed169989fd1f16b/src/CMakeLists.txt#L200-L231) · [slot 与形状限制](https://github.com/InfiniTensor/InfiniOps/blob/3eceb3d2991e791591b841075ed169989fd1f16b/src/ninetoothed/ops/fused_add_rms_norm/fused_add_rms_norm.h#L17-L29)
- **视觉 FA**。SigLIP 已有非因果 dense 分支，Q/K/V 为 packed QKV 的 `[B,S,16,72]` 视图。视觉需独立选择 FA；K/V 传必填的 dense cache 参数，新增 K/V、长度与页表留空。D=72 满足公共接口的等宽、≤256、8 对齐及末维 stride=1 条件。MetaX slot 16 交由链接库执行，D=72、非连续外层 stride 和混排 padding 的语义及数值仍待同卡核验。[视觉入口](https://github.com/InfiniTensor/InfiniLM/blob/3a630d18024f781d58450ada534c9318ac3c04f9/csrc/models/minicpmv/siglip_vision.cpp#L215-L234) · [公共形状约束](https://github.com/InfiniTensor/InfiniOps/blob/3eceb3d2991e791591b841075ed169989fd1f16b/src/base/flash_attn_with_kvcache.h#L82-L144)

**冻结 trace 的 Top-6**。Prefill 取 step 4，Decode 取 step 6 并剔除 `b16gemvt*`，时间为该步内全部调用的累计值。

| Prefill 算子族 | 次数 | ms | Decode 非 GEMV 核 | 次数 | ms |
| --- | ---: | ---: | --- | ---: | ---: |
| ConvKernel | 1 | 429.293 | FusedAddRmsNorm | 56 | 0.983552 |
| mcBLAS GEMM | 283 | 286.258 | flash_fwd_splitkv_combine | 28 | 0.380416 |
| Softmax | 28 | 118.808 | SiluAndMul | 28 | 0.289280 |
| Add | 196 | 64.483 | flash_fwd_splitkv | 28 | 0.260864 |
| Copy | 142 | 37.296 | RotaryEmbedding | 28 | 0.239616 |
| Gelu | 27 | 15.090 | Add | 28 | 0.172544 |

### 3.5 Stage 2A-2 独立微基准

两 token 图文请求的 Decode 步实捕 38 栈。#9–36 全由沐曦 `flash_attn_2_cuda` 内的 `mcFlashAttn::SplitKvAccumulator::~SplitKvAccumulator()+0x17` 调用 `mcStreamSynchronize`。上层依次为 `run_flash_fwd`、`mha_fwd_kvcache`、InfiniOps linked slot 16，发生在 wrapper 拷回结果之前。其余 10 次由 InfiniLM `Runtime::syncStream` 发起。§3.4 的空闲预算仍需消融测量。[第 9 次完整 22 帧栈、17 组实测与逐轮数据](platforms/metax/results/stage2a2-microbench-metax.json)

同卡 BF16，GPU Event 计一次调用，预热 3 次、实测 9 次取中位数。表内误差为对 PyTorch 的全张量最大绝对差，顺序为原生 / CUDA / Triton。

| 算子与形状 | 单位 | 原生 slot 0 | 九齿 CUDA→mxcc | 九齿 Triton | 最大绝对差 |
| --- | --- | ---: | ---: | ---: | --- |
| Patch Conv `[10,3,448,448]`，1152 通道，核与步长 14 | ms | 395.786 | 119.658 | 1.903 | 三者均 0.03125 |
| FusedAddRmsNorm `[1,1,3584]` | µs | 77.568 | 117.760 | 69.888 | 三者均 0 |
| FusedAddRmsNorm `[702,3584]` | µs | 57.088 | 135.936 | 49.408 | 0.0078125 / 0.0078125 / 0.00390625 |
| Add `[10,1026,4304] + [4304]` | ms | 1.026 | 1.251 | 0.859 | 三者均 0 |
| Add `[10,1026,1152]` 同形残差 | ms | 0.219 | 0.429 | 0.308 | 三者均 0 |

- **卷积**。PyTorch BF16 `F.conv2d` 为 0.831 ms。两条九齿路径都计入 PyTorch patch 打包、九齿 GEMM + bias、恢复连续 NCHW 的耗时。CUDA 默认 WMMA 在 mxcc 下报 `undeclared identifier 'wmma'`，表中 CUDA 使用探针进程内的 `wmma=false` 调度。
- **归约**。原生原位更新，九齿将归一化值、舍入后的残差写入两个独立输出，所有残差逐元素相等。另用 mcTracer 各取 9 次独立 Decode 核，中位数为原生 **43.264 µs**、CUDA **58.368 µs**、Triton **8.704 µs**。CUDA 已生成 warp shuffle 和共享内存归约，仍慢于同场原生；向量化访存与输出写回值得单独验证。上述独立计时与 §3.4 模型内的 56 次调用采用不同测量条件。
- **视觉 FA**。`[10,1026,16,72]`、实际 stride `[3545856,3456,72,1]`，BF16、非因果、dense K/V、空长度与页表。slot 16 完整输出对同卡 SDPA 最大差 **0**，对 CPU FP32 **0.00117216**。每层 **0.783872 ms**，27 层等效 **21.164544 ms**，预热后独立调用实捕 **0 次** `mcStreamSynchronize`。此项覆盖等长无 mask 输入。

在 Stage 1 数据盘加载 `env.sh` 后执行 `bash scripts/metax/run-stage2a2.sh`。探针独立构建，链接库指纹与 §3.1 一致。实测 JSON 回传 SHA-256 为 `60d0ce2134ee741749709699982d6e80c05404bebe03d1357a202c7972273296`。[一键复现](scripts/metax/run-stage2a2.sh)

### 3.6 Stage 2B-1 九齿 Triton AOT 与算子原型

**纯 C++ AOT**。锁定九齿的 `backend="triton", caller="cuda"` 在 MACA 目标上报 `Triton AOT compiler did not produce C artifacts`。构建时用九齿 `lower` 生成 Triton，`triton.compile(ASTSource)` 导出 24,316 B 的 `mcfatbin`。独立 C++ 程序通过 `mcModuleLoadData → mcModuleGetFunction → mcModuleLaunchKernel` 启动 `c500_aot_add_kernel`。5 个 block，每块 4 warp × 64 线程，动态共享内存 0 B，传入三个 BF16 指针与两个空 scratch 指针。含尾块的 1,027/1,027 项位级一致，`ldd` 核验运行期零 Python/PyTorch 依赖。预热 5 次、取 31 次中位数，主机提交 2.908 µs，单发 GPU Event 区间 18.688 µs。

**BF16 原型**。以下均为独立进程内 GPU Event 单次调用，预热 3 次、9 次中位数。Add 与 Conv 列出各自最快的正确 tile。Conv 从原 NCHW 直接读 patch，用转置 GEMM 将结果连同 bias 直接写回连续 NCHW。

| 算子 | tile | 本轮 ms | §3.5 九齿 Triton ms | 对 PyTorch 最大绝对差 |
| --- | --- | ---: | ---: | ---: |
| 广播 Add，末维 4304 | 2048 | 0.151040 | 0.859 | 0 |
| 残差 Add，末维 1152 | 512，一维 | 0.092672 | 0.308 | 0 |
| Patch Conv | 64 × 64 × 32 | 0.954624 | 1.903 | 0.03125 |

**分页 Decode**。两核原型先对 32-token 分块执行 GQA 注意力，再按各块最大值重标定、合并。四组均通过乱序页表、有效长度原位变化与 FP32 参考检查。下表使用非默认 worker stream；28 层列按单层中位数乘 28。默认流、四核对照与逐轮耗时见 JSON。

| B / 有效长度 | 九齿两核 ms/层 | 28 层等效 ms | 最大绝对差 | 原生 splits=0 / 1 ms/层 |
| --- | ---: | ---: | ---: | ---: |
| 1 / 702 | 0.122880 | 3.441 | 0.000585 | 0.145920 / 0.218880 |
| 1 / 1024 | 0.159744 | 4.473 | 0.000571 | 0.144896 / 0.259840 |
| 4 / 702 | 0.279808 | 7.835 | 0.000646 | 0.148480 / 0.218624 |
| 4 / 1024 | 0.313344 | 8.774 | 0.000615 | 0.148480 / 0.261888 |

独立钩子对每种形状各捕获 3 次预热后的调用。两核原型每次 0 次 `mcStreamSynchronize`；原生 slot 16 的 `num_splits=0/1` 在 worker stream 每次均同步 1 次，24 栈均命中 `SplitKvAccumulator` 析构。默认流两种设置均为 0 次，显式同步正对照均命中。单卡微基准中只有 B=1、L=702 的九齿两核快于原生自动分拆，模型端收益待消融。

在 §3.1 环境加载 `env.sh` 后执行 `bash scripts/metax/run-stage2b1.sh`。生产库 SHA-256 与 §3.1 一致。结果文件回传 SHA-256 为 `df92c3501efca65d19de6afb9ffe6e97601c528aaac26e2ca1f1bc307e307c5a`，8 份源码与复现脚本逐份核验通过。[实测 JSON](platforms/metax/results/stage2b1-proto-metax.json) · [复现入口](scripts/metax/run-stage2b1.sh)

### 3.7 Stage 2B-2A 接入里程碑

六个生产算子和视觉 FA 首次端到端通过。试验默认流把 Decode 同步由 38 次降为 10 次，但另一 worker 排入 180 ms 回调时，本 worker 排空由 0.0081 ms 增至 180.0822 ms。正式版本保留独立 worker 流。RoPE 因候选慢于原生回退 slot 0。[上轮原始数据与双线程探针结果](platforms/metax/results/stage2b2a-smoke-metax.json)

### 3.8 Stage 2B-2B 权威封板数据（已封板）

**固定基准**。沿用 §3.1 的同卡 BF16 权重和 radar 输入，B=TP=1，分页 KV 64×256，关闭 graph 和 prefix cache，忽略 EOS。每组 1 次预热、5 次实测，各列分别取中位数。两组终版均使用视觉 FA slot 16。

| 版本 | 长度 tok | Total ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s | Total 相对基线 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原生冻结 | 64 | 2191.62 | 1035.47 | 950.10 | 15.08 | 66.31 | 1.00× |
| B 严格 0-NT | 64 | 1933.45 | 757.55 | 953.57 | 15.14 | 66.07 | 1.13× |
| C 完整九齿 | 64 | 1451.75 | 284.39 | 945.80 | 15.01 | 66.61 | 1.51× |
| A 原生冻结 | 128 | 3151.73 | 1036.68 | 1910.57 | 15.04 | 66.47 | 1.00× |
| B 严格 0-NT | 128 | 2859.61 | 748.61 | 1904.91 | 15.00 | 66.67 | 1.10× |
| C 完整九齿 | 128 | 2402.39 | 286.00 | 1896.40 | 14.93 | 66.97 | 1.31× |

[冻结基线](platforms/metax/results/minicpmv-baseline-metax.json) · [严格 0-NT](platforms/metax/results/minicpmv-ablation-nont-metax.json) · [完整终版](platforms/metax/results/minicpmv-opt-metax.json)

**九场景矩阵**。与昇腾使用同一脚本，分页 KV 128×256，最大并发 4，各场景 1 次预热、3 次实测。下表按 OFF → ON 列示。

| 场景 | Total ms | Total 降幅 | TPOT ms | 总吞吐 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1_square_448x448_64tok | 1058.00 → 1011.10 | +4.43% | 15.08 → 15.13 | 60.49 → 63.30 |
| 2_highres_1822x1314_64tok | 1898.36 → 1430.41 | +24.65% | 15.02 → 15.02 | 33.71 → 44.74 |
| 3_panoramic_2000x400_64tok | 1502.99 → 1220.34 | +18.81% | 15.00 → 14.99 | 42.58 → 52.44 |
| 4_multi_image_2imgs_64tok | 2167.97 → 1544.41 | +28.76% | 15.00 → 15.00 | 29.52 → 41.44 |
| 5_text_only_128tok | 1923.38 → 1951.27 | -1.45% | 14.99 → 15.20 | 66.55 → 65.60 |
| 6a_batch2_uniform_img_64tok | 1262.26 → 1122.09 | +11.10% | 16.88 → 16.15 | 101.41 → 114.07 |
| 6b_batch4_uniform_text_64tok | 1089.61 → 1020.07 | +6.38% | 16.85 → 15.73 | 234.95 → 250.96 |
| 6c_batch2_hetero_text_64tok | 1082.90 → 1010.02 | +6.73% | 16.88 → 15.73 | 118.20 → 126.73 |
| 7_long_gen_highres_256tok | 4829.07 → 4383.32 | +9.23% | 15.08 → 15.27 | 53.01 → 58.40 |

总耗时 8/9 胜，TPOT 4/9 胜。[OFF 全部样例](platforms/metax/results/gen-matrix-NT_OFF.json) · [ON 全部样例](platforms/metax/results/gen-matrix-NT_ON.json)

**单算子**。末维单位步长及广播步长编译为常量。形状、行距和卷积图像步长保持运行期 i64，对齐快路径同时校验指针对齐和动态参数的整除条件。以下为 BF16、GPU Event 单次调用、3 次预热及 9 次实测中位数。FP16 与完整逐轮样本见 JSON。

| 算子 / 形状 | 上轮 slot 9 ms | 终版 slot 9 ms | 本轮原生 ms |
| --- | ---: | ---: | ---: |
| Patch Conv | 4.95206 | 1.00480 | 428.42520 |
| 广播 Add | 0.66125 | 0.21786 | 0.83174 |
| 残差 Add | 0.09856 | 0.09395 | 0.17331 |
| RMSNorm B=1 | 0.02765 | 0.03251 | 0.03328 |
| RMSNorm B=4 | 原生回退 | 0.03174 | 0.03226 |
| SiluAndMul B=1 | 0.02099 | 0.02022 | 0.02611 |
| SiluAndMul B=4 | 原生回退 | 0.02125 | 0.02816 |
| Gelu none | 0.25267 | 0.26522 | 0.56038 |
| LayerNorm | 0.03098 | 0.03123 | 0.03610 |

准入 A/B 共 54 组，两种 dtype、双地址精度和耗时均通过。派发与同进程消融共 56 组。RMSNorm、SiluAndMul 放开 1–4 行。两者的 702 行 Prefill 和 10260×1152 的视觉 LayerNorm 在候选实测中慢于原生，继续回退。

**Teacher-forcing**。同一提示 ID、同一 token 历史，两侧 argmax 与实际 sampler 分别核对，所有步 logits 有限。步号从 0 起计。

| 参考 | 场景 | argmax | sampler | 余弦均值 / 最低 | 自由生成首次分歧 |
| --- | --- | ---: | ---: | ---: | ---: |
| NT_ON_vs_PyTorch | radar_128 | 127/128 | 127/128 | 0.999949 / 0.998362 | 73 |
| NT_ON_vs_PyTorch | text_64 | 64/64 | 64/64 | 0.999967 / 0.999840 | 完全一致 |
| NT_ON_vs_NT_OFF | radar_128 | 126/128 | 126/128 | 0.999978 / 0.999529 | 61 |
| NT_ON_vs_NT_OFF | text_64 | 64/64 | 64/64 | 0.999979 / 0.999913 | 完全一致 |

[完整 token IDs 与分歧步 logits 指标](platforms/metax/results/minicpmv-logits-verify-metax.json)

**mcTracer 与库指纹**。每组含两次 4-token 生成。OFF 全程 0 个九齿调用。ON 全程设备核计数为 conv 2、bias_aligned 172、add 110、gelu 54、layer 2、rms_decode 336、silu 168。独立 1-token 算子日志显示，radar 输入在模型内打包为 `[10,3,14,14364]`，输出为 `[10,1152,1,1026]`。该形状命中通用九齿卷积；1.005 ms 为 `[10,3,448,448]` 对齐快路径的独立计时。ON 的三个测量 Decode 步同步次数为 38/38/38。安装件、LM 打包件及两次固定基准实际映射的 Ops SHA-256 均为 `0cca01311c23682d1ec3252c931829bd844d6374ef04fd6dfc29ab76bc25a48b`。

[全部算子、trace 与产物指纹](platforms/metax/results/stage2b2b-summary-metax.json) · [NineToothed 补丁](platforms/metax/patches/ninetoothed-metax-triton-aot.patch) · [InfiniOps 补丁](platforms/metax/patches/infiniops-metax-full.patch) · [InfiniLM 补丁](platforms/metax/patches/infinilm-metax-minicpmv-opt.patch)

### 3.9 天数智芯天垓 150 · Stage 1 原生基线

BI-V150 32 GiB，IX-ML / Corex / 驱动 5.0.0，Python 3.12.11，PyTorch 2.10.0，Triton 3.2.0。六仓沿用锁定 SHA。四个权重分片及雷达图 SHA-256 与沐曦一致。InfiniOps 以 Release 构建，启用 Iluvatar 原生 slot 0，关闭 NineToothed、linked 与 torch；补齐 Argmax、LayerNorm 平台注册与 Argmax 的 Release 错误检查。InfiniLM 实际映射、安装件与打包件 SHA-256 同为 `fd709f77f89deb3f3d45524e8b1ba40c9e1a1e486b77bf0ff44dc27d7e199258`。[原生补丁](platforms/iluvatar/patches/stage1-baseline-iluvatar.patch) · [算子清单](platforms/iluvatar/results/iluvatar-ops.json)

雷达图文输入 702 token，Paged KV 64×256，单卡、关闭 prefix cache 和 graph、忽略 EOS。每档 1 次预热、5 次正式测量，表中为中位数。

| 输出 token | 端到端 ms | TTFT ms | TPOT ms | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 5041.72 | 2412.67 | 37.74 | 26.50 |
| 128 | 7493.62 | 2413.71 | 37.83 | 26.43 |

同卡 PyTorch BF16 Teacher-Forcing 的 argmax 与 sampler 均为图文 126/128、文本 64/64。余弦均值 / 最低值分别为 0.999958 / 0.999307、0.999961 / 0.999607，全部 logits 有限。图文自由生成首次分歧在第 40 步（从 0 计，参考 top-2 同分），文本完全一致。[逐轮基准](platforms/iluvatar/results/minicpmv-baseline-iluvatar.json) · [完整 token 与分歧](platforms/iluvatar/results/minicpmv-logits-iluvatar.json)

九齿 0.26.0 的 Triton JIT、Corex 纯 C++ 加载 Triton ELF64 `.cubin`、CUDA emitter 经 Corex clang++ 编译三条路径均通过 1027/1027 BF16 尾块加法。Triton target 为 cuda/71、warp 64，Corex 编译目标为 `ivcore11`。

短 trace 记录一次预热后的 1 Prefill + 3 Decode。Prefill 前六族依次为 Conv 864.75、Softmax 514.84、ixBLAS GEMM 412.86、PagedAttentionPrefill 407.77、Add 153.39、Copy 114.99 ms。SigLIP 走 GEMM–Softmax–GEMM；LLM 走原生分页注意力。Decode 的线性投影由 ixBLAS GEMM 和 split 合并实现；扣除两者后，前三步均值最高的六项为 SplitKvCta 6.73、FusedAddRmsNorm 0.40、RoPE 0.34、SplitKvCombine 0.24、Add 0.20、ReshapeAndCacheFlash 0.20 ms/步。流同步计数为 24 / 10 / 10 / 10。按每 token 读取 14.138 GB 权重估算，64/128 档有效带宽 374.61 / 373.72 GB/s，约为驱动参数推算峰值 819.2 GB/s 的 45.7% / 45.6%。[诊断、逐步热点与复现命令](platforms/iluvatar/results/stage1-iluvatar.json) · [探测脚本](scripts/iluvatar/)

### 3.10 天数智芯 Stage 2A · 动态 AOT 与独立算子原型

Corex Triton 3.2.0 接收 `ASTSource(fn, signature, constants=..., attrs=...)`。签名与常量均以参数名为键。九齿 BF16 广播 Add 的三个长度保留运行期 i64，三个步长按 1/0/1 特化。Corex 默认整除提示为 4；将 `AttrsDescriptor.property_values["tt.divisibility"]` 设为 16，以原函数参数下标填写 `arg_properties["tt.divisibility"]` 并调用 `_init_slots()`，TTIR 实证接受 16 字节指针对齐及可选的长度整除提示。ELF64 cubin 入口为 3 指针 + 3 个 i64，无隐藏 scratch 指针，4 warp × 64 线程。独立 C++ 用两组同时存活的地址验证普通版 1027/2053、长度 16 整除版 1040/2080，共 8/8 次逐位通过，尾后哨兵均完好。

BI-V150 单卡 BF16，GPU Event 各 3 次预热、9 次正式测量，以下均为单次中位数。速度比为同场原生 slot 0 / 九齿。视觉原生包含布局搬运及 GEMM–Softmax–GEMM；分页主计时包含恢复输出布局，固定形状的索引图在计时前准备。

| 算子与形状 | 原生 ms | 九齿 ms | PyTorch ms | 加速比 | 九齿全张量最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conv 真实打包 14×14364 | 810.967 | 1.212 | 0.618 | 668.85× | 0.03125 |
| Conv 方形 448×448 | 810.310 | 1.198 | 0.532 | 676.13× | 0.03125 |
| SigLIP 非因果 FA，单层 | 21.308 | 14.664 | 8.054 | 1.45× | 0.000133 |
| 分页因果 Prefill，702 token，单层 | 13.657 | 13.914 | 0.179 | 0.98× | 0.0021425 |

两种卷积均以 64×64×16 最快，从原 NCHW 直接读写，在核内按输出通道加 bias。视觉 FA 的最快 tile 为 64×32，27 层等效 395.93 ms；分页 Prefill 为 389.59 ms / 28 层。卷积误差对同卡 BF16 PyTorch，注意力误差对完整 CPU FP32 SDPA。Corex 的 constexpr dtype 逻辑或需要在探针进程内等价改写为 if/elif。

| Decode B / 有效长度 | 原生 ms/层 | 九齿单核 ms/层 | 九齿两核 ms/层 | 两核等效 ms/28 层 | 两核加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 702 | 0.725 | 0.570 | 0.167 | 4.666 | 4.35× |
| 1 / 1024 | 1.053 | 0.570 | 0.167 | 4.672 | 6.31× |
| 4 / 702 | 0.730 | 0.572 | 0.381 | 10.677 | 1.91× |
| 4 / 1024 | 1.062 | 0.572 | 0.369 | 10.319 | 2.88× |

Split-KV 按物理页保存一份标量 LSE，各 head 的状态沿通道仅写一次。四组均覆盖乱序页表、原地址修改有效长度及重新计算的 FP32 参考。§3.9 的 6.97 ms 是模型 B=1 的 28 层设备核累计；本表单层含独立 slot 调用开销。模型内净收益仍待端到端消融。

| 向量 / 归约 | 形状顺序 | 加速比（按形状顺序） | 九齿最大绝对误差 |
| --- | --- | --- | ---: |
| Add | 10260×4304 广播 / 10260×1152 残差 | 2.53× / 0.98× | 0 |
| FusedAddRmsNorm | 1 / 4 / 702 行，宽 3584 | 1.12× / 1.10× / 2.04× | 0.00390625，残差全等 |
| SiluAndMul | 1 / 4 / 702 行，输出宽 18944 | 1.32× / 1.48× / 1.49× | 0 |
| Gelu none | 10260×4304 | 0.86× | 0 |
| LayerNorm | 10260×1152 / 64×3584 | 1.55× / 2.19× | 0.00390625 |
| RotaryEmbedding | 1 token，28Q / 4KV，D=128 | 1.46× | 0 |

生产库指纹与 §3.9 一致。原型止于微基准；完整 JSON 含各候选 tile、逐轮计时、双参考误差、C++ 链接依赖与二进制指纹。[实测数据](platforms/iluvatar/results/stage2a-proto-iluvatar.json) · [一键复现](scripts/iluvatar/run-stage2a.sh)

### 3.11 天数智芯 Stage 2B-1 · Corex Triton AOT 与首轮 64-token 验证

同卡、同权重、同一 radar 图文请求，Paged KV 64×256，关闭前缀缓存与 Graph，固定输出 64 token。下表取 1 次热身后 3 次重复的中位数。两个进程的安装件、LM 打包件和运行映射 SHA-256 均为 `ca5d45517e7eaf704cc48e8428bcea8b88ff47c7ae632a6e22ab8b436d81d047`。

| 派发 | 总耗时 ms | TTFT ms | TPOT ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| NT_OFF | 5064.71 | 2427.93 | 37.70 | 26.53 |
| NT_ON | 3239.65 | 952.67 | 32.33 | 30.93 |

| BF16 独立调用，GPU Event | 原生 ms | slot 9 ms | 最大绝对误差（CPU FP32） |
| --- | ---: | ---: | ---: |
| 分页因果 Prefill，702 token，Q 行距 4608 | 13.6543 | 0.5283 | 0.00230 |
| Split-KV Decode，B=1、L=702 | 0.7249 | 0.0581 | 0.000097 |
| SigLIP 视觉 FA，10×1026×16×72 | 21.3042 | 13.5983 | 0.000147 |

分页核在设备侧按 tile 读标量页号。Prefill 采用 64×64、因果上界与动态 Q 行距。Decode 采用四路 Split-KV，每个 head、每个 split 写一份 LSE，worker 按上下文和流复用暂存区。双 dtype、双地址回归覆盖乱序页表、异长 batch 和原位变化的有效长度。Decode 派发范围为 B∈{1,2,4}、逻辑长度上界 702–1500。38 token 回退原生。图文路径上，残差 Add、FusedAddRmsNorm、SiluAndMul、1152 维 LayerNorm 与 Prefill RoPE 同样保留原生。

Kineto 的 NT_OFF 全段九齿调用为 0。NT_ON 的 Prefill 命中卷积 1、视觉 FA / 广播 Add / Gelu 各 27、分页 FA 28、LayerNorm 1 次。三个 Decode 步中，Split、Merge、RoPE 各命中 28 次/步，开关两侧均为 10 次流同步/步。Corex Triton 3.2 AOT 的 4 项 Release 测试通过，覆盖纯 C++ 并发首用、动态步长及启动契约。对同卡 BF16 PyTorch，图文 128 步 teacher-forced argmax 与 sampler 各匹配 127 步，最小余弦 0.999038，自由贪心首次分歧 step 61；纯文本各匹配 64/64，最小余弦 0.999607。两例 logits 全部有限。

结果 JSON 的 SHA-256 为 `69010364ea99616f3a601254514b3c836c4cc51e83a328b48906d5293c603053`，内含逐样本计时、token IDs、Kineto 计数与三补丁指纹。复现时使用 Ops 补丁内的 `tests/iluvatar/ops.json` 构建及 `tests/iluvatar/run.sh` 回归。[实测结果](platforms/iluvatar/results/stage2b1-smoke-iluvatar.json) · [NineToothed](platforms/iluvatar/patches/ninetoothed-iluvatar-triton-aot.patch) · [InfiniOps](platforms/iluvatar/patches/infiniops-iluvatar-full.patch) · [InfiniLM](platforms/iluvatar/patches/infinilm-iluvatar-minicpmv-opt.patch)

## 4. 遗留问题与待确认项

1. **上游视觉 Padding Mask（已知上游行为，非昇腾专属）**：`InfiniLM` 上游 `siglip_vision.cpp` 与 `resampler.cpp` 在混排不同长度图像切片时未构造 `tgt_sizes` 有效 key mask，padding 位置会参与 softmax。目前保持与上游一致；若后续跨平台发现混排精度问题，可在 `InfiniLM` 公共层统一修复并对比 PyTorch。
2. **官方评判细则待发布**：最终 PR 截止时间、性能计分公式、官方基准输入集与容差阈值需关注官网更新。
3. **算力券余额与实例状态**：
   - 昇腾实例已关机，终版产物已校验并归档至本地。
   - 沐曦 Stage 2B-2B 终版三仓补丁与六份结果已校验回传，可关机停表。

---

## 5. 下一步任务（Phase 4）

- [x] **沐曦已封板**：主控已复核 §3.8 的三仓补丁、实测形状护栏、消融与正确性数据。
- [ ] **P4-4 起草中期报告（截止 2026-12-25 24:00）**：在 `reports/` 中整理昇腾 + 第二平台的技术方案、对比数据与正确性证据，并准备 `HONOR_CODE.md` / `REFERENCE.md` 草稿。

---

## 6. 近期里程碑

- **2026-12-01**：在昇腾 910B2 锁定六仓库最新上游主分支，打通 `InfiniLM` 静态/分页推理（Qwen2.5 42/42 PASS）与九齿 AscendC 官方测试（2/2 PASS）。
- **2026-12-02**：补齐昇腾视觉 3 算子，正式锁定子题 2 `MiniCPM-V-2_6` 并冻结 Baseline；完成 `msprof` 热点剖析、九齿 AscendC 48 核向量化 + `dav-c220-vec` 纯 AIVEC 升级、8 算子零接口接入、视觉 FlashAttention + 2 MB 巨页修复、零同步分页解码与 FP16/多并发泛化加固。
- **2026-12-03**：闭环两轮独立交叉审计（13 项修复与加固全 PASS）、补齐 `MiniCPM-V-2_6` Teacher-Forcing Logits 验证与严格 0-NT 归因消融，昇腾平台正式封板；完成本地目录规范化整理，并将上下文文档重构为 `AGENTS.md` + `CONTEXT.md` + `HANDOFF.md` 三文件架构。
