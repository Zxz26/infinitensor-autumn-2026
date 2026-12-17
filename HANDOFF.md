# HANDOFF.md — 当前进度、权威数据与下一步

> **最后更新**：2026-12-17（北京时间）
> **当前状态**。六大平台 Stage 2B-2 均**已封板**；海光 BW1000（带图 8 点 **`+89.3`**、纯文本 **`+13.6`**、全量 MMLU `|Δacc|=0.1496 pp`）、天数智芯 BI-V150（`--tp 2` 带图 8 点 **`+136.2`**、纯文本 **`+90.4`**、全量 MMLU `|Δacc|=0.1139 pp`）、沐曦 C500（`--tp 1` 带图 8 点 **`+96.7`**、纯文本 **`+23.0`**、全量 MMLU `|Δacc|=0.1211 pp`）、华为昇腾 910B2（`--tp 1` 带图 8 点 **`+25.8`**、纯文本 **`+0.2`**、全量 MMLU `|Δacc|=0.1638 pp`）、摩尔线程 MTT S4000（`--tp 1` 带图 8 点 **`+152.0`**、纯文本 **`+87.5`**、全量 MMLU `|Δacc|=0.0285 pp`）及 NVIDIA L20 六平台均已完成基于官方指定版本（`4295e9c7`/`c81cd471`/`aad7f151`）的**终版冲分、PR 级重构与全量验收**，详见 §4。

---

## 1. 六平台进度总览

| 平台 | 目录 | 状态 | 当前说明 |
| --- | --- | --- | --- |
| **华为昇腾（Ascend 910B2）** | `platforms/ascend/` | **官方终版已验收** | 2×910B2（64 GB/卡，CANN `9.0.0`），PR 级三仓重构 + 8 个 slot-9 AscendC 算子（实测 910B2 零倒挂护栏定型）+ `siglip_vision.cpp` 视觉 FA，`--tp 1` 带图 8 点 **`+25.8`**、纯文本 8 点 **`+0.2`**（Decode `+2.9`）、全量 57 学科 MMLU `|Δacc|=0.1638 pp` PASS（§2、§4） |
| **天数智芯（Iluvatar）** | `platforms/iluvatar/` | **官方终版已验收** | BI-V150（2×32 GB，`ivcore11`），PR 级三仓重构 + 7 个 slot-9 算子（含 TP=1/2 通用分页注意力与动态 `ScratchPool`），`--tp 2` 带图 8 点 **`+136.2`**、纯文本 8 点 **`+90.4`**、全量 57 学科 MMLU `|Δacc|=0.1139 pp` PASS（§3.11、§4） |
| **沐曦（MetaX）** | `platforms/metax/` | **官方终版已验收** | 曦云 C500（64 GB，`xcore1000`, MACA `3.8.4.9`），PR 级三仓重构 + 8 个 slot-9 算子（含 Split-KV Paged Decode、3D 融合 RoPE、6D 钳位偏置 Conv、2D `div16` SiluAndMul），`--tp 1` 带图 8 点 **`+96.7`**、纯文本 8 点 **`+23.0`**、全量 57 学科 MMLU `|Δacc|=0.1211 pp` PASS（§3.8、§4） |
| **摩尔线程（Moore）** | `platforms/moore/` | **官方终版已验收** | MTT S4000（1×48 GB，`mp_22`, MUSA `5.2.0`），PR 级三仓重构 + 7 个 slot-9 算子（`B=16/S=2048` 零倒挂护栏定型 + 动态常驻 `ScratchPool`），`--tp 1` 带图 8 点 **`+152.0`**、纯文本 8 点 **`+87.5`**、全量 57 学科 MMLU `|Δacc|=0.0285 pp` PASS（§3.14、§4） |
| **海光（Hygon）** | `platforms/hygon/` | **官方终版已验收** | BW1000（`gfx936`），7 个 slot-9 算子（24 核），官方带图 8 点 **`+89.3`**、纯文本 8 点 **`+13.6`**、全量 57 学科 MMLU `|Δacc|=0.1496 pp` PASS（§3.20、§4） |
| **英伟达（NVIDIA）** | `platforms/nvidia/` | **官方终版已验收** | L20 单卡 `sm_89`、TP=1，四个 slot-9 算子，带图 8 点 **+80.1**、纯文本 **+1.3**、全量 MMLU **\|Δacc\|=0.0356 pp** PASS（§4）。A100 Stage 2B-2 见 §3.17。 |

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

### 3.11 天数智芯 Stage 2B-2 权威封板数据（已封板）

> **评测配置**：Iluvatar BI-V150 1×32 GiB，Corex 5.0.0，Triton 3.2.0（`cuda/71`, warp 64, `ivcore11`, ELF64 cubin），`MiniCPM-V-2_6`（BF16），B=TP=1，关闭 `prefix_caching` 和 `enable_graph`，`ignore_eos=True`。安装件、LM 打包件与实际运行映射 `libinfiniops.so` SHA-256 三者均为 `69bda37f922f92540e20172294001c03aff50399978bbbe3667bea72acef5840`，`InfiniOps/src/base/` 零改动。

**固定基准与严格 0-NT 消融**（`radar_final.png`，Paged KV `64×256`，每档 1 次预热 + 5 次实测中位数）：

| 版本 | 长度 tok | Total ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s | Total 相对基线 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A 原生冻结 | 64 | 5041.72 | 2412.67 | 2377.52 | 37.74 | 26.50 | 1.00× |
| B 严格 0-NT（`INFINI_OPS_DISABLE_NINETOOTHED=1`） | 64 | 5066.42 | 2427.19 | 2380.06 | 37.78 | 26.47 | 1.00× |
| C 完整九齿终版 | 64 | **3249.80** | **943.39** | **2057.32** | **32.66** | **30.62** | **Total 1.55× / TTFT 2.56× / Decode +15.5%** |
| A 原生冻结 | 128 | 7493.62 | 2413.71 | 4804.92 | 37.83 | 26.43 | 1.00× |
| B 严格 0-NT（`INFINI_OPS_DISABLE_NINETOOTHED=1`） | 128 | 7512.95 | 2437.70 | 4810.54 | 37.88 | 26.40 | 1.00× |
| C 完整九齿终版 | 128 | **5330.11** | **947.02** | **4116.26** | **32.41** | **30.85** | **Total 1.41× / TTFT 2.55× / Decode +16.7%** |

- **严格 0-NT 纯九齿净收益**（`(B) → (C)`，关闭九齿后全程 0 个九齿核调用）：64 tok 净省 **`-1816.62 ms`**（**1.56×**，TTFT `-1483.80 ms`、Decode `-322.74 ms`），128 tok 净省 **`-2182.84 ms`**（**1.41×**，TTFT `-1490.68 ms`、Decode `-694.28 ms`）。
- [冻结基线](platforms/iluvatar/results/minicpmv-baseline-iluvatar.json) · [严格 0-NT](platforms/iluvatar/results/minicpmv-ablation-nont-iluvatar.json) · [完整终版](platforms/iluvatar/results/minicpmv-opt-iluvatar.json)

**9 场景泛化评测矩阵**（与昇腾、沐曦使用同一脚本，默认分页 KV `128×256`，最大并发 4，各场景 1 次预热 + 3 次实测中位数，0 OOM；按 OFF → ON 列示）：

| 场景 | Total ms | Total 降幅 | TPOT ms | 总吞吐 tok/s |
| --- | ---: | ---: | ---: | ---: |
| `1_square_448x448_64tok` (B=1) | `2361.75 → 2230.25` | **+5.57%** | `32.75 → 32.49` | `27.10 → 28.70` |
| `2_highres_1822x1314_64tok` (B=1) | `5105.98 → 3278.11` | **+35.80%** | `38.20 → 32.88` | `12.53 → 19.52` |
| `3_panoramic_2000x400_64tok` (B=1) | `3777.37 → 2799.28` | **+25.89%** | `35.61 → 32.96` | `16.94 → 22.86` |
| `4_multi_image_2imgs_64tok` (B=1) | `6126.97 → 3597.97` | **+41.28%** | `39.90 → 32.86` | `10.45 → 17.79` |
| `5_text_only_128tok` (B=1) | `4156.46 → 4136.16` | **+0.49%** | `32.41 → 32.25` | `30.80 → 30.95` |
| `6a_batch2_uniform_img_64tok` (B=2) | `2662.61 → 2385.68` | **+10.40%** | `34.02 → 33.32` | `48.07 → 53.65` |
| `6b_batch4_uniform_text_64tok` (B=4) | `2278.85 → 2273.65` | **+0.23%** | `34.97 → 34.88` | `112.34 → 112.59` |
| `6c_batch2_hetero_text_64tok` (B=2) | `2118.60 → 2121.54` | `-0.14%` | `32.97 → 33.02` | `60.42 → 60.33` |
| `7_long_gen_highres_256tok` (B=1) | `12568.82 → 9508.94` | **+24.35%** | `38.68 → 32.57` | `20.37 → 26.92` |

> **关键结论**：总耗时 **8/9 胜**、TPOT **8/9 胜**；唯一 `-0.14%`（2.9 ms）持平的 `6c` 为极短文本异长并发（序列长度 < 128 未进 Split-KV Decode）。[OFF 全部样例](platforms/iluvatar/results/gen-matrix-NT_OFF.json) · [ON 全部样例](platforms/iluvatar/results/gen-matrix-NT_ON.json)

**单算子终版 A/B 与审计加固**（BF16，GPU Event 单次调用，3 预热 + 9 实测中位数；FP16 与双地址样本全 PASS，见汇总 JSON）：

| 算子 / 代表形状 | 原生 slot 0 ms | 终版 slot 9 ms | 加速比 | 最终零倒挂护栏摘要 |
| --- | ---: | ---: | ---: | --- |
| Patch Conv `[10,3,14,14364]` / `[1,3,448,448]` / `oc=70` | `810.94 / 81.98 / 2.36` | `2.257 / 0.284 / 0.096` | **359× / 288× / 24.6×** | `N>=1, C*kh*kw>=72`, 任意 `oc`（1D 钳位偏置零越界） |
| 广播 Add `1024×1152` / `10260×4304` | `0.0607 / 2.0037` | `0.0580 / 1.7618` | **1.05× / 1.14×** | `dim(-1)%16==0, >=1152`, `1179648<=numel<=2147475456` |
| Gelu (`none`) `32×4304` / `10260×4304` | `0.0091 / 0.4676` | `0.0074 / 0.4160` | **1.23× / 1.12×** | 连续 `mode=="none"`, `numel>=131072` |
| LayerNorm `32 / 64 / 128 / 192 × 3584` | `0.0210..0.0243` | `0.0139..0.0218` | **1.51×..1.12×** | `dim(-1)==3584`, `32<=m<=192`（256 边缘持平已剔除） |
| RoPE packed(4608) `B=1 / 2 / 4` (`28+4` & `32`) | `0.0114..0.0119` | `0.0089..0.0095` | **1.25×..1.29×** | `1<=B<=4`, 3D 动态 `token_stride`, Q+K 紧邻单核融合 |
| 视觉 Dense FA `B=1,2,10 × S=512,1024,1026` | `0.949..21.293` | `0.383..13.788` | **1.46×..3.07×** | `B>=1, S>=256`, `16×72`, `stride(1)=3456/1152`, 16B 对齐 |
| Paged Prefill `[702]` / `[1400]` / `[702,702,644]` | `13.66 / 53.29 / 38.03` | `0.528 / 1.876 / 1.702` | **25.9× / 28.4× / 22.4×** | `64<=total<=4096`, `cu_seqlens` 连续校验 |
| Paged Decode `B=1,4 × L=128..2048` | `0.137..2.152` | `0.055..0.140` | **1.87×..21.3×** | `B∈{1,2,4}`, `128<=bound<=4096`, `block_table/seqlens` 连续 + `b>4` 抛错 |

- **审计修复与单测全闭环**：完成 4 处隐患与 2 处细节修复（`conv` 1D 钳位偏置零越界、分页注意力 `IsContiguous()` 与 `b>4` 容量抛错、`iluvatar_aot.hpp` & `scratch()` 空上下文 `cudaFree(0)` 兜底、`test_iluvatar_aot.py` 清理 `maca→corex`、`siglip_vision.cpp` 静态缓存 slot-9 探测并保留运行期 `INFINI_OPS_DISABLE_NINETOOTHED`）。`NineToothed/tests/test_iluvatar_aot.py` **5/5 PASS**；`InfiniOps/tests/iluvatar/run.sh` 全 PASS（68 组护栏与消融、56 组 A/B 100% 胜出、36 组 Vision、32 组 Prefill、96 组 Decode）。原生保留项（残差 `Add`、`FusedAddRmsNorm`、`SiluAndMul`、`1152` 维 `LayerNorm`、Prefill RoPE、短序列 Decode `<128`）继续保持原生 slot 0。

**Teacher-Forcing Logits 终验**（同提示 ID 与强制历史，对称 argmax/sampler 校验，所有步 logits 100% 有限，步号从 0 计）：

| 参考 | 场景 | argmax | sampler | 余弦均值 / 最低 | 自由生成首次分歧 |
| --- | --- | ---: | ---: | ---: | ---: |
| `NT_ON_vs_PyTorch` | `radar_128` | **127/128** | **127/128** | `0.999962 / 0.999038` | 61 |
| `NT_ON_vs_PyTorch` | `text_64` | **64/64** | **64/64** | `0.999961 / 0.999607` | 完全一致 |
| `NT_ON_vs_NT_OFF` | `radar_128` | **127/128** | **127/128** | `0.999962 / 0.998169` | 40 |
| `NT_ON_vs_NT_OFF` | `text_64` | **64/64** | **64/64** | `1.000000 / 1.000000` | 完全一致 |

[完整 token IDs 与分歧步指标](platforms/iluvatar/results/minicpmv-logits-verify-iluvatar.json)

**Kineto 短 trace 与终版产物清单**（均已 SHA-256 校验落盘，`git diff --check` 零告警，`src/base/` 0 改动）：
- `NT_OFF` 全程 **0 次**九齿调用；`NT_ON` 命中 **476 次**九齿核（Prefill：`conv` 1、`vision` 27、`bias_aligned` 140、`gelu` 27、`layer` 1、`prefill` 28；Decode 3 步：`split`/`merge`/`rope` 各 28 次/步），两侧 Decode 流同步均为 **`10 次/步`**。
- **三仓终版补丁（合计 3,000 行）**：
  - [ninetoothed-iluvatar-triton-aot.patch](platforms/iluvatar/patches/ninetoothed-iluvatar-triton-aot.patch)（481 行）
  - [infiniops-iluvatar-full.patch](platforms/iluvatar/patches/infiniops-iluvatar-full.patch)（2,453 行）
  - [infinilm-iluvatar-minicpmv-opt.patch](platforms/iluvatar/patches/infinilm-iluvatar-minicpmv-opt.patch)（66 行）
- **终版结果汇总**：[stage2b2-summary-iluvatar.json](platforms/iluvatar/results/stage2b2-summary-iluvatar.json)

### 3.12 摩尔线程 MTT S4000 · Stage 1 原生基线与九齿摸底

MTT S4000 48 GiB（`49,152 MiB`，计算能力 `2.2` / `mp_22`，56 MP，`warpSize=128`，24 MiB L2，Samsung GDDR6 `16000 Mbps × 384-bit` = 理论峰值 **`768.0 GB/s`**），驱动 `5.2.0-server`，MUSA SDK / `mcc 5.2.0`（`clang 14.0.0`），Ubuntu 22.04.5，Python `3.10.12`，PyTorch `2.11.0.post1`（`CXX11_ABI=1`），`torch_musa 2.11.0.post1+b431668`，Triton `3.2.0`（`mtgpu` 后端），BF16 原生 `matmul` 实测可用。`InfiniLM` 与 PyTorch 均使用设备参数 `"musa"`；全部源码、环境、缓存与权重置于 50 GB 数据盘 `/root/autodl-tmp/infinitensor-moore`（剩余 35 GB）。

六仓严格对齐 `CONTEXT.md` §3.2 锁定 SHA，四个权重分片及 `radar_final.png` 的 SHA-256 与昇腾、沐曦、天数智芯完全一致。容器无 `vllm` / `mate`，`InfiniOps` 以 Release 构建（`WITH_CPU=ON`、`WITH_MOORE=ON`、`WITH_NINETOOTHED/LINKED/TORCH=OFF`，`_GLIBCXX_USE_CXX11_ABI=1`）；最小原生基线补丁（206 行，`src/base/` 0 改动）仅补齐 Moore 原生 slot 0 的 `Argmax`、`LayerNorm`、`FlashAttnVarlenFunc` 头文件注册及 `Argmax` Release 错误检查。`InfiniLM` 实际运行映射、SDK 安装件与 Python 打包件 `libinfiniops.so` SHA-256 三者同为 `e6d1be8603a224e160551d1b6d572722211a7dea5bd99f05ba18785322f6c803`。[原生基线补丁](platforms/moore/patches/stage1-baseline-moore.patch) · [算子清单](platforms/moore/results/moore-ops.json)

雷达图文输入 702 token，Paged KV `64×256`，单卡、关闭 `prefix_caching` 和 `enable_graph`、`ignore_eos=True`。每档 1 次预热、5 次正式测量，下表为中位数：

| 输出 token | Total (ms) | Preproc (ms) | TTFT (ms) | Decode (ms) | TPOT (ms/tok) | Decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 10586.74 | 217.05 | 5242.30 | 5124.42 | 81.34 | 12.29 |
| 128 | 16002.29 | 220.17 | 5218.29 | 10569.52 | 83.22 | 12.02 |

同卡 PyTorch（`musa`，BF16，`repetition_penalty=1.0`）Teacher-Forcing 对照全部步 logits 100% 有限：图文 `radar_128` 的 argmax 与 sampler 均为 **`127/128`**，余弦均值 / 最低值为 **`0.999959 / 0.999163`**（自由生成与强制历史唯一分歧在零基步 61，`ref_margin=0.0` 平局）；纯文本 `text_64` 的 argmax 与 sampler 均为 **`63/64`**，余弦均值 / 最低值为 **`0.999964 / 0.999818`**（唯一分歧在步 35，`ref_margin=0.0` 平局）。[冻结基线](platforms/moore/results/minicpmv-baseline-moore.json) · [Logits 逐项对照](platforms/moore/results/minicpmv-logits-moore.json)

- **九齿三路探针（`n=1027` 含尾块 BF16 加法，全部 `1027/1027` 位级精确一致）**：
  1. **Triton JIT**：Triton `mtgpu/driver.py` 在 `main.c` 中生成 C++ 函数式强转 `MUresult(status)`，导出 `CC=g++` 后直接通过；上游 `NineToothed 0.26.0` `targets.py` 默认 `generic` 仅允许 `cuda` 张量，且仅预置 `moore-threads-mtt-s5000`（`musa-31`, `jit`），Stage 2 需新增 `moore-threads-mtt-s4000`（`musa-22`, 含 `aot`）。
  2. **纯 C++ MUSA Driver AOT**：Triton 编译产出 `9,104 B` ELF64 DYN `.mubin`（target `musa/22`、`warp_size=128`、`4 warps = 512 threads`、`shared=0`），独立 C++ 程序通过 `muModuleLoadData → muModuleGetFunction → muLaunchKernel` 零 Python/PyTorch 依赖直接启动通过。
  3. **CUDA Emitter → `mcc`**：SDK 自带 `musify-text` 缺失 `ahocorapy` 依赖不可用；对未修改 `.cu` 采用 4 个单行转发头（`cuda_{runtime,fp16,bf16,fp8}.h → musa_*.h`）与 `compat.hpp`（`__nv_bfloat16 → __mt_bfloat16` + 空 `namespace nvcuda`），经 `mcc -x musa --offload-arch=mp_22 -O3 -fPIC` 编译链接 `libmusart` 纯 C++ 运行通过。
- **MUSA Kineto 逐核热点与架构瓶颈（1 Prefill + 3 Decode）**：
  - MUSA 5.2.0 异步模式下 MUPTI 按驱动命令包合并时间戳（同包多核共享起止时间）；联合无扰异步轨迹（取真实 `wall_ms` 与同步耗时）与 `MUSA_LAUNCH_BLOCKING=1` 逐核轨迹（0 重叠核对，Prefill 核总和 `5144.52 ms`、Decode 核总和 `78.16–78.21 ms`）校准：
  - **Prefill Top-6（覆盖 97.75%）**：`ConvKernel` `2131.12 ms`（`41.43%`）、`SoftmaxInfinilmKernel` `1234.15 ms`（`23.99%`，27 层未融合 SigLIP + 1 层 Resampler）、`AddKernel` `526.12 ms`（`10.23%`）、`CopyKernel` `487.98 ms`（`9.49%`）、`muBLAS GEMM` `360.94 ms`（`7.02%`）、`PagedAttentionPrefillWarpGlobalKernel` `288.60 ms`（`5.61%`）。
  - **Decode 非投影 Top-6（剔除 113 次 `muBLAS GEMM/GEMV` 均值 `32.62 ms/步`）**：`PagedAttentionInfinilmDecodeWarpKernel` **`41.82 ms/步`**（占整步 GPU 时间 **`53.50%`**）、`FusedAddRmsNorm` `1.18 ms`、`RotaryEmbedding` `1.08 ms`、`ReshapeAndCacheFlash` `0.51 ms`、`Add` `0.48 ms`、`SiluAndMul` `0.41 ms`。
  - **关键根因与带宽**：`siglip_vision.cpp` 因 `PAGED_ATTN` 走未融合 `Copy + Gemm + Softmax + Gemm + Copy`；LLM Decode 命中 Moore 原生 slot 8 `PagedAttentionInfinilmDecodeWarpKernel<<<grid, 32>>>`，**既无 Split-KV（仅 28 个 block 跑在 56 个 MP 上），又只启动 32 线程跑在 `warpSize=128` 的 MUSA 硬件 warp 上（75% 通道闲置）**。按每 token 读取 `14.138 GB` 权重计，纯 `muBLAS GEMV` 有效带宽达 **`433.43 GB/s`（峰值 `56.44%`）**，但被 `41.82 ms/步` 的 Decode Attention 拖累后端到端有效带宽仅为 **`173.81 / 169.88 GB/s`（`22.63% / 22.12%`）**。每步 `musaStreamSynchronize` 计数为 `24 / 10 / 10 / 10`（因 8 B 非锁页 D2H `musaMemcpyAsync` 先在主机侧排空流耗时 `5169.8 / 75.7–76.0 ms`，后续显式流同步仅 `0.038 / 0.010 ms`）。[Stage 1 诊断与复现命令](platforms/moore/results/stage1-moore.json) · [探测脚本](scripts/moore/)

### 3.13 摩尔线程 MTT S4000 · Stage 2A 动态 AOT 契约与五大金矿原型微基准

**`mtgpu` Triton 3.2.0 动态 AOT 契约（`musa/22`, `warp_size=128`）**：
- `triton.compile(ASTSource(fn, signature, constants=..., attrs=...))` 在 **`unset CC`**（无需 `CC=g++`）下直接产出 `6,720 B` ELF64 `.mubin`（`2 warps × 128 = 256 threads`, `shared=0`）。`AttrsDescriptor` 默认 `tt.divisibility=16`，设 `arg_properties["tt.divisibility"]` + `_init_slots()` 在 TTIR 精确生效（`div16=3 / 6`）；LLIR 入口为 `define mtgpu_kernel void @mt_dynamic_kernel(ptr addrspace(1) %0..%2, i64 %3..%5)`，**0 个隐藏尾部指针**。
- 独立纯 C++ 驱动（`-lmusa`，`ldd` 零 `libpython`/`libtorch`）在两组同时存活设备地址上验证非对齐尾块（`1027/2053`）与 16 整除版（`1040/2080`）共 **8/8 逐位通过**，尾后哨兵 `0xffff` 完好。
- **两大关键后端发现**：① `_EXP_INPUT` 在 `mtgpu` Triton 3.2.0 同样触发 `or` 编译报错（本阶段在探针进程内存内局部 shim 为 `if/elif`，不动源码）；② **`en_wmma=True`（默认 `False`）是 `mp_22` BF16 `tl.dot` 的关键加速开关**（`1152×10260×588` GEMM 从 `4.707 ms / err=0.03125` 降至 **`1.182 ms / err=0.00000`**，提速 **4.0×**，SMEM 仅 `16.6 KiB << 72 KiB`）。

**五大金矿原型微基准**（MTT S4000 BF16，MUSA GPU Event，3 warmup + 9 repeats 中位数，通过 `CXX11_ABI=1` 独立 pybind11 harness 经 MUSA Driver 直接启动 `.mubin`；生产 `libinfiniops.so` 指纹与 §3.12 完全一致未改动）：

| 金矿 / 算子与形状 | 原生 ms | 九齿最优 ms | PyTorch ms | 加速比 | 九齿最大绝对误差 | 最优配置摘要 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **金矿 2** Patch Conv `10×3×14×14364`（打包） | 2130.761 | **7.446** | 1.636 | **286.16×** | 0.03125 | 循环外提直连 `128×64×32, nw=4, wmma`（6D 视图 `9.899 ms`） |
| **金矿 2** Patch Conv `10×3×448×448`（方形） | 2130.040 | **8.107** | 1.335 | **262.74×** | 0.03125 | 循环外提直连 `128×64×32, nw=4, wmma`（6D 视图 `10.537 ms`） |
| **金矿 3** SigLIP 视觉非因果 FA（单层 / 27L） | 49.114 / 1326.1 | **13.385 / 361.4** | 2.127 / 57.4 | **3.67×** | 0.000126 | 直连指针 `128×32, nw=4, wmma`（4D 自动 tile `36.19 ms`） |
| **金矿 3** LLM 分页因果 Prefill `[702]`（单层 / 28L） | 10.027 / 280.8 | **0.988 / 27.7** | 0.410 / 11.5 | **10.15×** | 0.00230 | 标量 `page_id`, `128×32, nw=4, ns=2, wmma` |
| **金矿 3** LLM 分页因果 Prefill `[38,400,264]`（单层 / 28L） | 4.821 / 135.0 | **0.900 / 25.2** | 0.648 / 18.1 | **5.36×** | 0.00215 | 标量 `page_id`, `128×32, nw=4, ns=1, wmma` |

**金矿 1（头号瓶颈）：标量页表 Tile-Level Split-KV Paged Decode**（对比原生 slot 8 `PagedAttentionInfinilmDecodeWarpKernel`，全部通过乱序页表与原位修改 `cache_seqlens` 双重 FP32 SDPA 校验，`err <= 0.000312`）：

| Decode `B / L` | 原生 slot 8 ms/层 (28L) | 九齿 S4 / S8 / S16 ms/层 | 最优 28L 等效 ms | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| `1 / 128` | `0.2953 (8.27)` | `0.0880 / 0.0898 / 0.1002` | **2.47** (S4) | **3.35×** |
| `1 / 702` | `1.3564 (37.98)` | `0.1255 / 0.1026 / 0.1035` | **2.87** (S8) | **13.23×** |
| `1 / 1024` | `1.9521 (54.66)` | `0.1472 / 0.1127 / 0.1080` | **3.02** (S16) | **18.08×** |
| `1 / 2048` | `3.8448 (107.65)` | `0.2209 / 0.1489 / 0.1306` | **3.66** (S16) | **29.45×** |
| `4 / 128` | `0.2942 (8.24)` | `0.0966 / 0.1056 / 0.1133` | **2.70** (S4) | **3.05×** |
| `4 / 702` | `1.3578 (38.02)` | `0.1867 / 0.1660 / 0.1534` | **4.30** (S16) | **8.85×** |
| `4 / 1024` | `1.9555 (54.75)` | `0.2264 / 0.1977 / 0.1887` | **5.28** (S16) | **10.36×** |
| `4 / 2048` | `3.8568 (107.99)` | `0.3752 / 0.3106 / 0.2687` | **7.52** (S16) | **14.35×** |

**金矿 4 & 5（`Add` 1D vs 2D 与高频向量/归约 A/B，BF16）**：

| 算子 | 形状 | 原生 ms | 九齿最优 ms | 加速比 | 最大绝对误差 | 关键发现 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Add` 广播 | `10260×4304 + 4304` | 7.6040 | **2.1372** | **3.56×** | 0 | 直连行 `2048_nw1`（2.14 ms）> 1D flat `2048_nw1`（2.49 ms）> 2D tile（3.09 ms） |
| `Add` 残差 | `10260×1152` | 0.2546 | **0.1545** | **1.65×** | 0 | 1D `4096_nw4` 追平 PyTorch `0.1557 ms`；2D tile `1.228 ms` 倒挂勿用 |
| `Add` Decode 残差 | `1×3584` | 0.0800 | 0.0804 | 1.00× | 0 | 持平（受 ~80 µs MUSA Event 底噪主导），Stage 2B 保持原生 |
| `SiluAndMul` | `1 / 4 / 702 × 18944` | `0.0811 / 0.0810 / 1.5579` | `0.0810 / 0.0792 / 0.5281` | `1.00× / 1.02× / 2.94×` | 0 | `702` 行直连行 `2048_nw1` 比 2D tile（4.65 ms）快 **8.8×** |
| `Gelu (none)` | `10260×4304` | 0.7949 | **0.7144** | **1.11×** | 0 | 1D `2048_nw4` 稳定胜出 |
| `RotaryEmbedding` | `B=1,4` packed(4608) | `0.0817–0.0831` | `0.0805–0.0819` | `1.01×–1.03×` | 0 | 3D 动态步长单核融合，V 切片零污染（模型内真实收益待 Stage 2B 消融） |
| `FusedAddRmsNorm` | `1 / 4 / 702 × 3584` | `0.0498 / 0.0333 / 0.0985` | `0.0666 / 0.0667 / 0.3005` | `0.75× / 0.50× / 0.33×` | 0.00098 | 慢于原生，Stage 2B 保持原生 slot 0 |
| `LayerNorm` | `10260×1152` / `64×3584` | `0.6032 / 0.0892` | `1.2943 / 0.0939` | `0.47× / 0.95×` | 0.00391 | 慢于原生，Stage 2B 保持原生 slot 0 |

- **预计端到端收益（基于 Stage 1 `radar` 基线 TTFT `5242 ms` / TPOT `81.34 ms`）**：Prefill 五大项合计可省约 **`3,750 ms`**（TTFT 预计由 `5,242 ms` 降至 **`~1,490 ms`，~3.5×**）；Decode 单靠 Split-KV Paged Decode 即可每步省 **`~38.9 ms`**（TPOT 预计由 `81.34 ms` 降至 **`~42–44 ms`，~1.9×**；64 tok Total 预计由 `10.59 s` 降至 **`~4.4 s`（~2.4×）**）。
- 实测 JSON 回传 SHA-256 为 `b9eb3a455207e9e222e2f0c9df0445210b23fec88e9648646d0f36e5d3e53e7f`。[实测数据](platforms/moore/results/stage2a-proto-moore.json) · [一键复现](scripts/moore/run-stage2a.sh)

### 3.14 摩尔线程 MTT S4000 · Stage 2B-2 权威封板数据（已封板）

> **评测配置**：Moore Threads MTT S4000 1×48 GiB（`mp_22`, 56 MP, `warp_size=128`），MUSA 5.2.0，Triton 3.2.0（`musa/22`, ELF64 `.mubin`, `en_wmma=True`），NineToothed `0.26.0`，`MiniCPM-V-2_6`（BF16），B=TP=1，关闭 `prefix_caching` 和 `enable_graph`，`ignore_eos=True`。安装件、LM 打包件与实际运行映射 `libinfiniops.so` SHA-256 三方一致为 `6ed41e25ff56f58daac9ce1615ba4dab3b8f9f87bbe8ff3e93dfa043d14a5e80`，`InfiniOps/src/base/` 零改动。

**固定基准与严格 0-NT 消融**（`radar_final.png`，Paged KV `64×256`，每档 1 次预热 + 5 次实测中位数）：

| 版本 | 长度 tok | Total ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s | Total 相对基线 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A 原生冻结 | 64 | 10586.74 | 5242.30 | 5124.42 | 81.34 | 12.29 | 1.00× |
| B 严格 0-NT（`INFINI_OPS_DISABLE_NINETOOTHED=1`） | 64 | 10597.33 | 5262.96 | 5124.55 | 81.34 | 12.29 | 1.00× |
| C 完整九齿终版 | 64 | **3800.45** | **1036.98** | **2546.03** | **40.41** | **24.74** | **Total 2.79× / TTFT 5.08× / Decode 2.01× (+101.3%)** |
| A 原生冻结 | 128 | 16002.29 | 5218.29 | 10569.52 | 83.22 | 12.02 | 1.00× |
| B 严格 0-NT（`INFINI_OPS_DISABLE_NINETOOTHED=1`） | 128 | 15998.55 | 5226.94 | 10551.46 | 83.08 | 12.04 | 1.00× |
| C 完整九齿终版 | 128 | **6388.84** | **1064.06** | **5124.05** | **40.35** | **24.79** | **Total 2.50× / TTFT 4.91× / Decode 2.06× (+105.9%)** |

- **严格 0-NT 纯九齿净收益**（`(B) → (C)`，关闭九齿后全程 0 个九齿核调用）：64 tok 净省 **`-6796.88 ms`**（**2.79×**，TTFT `-4225.98 ms`、Decode `-2578.52 ms`），128 tok 净省 **`-9609.71 ms`**（**2.50×**，TTFT `-4162.88 ms`、Decode `-5427.41 ms`）。端到端 Decode 有效权重带宽由 `173.81 / 169.88 GB/s`（`22.6% / 22.1%`）跃升至 **`349.86 / 350.38 GB/s`（768 GB/s 峰值的 `45.6%`）**。
- [冻结基线](platforms/moore/results/minicpmv-baseline-moore.json) · [严格 0-NT](platforms/moore/results/minicpmv-ablation-nont-moore.json) · [完整终版](platforms/moore/results/minicpmv-opt-moore.json)

**9 场景泛化评测矩阵**（与前三平台同一脚本，默认分页 KV `128×256`，最大并发 4，各场景 1 次预热 + 3 次实测中位数，0 OOM；按 OFF → ON 列示）：

| 场景 | Total ms | Total 降幅 (加速比) | TPOT ms | 总吞吐 tok/s |
| --- | --- | ---: | ---: | ---: |
| `1_square_448x448_64tok` (B=1) | `3415.81 → 2678.34` | **+21.59% (1.28×)** | `45.99 → 39.80` | `18.74 → 23.90` |
| `2_highres_1822x1314_64tok` (B=1) | `10598.71 → 3799.43` | **+64.15% (2.79×)** | `81.44 → 40.34` | `6.04 → 16.84` |
| `3_panoramic_2000x400_64tok` (B=1) | `7284.19 → 3332.21` | **+54.25% (2.19×)** | `65.40 → 40.73` | `8.79 → 19.21` |
| `4_multi_image_2imgs_64tok` (B=1) | `13164.60 → 4186.83` | **+68.20% (3.14×)** | `92.85 → 40.45` | `4.86 → 15.29` |
| `5_text_only_128tok` (B=1) | `5671.69 → 5109.64` | **+9.91% (1.11×)** | `44.31 → 39.89` | `22.57 → 25.05` |
| `6a_batch2_uniform_img_64tok` (B=2) | `3904.66 → 2845.80` | **+27.12% (1.37×)** | `45.97 → 40.00` | `32.78 → 44.98` |
| `6b_batch4_uniform_text_64tok` (B=4) | `2800.88 → 2651.41` | **+5.34% (1.06×)** | `42.95 → 40.54` | `91.40 → 96.55` |
| `6c_batch2_hetero_text_64tok` (B=2) | `2724.78 → 2577.34` | **+5.41% (1.06×)** | `42.49 → 40.17` | `46.98 → 49.66` |
| `7_long_gen_highres_256tok` (B=1) | `27599.45 → 11592.41` | **+58.00% (2.38×)** | `86.96 → 40.44` | `9.28 → 22.08` |

> **关键结论**：总耗时 **9/9 全胜（+5.34% ~ +68.20%，最高 3.14×）**、TPOT **9/9 全胜**，0 OOM、零倒挂。[OFF 全部样例](platforms/moore/results/gen-matrix-NT_OFF.json) · [ON 全部样例](platforms/moore/results/gen-matrix-NT_ON.json)

**单算子终版 A/B 与审计打磨**（BF16/FP16 双地址 74 组全胜零倒挂，详表见汇总 JSON）：

| 算子 / 代表形状 | 原生耗时 | 终版 slot 9 耗时 | 加速比 | 最终零倒挂护栏摘要 |
| --- | ---: | ---: | ---: | --- |
| Patch Conv `14×14364` / `448×448` / `oc=70` | `2133 / 2131 / 14.49 ms` | `9.88 / 10.49 / 0.51 ms` | **216× / 203× / 28.4×** | 6D 声明式零拷贝 + 钳位偏置，任意 `C>=1, oc>=1, C*kh*kw>=72` |
| Add 广播 `256×1152` / `10260×4304` | `49.4 / 7564.7 µs` | `34.5 / 2102.2 µs` | **1.43× / 3.60×** | 行广播 `dim(-1)%16==0, >=1152`, `numel>=262144` |
| Add 残差 `512×1152` / `702×3584` / `10260×1152` | `18.9 / 50.2 / 210.9 µs` | `13.5 / 26.6 / 114.8 µs` | **1.41× / 1.89× / 1.84×** | 同形连续 `numel%16==0 && numel>=524288`（`div16` 128-bit 向量化） |
| SiluAndMul `m=32 / 64 / 702 × 18944` | `55.9 / 111.8 / 1514.9 µs` | `39.8 / 72.1 / 484.8 µs` | **1.40× / 1.55× / 3.13×** | `m>=32 && n%16==0 && n>=1024`（Decode `m<32` 保持原生） |
| Gelu (`none`) `128 / 1026 / 10260 × 4304` | `16.2 / 83.1 / 755.6 µs` | `14.8 / 44.2 / 333.8 µs` | **1.09× / 1.88× / 2.26×** | 连续 `mode=="none"`, `numel%16==0 && numel>=524288` |
| RoPE packed(4608) `B=1/2/4` (`28+4` & `32`) | `31.6–34.5 µs` | `12.8–13.9 µs` | **2.32×–2.65×** | `1<=B<=4`, 3D 动态 `token_stride`, 相邻 Q+K 防重叠单核融合 |
| 视觉 Dense FA `B=1,2,10 × S=256..1026` | `1.003..49.115 ms` | `0.245..13.373 ms` | **3.67×–4.42×** | `B>=1, S>=256`, `16×72`, `stride(1)=3456/1152`, 16B 对齐 |
| Paged Prefill `[128]` / `[702]` / `[1400]` | `0.439 / 9.995 / 41.741 ms` | `0.190 / 0.981 / 3.226 ms` | **2.31× / 10.19× / 12.94×** | `128<=total<=4096`, `cu_seqlens`/`block_table` 连续校验 |
| Paged Decode `B=1,2,4 × L=64..2048` | `135.1..3802.2 µs` | `101.7..139.1 µs` | **1.33×–27.34×** | `B∈{1,2,4}`, `64<=bound<=4096`（`S=4` `<512` / `S=16` `>=512`）+ `b>4` 抛错 |

- **审计打磨与单测全绿**：完成 4 项审计微调（`moore_aot.py` `sorted(set(divisible_args))` + 嵌套深度感知 LLIR 参数计数、`siglip_vision.cpp` 字母序 `#include`、`generate.py` 正确上报 `ninetoothed 0.26.0`、`tests/moore/test_moore_ops.py` 抽公共辅助精简 100 行）；`NineToothed/tests/test_moore_aot.py` **7/7 PASS**，`InfiniOps/tests/moore/run.sh` **100% PASS**。原生保留项：`FusedAddRmsNorm`、`LayerNorm`、Decode `SiluAndMul`（`m<32`）、小张量 `Add`/`Gelu`、短 `Prefill`（`<128`）。

**双参考 Teacher-Forcing Logits 终验**（同提示 ID 与强制历史，对称 argmax/sampler 校验，全部步 100% 有限，步号从 0 起计）：

| 参考 | 场景 | argmax | sampler | 余弦均值 / 最低 | 自由生成首次分歧 |
| --- | --- | ---: | ---: | ---: | ---: |
| `NT_ON_vs_PyTorch` | `radar_128` | **126/128** | **126/128** | `0.999963 / 0.999446` | 73（两处分歧均 `ref_margin=0.0`） |
| `NT_ON_vs_PyTorch` | `text_64` | **64/64** | **64/64** | `0.999964 / 0.999841` | **完全一致** |
| `NT_ON_vs_NT_OFF` | `radar_128` | **127/128** | **127/128** | `0.999977 / 0.999740` | 61 |
| `NT_ON_vs_NT_OFF` | `text_64` | **63/64** | **63/64** | `0.999987 / 0.999887` | 35 |

[完整双参考 token IDs 与分歧步指标](platforms/moore/results/minicpmv-logits-verify-moore.json)

**Kineto 双轨终验与终版产物清单**（均已 SHA-256 校验落盘，`git diff --check` 零告警，`src/base/` 0 改动）：
- `NT_OFF` 全程 **0 次**九齿调用；`NT_ON` 精准命中全部 10 个九齿核共 **558 次**，两侧流同步均严格保持 **`24 / 10 / 10 / 10`**。
- `MUSA_LAUNCH_BLOCKING=1` 逐核校准（0 重叠）：Prefill 总 GPU 核时间由 `5144.52 ms` 降至 **`949.26 ms`（5.42×）**，Top-4 依次为 `nt_moore_vision_dense` `360.64 ms`（`37.99%`）、`muBLAS GEMM/GEMV` `279.24 ms`（`29.42%`）、`nt_moore_add_broadcast` `144.13 ms`（`15.18%`）、`CudaLayerNormKernel` `39.42 ms`（`4.15%`）；Decode step 1 总 GPU 核时间由 `78.16 ms` 降至 **`38.97 ms`（2.01×）**，其中 `muBLAS GEMM/GEMV` 占 **`32.88 ms`（`84.39%`）**，Split-KV Decode 合并仅 **`2.90 ms`**（原 `41.82 ms`，**14.4×**），RoPE 仅 **`0.54 ms`**（原 `1.08 ms`，**2.0×**）。
- **三仓终版补丁（合计 4,133 行；生产代码 `+2,565/-24`、测试代码 `+1,151/-0`）**：
  - [ninetoothed-moore-triton-aot.patch](platforms/moore/patches/ninetoothed-moore-triton-aot.patch)（965 行：`src +422/-2`，`test +447`）
  - [infiniops-moore-full.patch](platforms/moore/patches/infiniops-moore-full.patch)（3,086 行：`src +2093/-21`，`test +704`）
  - [infinilm-moore-minicpmv-opt.patch](platforms/moore/patches/infinilm-moore-minicpmv-opt.patch)（82 行：`src +50/-1`）
- **终版结果汇总**：[stage2b2-summary-moore.json](platforms/moore/results/stage2b2-summary-moore.json)

### 3.15 NVIDIA A100-PCIE-40GB · Stage 1 冻结基线与热点剖析

单卡 `sm_80`，108 SM，warp 32，40 GiB，峰值 1555 GB/s，驱动 580.119.02，CUDA 12.8，PyTorch 2.11.0+cu128，Transformers 4.44.2。六仓与 [CONTEXT.md](CONTEXT.md) §3.2 一致，四个分片和图片 SHA-256 与摩尔线程归档一致。BF16 矩阵乘法通过。

**零源码补丁**。Release `-j8`、ABI 1、`CMAKE_CUDA_ARCHITECTURES=80`，CPU/NVIDIA 开启，LINKED/TORCH/NINETOOTHED/TRITON 关闭。上游默认不注册 NVIDIA 分页注意力，显式开 `BUILD_NVIDIA_FLASH_INFERENCE=ON`。按上游模板在[构建清单](platforms/nvidia/results/nvidia-ops.json)保留 80 个 NVIDIA 算子、4 个仅 CPU 算子，补入 6 个 `public_api_only` 条目供 LM 编译。安装件、LM 打包件、运行映射 `libinfiniops.so` SHA-256 均为 `7110662472afdfe5fc1011871f161e234867e8349ffabb46fe6389d6f69d8467`。

**[原生基线](platforms/nvidia/results/minicpmv-baseline-nvidia.json)**。MiniCPM-V-2_6 BF16，`device="cuda"`，B=TP=1，radar_final.png（1822×1314，702 输入 token），Paged KV 64×256，关闭前缀缓存和图，`ignore_eos=True`。每档 1 次预热、5 次实测，各列独立取中位数，TTFT 为 step 0。

| 输出 tok | Total ms | 预处理 ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2047.60 | 189.44 | 1043.56 | 816.42 | 12.96 | 77.17 |
| 128 | 2898.17 | 202.70 | 1048.32 | 1648.82 | 12.98 | 77.02 |

**[同卡 Teacher-Forcing](platforms/nvidia/results/minicpmv-logits-nvidia.json)**。PyTorch BF16 SDPA，`repetition_penalty=1.0`，提示 ID 和强制历史一致，全部有限。图文 argmax / sampler 均 **123/128**，余弦均值 / 最低 `0.999948 / 0.997972`，自由生成首次分歧为第 40 步（从 0 起）。分歧步 `40/52/69/73/77` 的参考前两名差值依次为 `0/0/0/0.125/0.25`。纯文本均 **64/64**，余弦 `0.999957 / 0.999628`，自由生成完全一致。两档基线样例均与原生自由生成前缀一致。

**[双通路探针与逐核诊断](platforms/nvidia/results/stage1-nvidia.json)**。NineToothed 0.26.0 的 `nvidia-a100` 档支持 Triton、TileLang、CUDA，排除 FP8。Triton 3.6.0 `ASTSource(fn, signature, constexprs=..., attrs=...)` 产出 9832 B ELF64 cubin，PTX/LLIR 均为 3 指针 + 3 个 i64 + 2 个隐藏 scratch 指针（零分配，传空指针），`_EXP_INPUT` 三种浮点类型编译通过。Driver API 和 CUDA Emitter → nvcc 两条纯 C++ 通路均 BF16 **1027/1027** 位级一致，尾后 256 个哨兵完好，均不链接 libpython/libtorch。

- **Prefill**（预热后 CUDA Kineto，GPU 核总计 1118.84 ms）。Top-8 为 Conv 618.14 ms（55.25%）、Softmax 238.42（21.31%）、GEMM 137.53（12.29%）、Add 62.98（5.63%）、Copy 32.61（2.92%）、Gelu 13.84（1.24%）、LayerNorm 5.75（0.51%）、SiluAndMul 5.62（0.50%）。按源码派发和核序列核对，`siglip_vision.cpp` 走 slot 0 的 3 Copy → GEMM → Softmax → GEMM → Copy，27 层共 315.94 ms，已计入上述各族。
- **Decode**（3 步均值）。含 28 个 Split-K 归约的 113 次投影共 11.240 ms（88.70%）。非投影 Top-8 依次为 FusedAddRmsNorm、分页注意力、RoPE、Add、SiluAndMul、ReshapeAndCacheFlash、Argmax、Embedding，每步 `464.6 / 441.9 / 170.1 / 132.7 / 105.2 / 89.6 / 13.0 / 9.0 µs`。`paged_attn.cpp` 普通等宽 KV 命中 slot 0，Prefill 的 28 次 `flash_fwd_splitkv_kernel` 合计仅 1.31 ms，Decode 每层另有 `flash_fwd_splitkv_combine_kernel`。
- **同步与带宽**。四步 `cudaStreamSynchronize` 为 `24/10/10/10` 次，Host 耗时 `618.240/0.054/0.053/0.054 ms`。Decode 的 8 B 非锁页 D2H 在 `cudaMemcpyAsync` 内等待约 8.6–8.7 ms，和 GPU 执行重叠。按 14.138 GB/tok 估算，投影主核 **1270.62 GB/s（81.71%）**，含归约 1257.79 GB/s；未剖析的 64/128 档 Decode 分别为 **1090.98 / 1088.97 GB/s（70.16% / 70.03%）**。

[复现脚本](scripts/nvidia/run-stage1.sh) 在预备盘 `$W` 下先执行 `bash scripts/nvidia/run-stage1.sh build`，再执行 `bash scripts/nvidia/run-stage1.sh`。四份 JSON 与 8 个脚本已逐文件 SHA-256 校验。原始轨迹仅留远端，未提交。

### 3.16 NVIDIA A100-PCIE-40GB · Stage 2A 动态 AOT 与独立微基准

[复现入口](scripts/nvidia/stage2a/run.sh) 在预备盘 `$W` 执行 `bash scripts/nvidia/stage2a/run.sh`。[结果](platforms/nvidia/results/stage2a-proto-nvidia.json) 与 16 份脚本、源码逐文件 SHA-256 一致。六仓 HEAD 和跟踪文件不变，未重编生产库，安装、打包、映射三方指纹均同 §3.15。NineToothed 0.26 的 `arange/program_id` 适配仅在原型进程生效。

**AOT 8/8 通过**。Triton 3.6.0，sm_80，warp 32，`BLOCK=256`。动态 i64 形状和步长、特化步长 (1,0,1) 两版 TTIR 分别精确命中 3/6 个 div16 参数，PTX 与 LLIR 均为 9+2 / 6+2，global/profile scratch 均为 0 B。纯 C++ 驱动链接 `-lcuda`，无 libpython/libtorch。两组同时存活地址各测 1027、2053、1040、2080，BF16 位级一致，尾后 `0xffff` 全部完好。

**主扫描**。ABI 1 独立 pybind11，BF16 共 29 组形状、266 组配置，均通过各自误差检查。CUDA Event 预热 3 次，取 7 组均值的中位数，小算子每对事件包 50 次。下表单位 ms，加速比以同次原生 slot 0 为准，w/s 分别表示 warps/stages。

| 代表输入 | 最快九齿配置 | 原生 → 九齿 | PyTorch | 加速 |
| --- | --- | ---: | ---: | ---: |
| Patch Conv 10×3×14×14364 | 64×128×32 w8 s2 | 509.310 → 2.843 | 0.932 | 179.17× |
| SigLIP FA 10×1026×16×72，单层 | 128×64 w8 s3 | 11.131 → 5.811 | 0.503 | 1.92× |
| 广播 Add 10260×4304 | 直连行 1024 w4 | 0.782 → 0.179 | 0.191 | 4.38× |
| 残差 Add 10260×1152 | flat 1024 w8 | 0.122 → 0.056 | 0.056 | 2.16× |
| GELU none 10260×4304 | flat 2048 w8 | 0.445 → 0.131 | 0.133 | 3.39× |
| SiluAndMul 702×18944 | 直连行 2048 w8 | 0.182 → 0.064 | 0.142 | 2.82× |

- **视觉**。Conv 覆盖方图、单图和 oc=70，对 FP32 最大绝对误差 0.02878 以内。FA 对 FP32、原生未融合路径及 BF16 SDPA 的最大误差均 ≤0.000245。150 组视觉配置 PTX 都有 `mma.sync`，未见 `cp.async`。另起进程复测真实形状，42 个 cubin 指纹逐项一致，主扫描胜出配置变为 241.79× / 3.49×，复测 Conv 最快为 128×64×32 w8 s3（308.15×）。跨进程波动原因未定，暂不固化派发。原生 `FlashAttnWithKvcache` slot 0 源码支持无页表、无长度的密集非因果输入，三种形状均能创建描述符，未执行该融合路径。§3.15 保留为原始基线，最终严格消融两侧共用的视觉实现见 §3.17。
- **取舍**。广播 Add 两档直连行 4.38× / 2.09×，优于 flat 的 1.31× / 0.97×。LayerNorm 仅 0.70–0.91×。Decode 的 RMSNorm 与 SiluAndMul 均低于 1.15×，残差 Add 单次只省 0.59 µs。RoPE 动态步长 4608，28+4 与 32 头均为单核，1.58–1.66×，每次省 1.97–2.15 µs。原位残差与 V 切片均位级无误。Decode 仅记录，未测分页注意力。
- **估算**。仅按 §3.15 的 Conv 与 27 层视觉未融合路径占 GPU 核时间的比例，套用主扫描加速比，保持预处理与 Decode 不变。64/128 tok 的 TTFT 预计约 329/331 ms（−68.4%），Total 约 1333/2181 ms（−34.9% / −24.8%）。未计接入开销和向量收益，端到端实测见 §3.17。

### 3.17 NVIDIA A100-PCIE-40GB · Stage 2B-2 权威封板数据（已封板）

> **配置**。A100-PCIE-40GB 单卡，`sm_80`，驱动 580.119.02，CUDA 12.8，Triton 3.6.0，NineToothed 0.26.0。Release `-j8`、CXX11 ABI 1、`BUILD_NVIDIA_FLASH_INFERENCE=ON`。MiniCPM-V-2_6 BF16，TP=1，关闭前缀缓存与图，`ignore_eos=True`。四个权重分片和输入图 SHA-256 均同 §3.15。下列固定基准、矩阵、双参考与 Kineto 对应 [2B-2 冻结版本](https://github.com/Zxz26/infinitensor-autumn-2026/tree/353ba9e5386f3a8440c4ba3bbb201b5723a4843f/platforms/nvidia)，当时 SDK、LM 打包件、OFF/ON 运行映射的 `libinfiniops.so` 均为 `3186aef9ebc621c0aff3cd6cfdfbe39dd22b55d887a25cc20eed09e484a90614`。补充验收后的库指纹见本节末。

**固定基准与严格消融**。B=1，`radar_final.png`，702 输入 token，Paged KV 64×256，每档 1 次预热 + 5 次实测，各列独立取中位数。[A 原生冻结](platforms/nvidia/results/minicpmv-baseline-nvidia.json) 使用原始未融合视觉路径。[B 严格 0-NT](platforms/nvidia/results/minicpmv-ablation-nont-nvidia.json) 设置 `INFINI_OPS_DISABLE_NINETOOTHED=1`，与 [C 完整终版](platforms/nvidia/results/minicpmv-opt-nvidia.json) 共用原生 SigLIP slot 0 FA，B → C 单独衡量九齿贡献。

| 版本 | tok | Total ms | 预处理 ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原生冻结 | 64 | 2047.60 | 189.44 | 1043.56 | 816.42 | 12.96 | 77.17 |
| B NT_OFF | 64 | 1769.71 | 186.85 | 767.42 | 814.66 | 12.93 | 77.33 |
| C NT_ON | 64 | **1222.28** | 192.65 | **208.38** | 819.06 | 13.00 | 76.92 |
| A 原生冻结 | 128 | 2898.17 | 202.70 | 1048.32 | 1648.82 | 12.98 | 77.02 |
| B NT_OFF | 128 | 2592.88 | 182.44 | 766.86 | 1642.92 | 12.94 | 77.30 |
| C NT_ON | 128 | **2061.16** | 199.33 | **205.46** | 1656.28 | 13.04 | 76.68 |

- **A → C**。64/128 tok 的 Total 分别快 **1.68× / 1.41×**，TTFT 快 **5.01× / 5.10×**。
- **B → C**。Total 净省 547.43 / 531.72 ms（**1.45× / 1.26×**），TTFT 净省 559.04 / 561.40 ms（**3.68× / 3.73×**）。收益集中于 Prefill，Decode 增加 4.40 / 13.36 ms（0.54% / 0.81%）。

**9 场景泛化**。[NT_OFF](platforms/nvidia/results/gen-matrix-NT_OFF.json) → [NT_ON](platforms/nvidia/results/gen-matrix-NT_ON.json)，Paged KV 128×256，最大并发 4，各 1 次预热 + 3 次实测中位数。Total 和 TPOT 均 **9/9 改善**，0 OOM。纯文本 Total 仅下降 0.28%–0.69%，不据此推断稳定的 Decode 加速。

| 场景 | Total ms | Total 降幅（加速比） | TPOT ms | 总吞吐 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 方图 448×448，64 tok | 916.60 → 852.10 | 7.04%（1.076×） | 12.89 → 12.84 | 69.82 → 75.11 |
| 2 高清图 1822×1314，64 tok | 1791.04 → 1199.12 | 33.05%（1.494×） | 13.01 → 12.96 | 35.73 → 53.37 |
| 3 全景图 2000×400，64 tok | 1398.13 → 1052.09 | 24.75%（1.329×） | 12.96 → 12.91 | 45.78 → 60.83 |
| 4 双图，64 tok | 2068.02 → 1312.71 | **36.52%（1.575×）** | 13.02 → 12.94 | 30.95 → 48.75 |
| 5 纯文本，128 tok | 1658.61 → 1651.85 | 0.41%（1.004×） | 12.93 → 12.88 | 77.17 → 77.49 |
| 6a 同图 B=2，64 tok | 997.61 → 877.44 | 12.05%（1.137×） | 12.74 → 12.66 | 128.31 → 145.88 |
| 6b 同长文本 B=4，64 tok | 835.42 → 829.65 | 0.69%（1.007×） | 12.93 → 12.85 | 306.43 → 308.56 |
| 6c 异长文本 B=2，64 tok | 816.20 → 813.88 | 0.28%（1.003×） | 12.69 → 12.66 | 156.82 → 157.27 |
| 7 高清长生成，256 tok | 4285.58 → 3696.60 | 13.74%（1.159×） | 13.00 → 12.96 | 59.74 → 69.25 |

**[双参考 Teacher-Forcing Logits](platforms/nvidia/results/minicpmv-logits-verify-nvidia.json)**。同卡 PyTorch BF16 SDPA，`repetition_penalty=1.0`。两组输入 ID 与各自强制历史核验通过，所有步有限。表中分歧步从 0 起，按步号列出参考前两名差值。图文自由生成均在第 40 步首次分歧，纯文本均完全一致。

| NT_ON 参考 | 场景 | argmax | sampler | 余弦均值 / 最低 | 分歧步及 ref_margin |
| --- | --- | ---: | ---: | --- | --- |
| PyTorch | radar_128 | 125/128 | 125/128 | 0.999945 / 0.997444 | 40、52、73 步为 0、0、0.125 |
| PyTorch | text_64 | 64/64 | 64/64 | 0.999963 / 0.999808 | 无 |
| NT_OFF | radar_128 | 127/128 | 127/128 | 0.999974 / 0.999409 | 40 步为 0.25 |
| NT_OFF | text_64 | 64/64 | 64/64 | 0.999971 / 0.999538 | 无 |

**审计修复与回归**（[封板汇总及指纹](platforms/nvidia/results/stage2b2-summary-nvidia.json)）。

- **NineToothed**。CUDA 目标放宽到 `arch >= 80`、warp 32，实机仅验证 A100。头文件已显式包含 `<string>` 且无 `<cstring>`。AOT 单测 **7/7**，测试用 MMA tile 128×128×128、w8 s3 实测 65,536 B，断言超过 48 KiB，覆盖 `cuFuncSetAttribute`。
- **InfiniOps**。缺少单个 `.inc` 或核清单为空时均重新生成 12 个核，完整缓存重复构建命中。BF16/FP16 双地址 **34/34** 快于原生，Conv 24.83–308.53×、广播 Add 1.32–5.90×、残差 Add 1.06–2.76×、GELU 1.16–3.48×、SiluAndMul 1.71–2.86×。对齐缓存、非连续拒收、同进程消融切换均通过。
- **InfiniLM**。延续[实测选型](platforms/nvidia/results/stage2b1-smoke-nvidia.json)，SigLIP 使用原生 FA。NVIDIA 要求存在活动实现、无 mask、非空批次、BF16/FP16、S≥64、0<头宽≤256 且为 8 的倍数、Q/K/V 均 16B 对齐，否则走未融合路径。移除固定头数与头宽限制，其他平台保留原派发。
- **Kineto**。OFF 含预热共 3,706 个 GPU 核，九齿 **0 次**。ON 正式 1 Prefill + 3 Decode 共 1,853 个 GPU 核，九齿 **251 次**，全部在 Prefill（Conv 1、广播 Add 140、残差 Add 55、GELU 27、SiluAndMul 28）。两侧 Prefill 均有 55 次原生 `flash_fwd_splitkv_kernel`，四步流同步均为 **24/10/10/10**。Prefill GPU 核时间之和 708.98 → 195.15 ms（3.63×）。原始轨迹仅留远端。
- **复核入口**。在预备盘 `$W` 运行 `pytest -v src/NineToothed/tests/test_nvidia_aot.py`、`bash src/InfiniOps/tests/nvidia/run.sh`。三份通用评测脚本均用 `--device cuda`。分别设置禁用变量为 1、取消该变量，运行 [capture.py](scripts/nvidia/capture.py) 并指定 `--output-dir logs/b2/NT_OFF --trace-warmup`、`--output-dir logs/b2/NT_ON`，再运行 [verify_kineto.py](scripts/nvidia/verify_kineto.py)。
- **三仓终版补丁**。[NineToothed](platforms/nvidia/patches/ninetoothed-nvidia-triton-aot.patch) 960 行，[InfiniOps](platforms/nvidia/patches/infiniops-nvidia-full.patch) 1,568 行，[InfiniLM](platforms/nvidia/patches/infinilm-nvidia-minicpmv-opt.patch) 36 行，共 **2,564 行**（生产 +1,321/−17，测试 +965）。三仓 `git diff --check` 和对锁定 HEAD 的补丁应用检查通过，`InfiniOps/src/base/` 零改动。冻结四件套与补充验收产物均已回传并逐文件核对 SHA-256。

**硬件级零越界与 4K/8K 边界验证**（[实测 JSON](platforms/nvidia/results/nvidia-sanitizer-boundary.json) · [压测脚本](scripts/nvidia/stress_boundary_check.py) · [CUDA 启动计数](scripts/nvidia/count_launches.cpp)）。

- **复核与修正**。源头文件和构建副本均已显式包含 `<string>` 且无 `<cstring>`，逐字节一致，重新导出的 NineToothed 补丁哈希不变。实测 `Gelu[64,4305]` 按总元素数会误入 slot 9，改为 NVIDIA 私有实现检查末维能否被 16 整除，两种精度均回退 slot 0。重编后 34/34 原有 A/B 回归通过，安装、打包、运行映射 SHA-256 同为 `713a0d5216295e905dc28f102a690bf04f660d2a431dd6753eac951a95a5fa59`，公共接口无改动。
- **memcheck**。AOT 7/7 通过。Compute Sanitizer 2025.1 无核过滤，3 个 dynamic_add 步长版本、64 KiB smem_gemm、单算子边界、真实图文共 6 次均为 `ERROR SUMMARY: 0 errors`。BF16/FP16 共 52 例，20 例命中 slot 9，32 例回退 slot 0（含 12 例偏移 2 B），全部算对。覆盖 oc=1/70/129、7×14 非方核、重叠步长及非零 padding，Conv 对 FP32 最大误差 0.01487 以内。NT_ON 无预热生成 2 tok，同次扫描通过 Driver/Runtime API 计数，Prefill 251 次九齿与 55 次原生 Flash 主核，Decode 0 次九齿、28 次 Flash 主核及 28 次归约。
- **长序列**。4K/8K BF16 与 FP16共 18/18 组命中 slot 9 且快于原生，广播 Add 4.23–7.31×、残差 Add 2.18–2.22×、GELU 3.26–3.36×、SiluAndMul 3.05–3.15×。模型 BF16 中文 4,096 输入 + 16 输出，Paged KV 64×256，1 次预热 + 3 次中位数，OFF → ON 的 TTFT 324.85 → 301.12 ms，Total 539.25 → 516.35 ms。无 OOM，ID 16/16 一致，独立回放 Logits 全部有限。另存 4,097 输入的短答对照，双方第 7 个 token 均为 EOS，按 `ignore_eos=True` 继续生成至 16 个 token。

### 3.18 海光 BW1000（`gfx936`）· Stage 1 冻结基线与热点剖析

单卡海光 **BW1000**（`BW`, C-3000，`65,520 MiB` ≈ 64 GiB），真实架构 **`gfx936:sramecc+:xnack-`**（`major=9, minor=3`, `80` CU, `warp_size=64`, `8 MiB` L2, `64 KiB` LDS/CU, `1500 MHz` 核心, `1800 MHz × 4096-bit` 理论峰值带宽 **`1843.20 GB/s`**）。软件栈为 Ubuntu 22.04.5、`DTK-26.04-rc4`（`/opt/dtk`, HIP `6.3.26113`, `clang 17.0.0`, HYHAL `6.3-V1.5.3.beta`）、Python `3.11.9`、PyTorch `2.7.1`（`torch.version.hip=6.3.26093`, `CXX11_ABI=1`, BF16/FP16 原生 `matmul` 正常）、Triton `3.1.0`（`GPUTarget(backend='hip', arch='gfx936', warp_size=64)`）、预装 `flash_attn 2.6.1`、Transformers `4.44.2`（`$W/venv`）。全部源码、权重、缓存置于持久化 NFS 盘 `/public/home/zxz1234/infinitensor-hygon`（系统盘零大文件写入）。六仓精确对齐 [CONTEXT.md](CONTEXT.md) §3.2 锁定 SHA，四个权重分片与 `radar_final.png` 的 SHA-256 与前五平台 100% 一致。

**最小兼容构建**（[stage1-baseline-hygon.patch](platforms/hygon/patches/stage1-baseline-hygon.patch)，140 行，`InfiniOps/src/base/` 0 改动）：Release `-j8`、`ABI=1`、`DTK_ROOT=/opt/dtk`、`-DHYGON_ARCH=gfx936`，开启 `WITH_CPU=ON`、`WITH_HYGON=ON`、`WITH_LINKED=ON`，关闭 `WITH_TORCH`/`WITH_NINETOOTHED`/`WITH_TRITON`。仅做 3 处最小非侵入修复：① 注册海光原生 `LayerNorm`（`CudaLayerNorm`）；② 将 `CudaArgmax` 的 `assert` 替换为 Release 安全抛错；③ 在链接版 `flash_attn_with_kvcache` 补齐零拷贝 `kPageSize=64` 页视图与 `block_table` 展开（对齐上游 `flash_attn_varlen_func`，修复预装 `flash_attn 2.6.1` 在 `gfx936` 上 `block_size=256` 按 64-token 页索引导致的 VMFault）。[算子清单](platforms/hygon/results/hygon-ops.json)共 62 项（34 项已实现，含 2 项 slot 16 链接 FlashAttention + 28 项 `public_api_only`）。安装件、LM 打包件与运行映射 `libinfiniops.so` SHA-256 三方一致为 `7a360a45d0db95fabae0d4d4850867709a9432098d8853bf1b71eaa45e1eeec2`。

**[原生基线](platforms/hygon/results/minicpmv-baseline-hygon.json)**。`MiniCPM-V-2_6` BF16，`device="hygon"`，`B=TP=1`，`radar_final.png`（`1822×1314`，702 输入 token），Paged KV `64×256`，关闭 `prefix_caching` 与 `enable_graph`，`ignore_eos=True`。每档 1 次预热 + 5 次实测，各列单独取中位数：

| 输出 tok | Total ms | 预处理 ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1979.78 | 191.02 | 755.41 | 1032.94 | 16.40 | 60.99 |
| 128 | 3041.13 | 194.15 | 755.62 | 2089.75 | 16.45 | 60.77 |

**[同卡 Teacher-Forcing Logits](platforms/hygon/results/minicpmv-logits-hygon.json)**。同卡 PyTorch 2.7.1 BF16 SDPA（`repetition_penalty=1.0`，`cuda:0`），输入 ID 与强制历史逐项校验通过，全部步 logits 100% 有限：图文 `radar_128` argmax 与 sampler 均为 **`123/128`**，余弦均值 / 最低 **`0.999963 / 0.998597`**，自由生成首次分歧在零基步 `40`（5 处分歧步 `40/43/62/78/79` 的 `ref_margin` 为 `0.25/0.125/0/0/0`）；纯文本 `text_64` argmax 与 sampler 均为 **`64/64`（100%）**，余弦 **`0.999969 / 0.999866`**，自由生成完全一致。

**[九齿 HIP/Triton AOT 纯 C++ 探针与 Kineto 逐核剖析](platforms/hygon/results/stage1-hygon.json)**（探针与解析脚本归档至 [scripts/hygon/](scripts/hygon/)）：
- **Triton 3.1.0 AOT 契约**：`ASTSource(fn, signature, constants=..., attrs=AttrsDescriptor(divisible_by_16={0, 1, 2}))` 产出 `4,216 B` ELF64 AMDGPU `.hsaco`（`asm["hsaco"]`，target `hip/gfx936`, `warp_size=64`, `4 warps = 256 threads`, `shared=0`）；TTIR 精确命中 3 个 `tt.divisibility = 16`；LLIR 入口为 `define amdgpu_kernel void @stage1_add_kernel(ptr addrspace(1) %0..%2, i64 %3..%5)`，**`0` 个隐藏 scratch 指针**（`global_scratch_size`/`profile_scratch_size` 均为 `None`）。纯 C++ HIP API（`hipModuleLoadData → hipModuleGetFunction → hipModuleLaunchKernel`，仅链接 `libgalaxyhip.so.5`，`ldd` 零 `libpython`/`libtorch`）通过 **`BF16 bitwise PASS 1027/1027, guard PASS 256/256`**。上游 `_EXP_INPUT` 在 Triton 3.1.0 因 `or` 报错（bf16/fp16/fp32 三者均报 `'bool' object has no attribute 'logical_or'`，Stage 2 需改写为 `if/elif`）；`NineToothed/targets.py` 已内置 `hygon-bw1000`（`gfx936`），当前仅列 `jit` 模式，Stage 2 需补充 `aot`。
- **Prefill Top-8**（预热后 ROCTracer/Kineto，Step 0 `wall=766.84 ms`，GPU 核总和 `724.94 ms`）：`ConvKernel` **`380.84 ms`（`52.54%`）**、`rocBLAS/Tensile GEMM` `123.42 ms`（`17.03%`）、`SoftmaxInfinilmKernel` **`95.97 ms`（`13.24%`）**、`AddKernel` **`56.32 ms`（`7.77%`）**、`CopyKernel` `29.70 ms`（`4.10%`）、`GeluInfinilmKernel` `15.66 ms`（`2.16%`）、`CudaLayerNormKernel` `10.06 ms`（`1.39%`）、`SiluAndMulKernel` `4.99 ms`（`0.69%`）。`siglip_vision.cpp` 走未融合 `Copy×3 → GEMM → Softmax → GEMM → Copy`，27 层合计 **`162.19 ms`**（已计入上述各族）；LLM 分页 Prefill 命中链接版 `flash_attn` slot 16（28 次共 `3.44 ms`）。
- **Decode 非投影 Top-8**（3 步均值，每步 GPU 核总和 `15.71 ms`，扣除 113 次 `rocBLAS/Tensile GEMM/GEMV` 均值 `12.37 ms/步`）：`FusedAddRmsNormKernel` **`1.281 ms`（56×）**、`Paged FlashAttention` **`0.896 ms`**（slot 16 `splitkv` + `combine` 各 28×）、`ATen BlockTable Expand` **`0.422 ms`**（链接版 64-token 展开的 84 次小核）、`RotaryEmbeddingKernel` `0.252 ms`、`ReshapeAndCacheFlashKernel` `0.161 ms`、`AddKernel` `0.155 ms`、`SiluAndMulKernel` `0.140 ms`、`Argmax` `0.014 ms`。
- **同步与带宽**：四步 `hipStreamSynchronize` 计数为 **`24 / 10 / 10 / 10`**（Host 耗时 `0.057 / 0.016 / 0.015 / 0.015 ms`），Decode 无逐层流同步，8 B 非锁页 D2H `hipMemcpyAsync` 耗时 `4.58–4.71 ms`（与 GPU 执行重叠）。按 `14.138 GB/tok` 估算，纯 BLAS 有效带宽 **`1143.07 GB/s`（峰值 `62.02%`）**；端到端 64/128 档有效权重带宽 **`862.29 / 859.21 GB/s`（`46.78% / 46.62%`）**。

### 3.19 海光 BW1000（`gfx936`）· Stage 2A 动态 HIP AOT 契约与高 ROI 金矿原型标定

[一键复现入口](scripts/hygon/stage2a/run.sh)在 `$W` 下运行 `bash scripts/hygon/stage2a/run.sh`，全部原型归档至 [scripts/hygon/stage2a/](scripts/hygon/stage2a/)，[实测汇总](platforms/hygon/results/stage2a-proto-hygon.json) SHA-256 为 `904ab126a9b8b11b3b977a6abfa6b87da7ddc3724ff6000f794999fe8a075e4c`。六仓未作任何修改，安装件与 LM 打包件 `libinfiniops.so` 指纹与 §3.18 完全一致，`$W` 总占用 `23.63 GiB`（`<= 36 GiB`）。`_EXP_INPUT` 的 `or → if/elif` 适配与 `arange/program_id` 仅在原型进程内生效；HIP `.hsaco` 启动拆分为独立编译单元 `hip_launcher.cpp` 以规避 DTK `cuda_runtime.h` 与 `hip_runtime_api.h` 向量类型冲突。

**动态 HIP AOT 契约（8/8 通过）**。Triton 3.1.0（`hip`, `gfx936`, `warp_size=64`, `BLOCK=256`）的 `ASTSource(fn, signature, constants=..., attrs=AttrsDescriptor(divisible_by_16=...))` 在 `dynamic` 与 `div16` 两版分别产出 `4,880 B` / `4,200 B` ELF64 AMDGPU `.hsaco`（`shared=0`），TTIR 精确命中 `3 / 6` 个 `tt.divisibility = 16`，LLIR 入口严格为 `9 / 6` 个运行时参数、**`0` 个隐藏 scratch 指针**。独立纯 C++ HIP 驱动（`-lamdhip64`，`ldd` 零 `libpython`/`libtorch`）在两组同时存活设备地址上验证 `1027/2053`（动态步长 `1/2`）与 `1040/2080`（特化步长 `1/0/1`）共 **`8/8` BF16 位级一致 + 尾后哨兵 `0xffff` 全完好**。

**高 ROI 金矿微基准（32 组形状、287 组配置）**。BF16，HIP Event 3 预热 + 7 组中位数（小算子每对事件 50 次循环，循环前加短延迟排队）；加速比均对比同场海光生产 `libinfiniops.so`（slot 0 或 slot 16）。实查 AMDGCN 确认 `gfx936` 发射海光原生矩阵指令 **`v_mmac_f32_16x16x16_bf16`**（Patch Conv LDS 仅 `8,256 B << 64 KiB`）：

| 金矿 / 算子与代表形状 | 最优配置 | 原生 → 九齿 (ms) | PyTorch (ms) | 加速比 | 最大绝对误差 | Stage 2B 取舍建议 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **金矿 1** Patch Conv `10×3×14×14364`（打包） | `128×64×32 w8 s2` | `393.88 → 0.9146` | 0.7466 | **430.68×** | 0.02711 | **必接**（单算子省 ~380 ms） |
| **金矿 1** Patch Conv `10×3×448×448` / `1×3×448×448` / `oc=70` | `128×64×32 w8 s3` / `64×64×32` | `392.58 / 40.24 / 1.64 → 1.017 / 0.139 / 0.054` | `0.427 / 0.088 / 0.072` | **385.9× / 288.6× / 30.6×** | `<=0.0156` | **必接**（6D 零拷贝 + 钳位偏置） |
| **金矿 2** SigLIP FA `10×1026×16×72`（单层） | 九齿 `64×64 w4 s2` / **slot 16 密集 FA** | `6.206 → 12.071`（九齿） / **`0.592`（slot 16）** | 0.6270 | `0.51×` / **`10.48×`** | `0.00014 / 0.00034` | **InfiniLM 启用 slot 16 密集 FA**（27L `162.2 → 15.99 ms`） |
| **金矿 3** 残差 `Add` `10260×1152` / `702×3584` / `1×3584` | `flat_2048_w8` / `flat_1024_w8` | `0.1625 / 0.0368 / 0.0038 → 0.0557 / 0.0145 / 0.0029` | `0.0566 / 0.0141 / 0.0036` | **2.92× / 2.53× / 1.29×** | 0 | **必接**（平齐 PyTorch） |
| **金矿 3** 广播 `Add` `10260×4304` / `1024×1152` | `row_1024_w4` / `flat_2048_w4` | `0.7210 / 0.0227 → 0.5737 / 0.0241` | `0.3037 / 0.0119` | **1.26×** / `0.94×` | 0 | 大张量接入（Stage 2B 可优化向量化） |
| **金矿 3** `Gelu (none)` `10260×4304` / `1026×4304` | `flat_2048_w4` | `0.5983 / 0.0615 → 0.1968 / 0.0233` | `0.1601 / 0.0206` | **3.04× / 2.63×** | 0 | **必接** |
| **金矿 3** `LayerNorm` `64×3584` / `10260×1152` | `4096_w16` / `2048_w8` | `0.0193 / 0.1734 → 0.0111 / 0.2733` | `0.0095 / 0.1668` | **1.74×** / `0.63×` | `0.00049 / 0.00391` | 仅接 `3584` 维小行数，视觉 `1152` 保留原生 |
| **金矿 3/4** `SiluAndMul` `702/64/4/1 × 18944` | `row_1024_w4/w8` | `0.1823 / 0.0191 / 0.0037 / 0.0031 → 0.2067..0.0041` | `0.2422..0.0066` | `0.75×–0.90×` | 0 | **保留原生 slot 0**（原生已快于 PyTorch） |
| **金矿 4** `FusedAddRmsNorm` `1 / 4 / 702 × 3584` | `4096_w8` / `4096_w16` | `0.0182 / 0.0180 / 0.0405 → 0.0117 / 0.0135 / 0.0750` | `0.0665..0.1711` | **1.56× / 1.34×** / `0.54×` | `0`（残差 `0`） | **必接 Decode `m<=4`**（Prefill 保留原生） |
| **金矿 4** `RotaryEmbedding` `B=1,2,4` (`28+4` & `32`) | `64_w1`（动态步长 `4608`） | `0.0078–0.0081 → 0.0046` | `0.1126–0.1208` | **1.69×–1.75×** | `0`（V 切片 `0`） | **必接**（单核 Q+K 融合全胜） |
| **金矿 5** Split-KV Paged Decode `B=1, S=64/512/1024` | `s4_w2` / `s16_w2` | `0.1443 / 0.1471 / 0.1426 → 0.0114 / 0.0137 / 0.0160` | — | **12.66× / 10.71× / 8.90×** | `<=0.00031` | **头号 Decode 金矿，必接**（消除 ATen 页表展开 + 28×DtoD） |

- **预计端到端收益**（基于 §3.18 基线 TTFT `755.41 ms`、TPOT `16.40 ms`、64/128 tok Total `1979.78 / 3041.13 ms`）：
  - **TTFT**：纯九齿（Conv + Add + Gelu）预计省 `~401.8 ms` 降至 **`~353.6 ms`（2.14×）**；叠加上游链接版 slot 16 SigLIP 密集 FA（省 `~146.2 ms`）预计降至 **`~207.4 ms`（3.64×）**。
  - **Decode TPOT**：仅按 Kineto GPU 核净省计（Split-KV Paged Decode `0.933 ms` + FusedAddRmsNorm `0.627 ms` + RoPE `0.123 ms` = **`1.682 ms/tok`**），TPOT 预计降至 **`~14.72 ms`（~68 tok/s，+11.4%）**；若计入消除 slot 16 PyTorch 分发与 28 次 DtoD 的主机开销，实测 Decode 收益有望进一步放大。64/128 tok 端到端总耗时预计分别降至 **`~1326 ms`（~1.49×）** 与 **`~2271 ms`（~1.34×）**。

### 3.20 海光 BW1000（`gfx936`）· Stage 2B-2 已封板

**验收环境**。沿用 §3.18 单卡、MiniCPM-V-2_6 BF16、TP=1。六仓 HEAD 对齐 [CONTEXT.md](CONTEXT.md) §3.2，四个分片与输入图 SHA-256 同 §3.17。关闭图和前缀缓存，贪心生成，`ignore_eos=True`。构建和回归记录见[封板摘要](platforms/hygon/results/stage2b2-summary-hygon.json)。

**固定基准**。B=1，`radar_final.png`，702 输入 token，Paged KV 64×256。每档 1 次预热 + 5 次实测，各列独立取中位数。[A 原生冻结](platforms/hygon/results/minicpmv-baseline-hygon.json) 沿用 §3.18，[B NT_OFF](platforms/hygon/results/minicpmv-ablation-nont-hygon.json) 与 [C NT_ON](platforms/hygon/results/minicpmv-opt-hygon.json) 共用 SigLIP slot 16 密集 FA，仅切换九齿门控。

| 版本 | tok | Total ms | 预处理 ms | TTFT ms | Decode ms | TPOT ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原生冻结 | 64 | 1979.78 | 191.02 | 755.41 | 1032.94 | 16.40 | 60.99 |
| B NT_OFF | 64 | 1893.90 | 197.32 | 649.27 | 1047.24 | 16.62 | 60.16 |
| C NT_ON | 64 | **1418.61** | 255.32 | **214.71** | **945.44** | **15.01** | **66.64** |
| A 原生冻结 | 128 | 3041.13 | 194.15 | 755.62 | 2089.75 | 16.45 | 60.77 |
| B NT_OFF | 128 | 3193.98 | 433.69 | 649.66 | 2107.85 | 16.60 | 60.25 |
| C NT_ON | 128 | **2366.86** | 216.97 | **215.86** | **1925.04** | **15.16** | **65.97** |

- A → C 的 Total 加速 **1.40× / 1.28×**，TTFT 加速 **3.52× / 3.50×**。
- B → C 的 Total 净省 **475.29 / 827.12 ms**（**1.34× / 1.35×**），TTFT 加速 **3.02× / 3.01×**，Decode 吞吐提升 **10.8% / 9.5%**。
- **预处理波动**。128 tok 的 B 档预处理范围为 198.8–784.2 ms，中位数比 C 档多 216.72 ms，64 tok 则少 58.00 ms。保留全部样本，Total 差额含主机端波动。另对每轮 `TTFT + Decode` 取中位数，B → C 为 1696.51 → 1162.19 ms（**1.46×**）与 2758.90 → 2140.87 ms（**1.29×**）。

**9 场景泛化**。[NT_OFF](platforms/hygon/results/gen-matrix-NT_OFF.json) → [NT_ON](platforms/hygon/results/gen-matrix-NT_ON.json)，Paged KV 128×256，并发上限 4，每场景 1 次预热 + 3 次实测中位数。Total、TPOT 均 **9/9 改善**，无 OOM。

| 场景 | Total ms | Total 加速 | TPOT ms | 总吞吐 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 方图 448×448，64 tok | 1152.41 → 1001.10 | 1.151× | 16.56 → 14.82 | 55.54 → 63.93 |
| 高清图 1822×1314，64 tok | 2218.60 → 1375.62 | 1.613× | 16.60 → 15.07 | 28.85 → 46.52 |
| 全景图 2000×400，64 tok | 1589.28 → 1222.72 | 1.300× | 16.60 → 14.90 | 40.27 → 52.34 |
| 双图，64 tok | 2333.49 → 1673.42 | 1.394× | 16.69 → 15.01 | 27.43 → 38.25 |
| 纯文本，128 tok | 2115.12 → 1949.67 | 1.085× | 16.48 → 15.17 | 60.52 → 65.65 |
| 同图 B=2，64 tok | 1429.96 → 1058.58 | 1.351× | 16.54 → 15.15 | 89.51 → 120.92 |
| 同长文本 B=4，64 tok | 1079.17 → 984.23 | 1.096× | 16.64 → 15.13 | 237.22 → 260.10 |
| 异长文本 B=2，64 tok | 1067.91 → 961.34 | 1.111× | 16.57 → 14.88 | 119.86 → 133.15 |
| 高清长生成，256 tok | 5145.75 → 4258.37 | 1.208× | 16.70 → 15.02 | 49.75 → 60.12 |

**[双参考 Teacher-Forcing Logits](platforms/hygon/results/minicpmv-logits-verify-hygon.json)**。同卡 BF16，PyTorch SDPA，`repetition_penalty=1.0`。核对输入 ID、各自强制历史、全词表有限性和对称 argmax / sampler。两组自由生成均在图文第 40 步首次分歧，纯文本完全一致。下表步号从 0 起，依次列出参考侧前两名的 Logits 差。

| NT_ON 参考 | 场景 | argmax | sampler | 余弦均值 / 最低 | 分歧步及 ref_margin |
| --- | --- | ---: | ---: | --- | --- |
| PyTorch | radar_128 | 123/128 | 123/128 | 0.999955 / 0.999205 | 40、53、62、78、102 步为 0.25、0.25、0、0、0 |
| PyTorch | text_64 | 64/64 | 64/64 | 0.999956 / 0.999678 | 无 |
| NT_OFF | radar_128 | 125/128 | 125/128 | 0.999970 / 0.999472 | 40、59、94 步为 0、0、0.125 |
| NT_OFF | text_64 | 64/64 | 64/64 | 0.999966 / 0.999771 | 无 |

**ROCTracer/Kineto 终验**。OFF 含预热 4,274 个 GPU 核，九齿 **0 次**。ON 正式四步 1,885 个核，九齿 **643 次**。Prefill 223 次（Conv 1、广播 Add 140、残差 Add 55、Gelu 27），Decode 每步 140 次（Split/Merge 各 28、FusedAddRmsNorm 56、RoPE 28）。两侧 Prefill 均有 55 个原生 Flash 主核，四步流同步均为 **24/10/10/10**。Decode 每步 ATen 页表展开 **84 → 0**。Prefill GPU 核耗时合计 596.993 → 160.036 ms，Decode 每步均值 15.776 → 14.351 ms。

**构建、审计与三仓终版**。Release `-j8`，`DTK_ROOT=/opt/dtk`，`HYGON_ARCH=gfx936`，`WITH_HYGON=ON`、`WITH_LINKED=ON`、`WITH_NINETOOTHED=ON`，`_GLIBCXX_USE_CXX11_ABI=1`。安装、LM 打包、OFF/ON 运行映射的 `libinfiniops.so` SHA-256 均为 `631a9320578d0dce01b7e62e07285d54442ca811d2af95e0caca2ebfe9f8f9d2`。

- [NineToothed](platforms/hygon/patches/ninetoothed-hygon-hip-aot.patch) 980 行。DTK 使用隐式主上下文时允许有效的空上下文键，移除每次启动时的 `hipFree(nullptr)`，显式检查 `hipGetDevice` 与 `hipCtxGetCurrent` 返回值。HIP AOT、跨线程启动及矩阵乘等测试 **7/7** 通过。
- [InfiniOps](platforms/hygon/patches/infiniops-hygon-full.patch) 2,825 行。6 个 slot 9 算子、22 个核。独立缓存副本缺失单个 `.inc`、核列表清空均重生成 22 个核，完整缓存复用命中。测试入口新增 Conv 步长与 padding 参数。双地址 BF16/FP16 A/B **60/60** 全部快于原生，最低 1.079×，护栏与进程内消融切换 **6/6** 通过。
- [InfiniLM](platforms/hygon/patches/infinilm-hygon-minicpmv-opt.patch) 41 行。`siglip_vision.cpp` 增加 `<algorithm>`，使用 `std::any_of` 检查活跃实现中是否存在 `idx != 9`。仅有分页 Decode 提供者时保留未融合视觉路径。本次实机构建使用 LINKED=ON，LINKED=OFF 分支按源码审计。
- 共 **3,846 行（+3,425 / −33）**，三仓 `git diff --check` 与锁定 HEAD 独立索引的 `git apply --cached --check --whitespace=error-all` 通过，`InfiniOps/src/base/` 零改动。`du -sh "$W"` 为 25G。补丁、7 份 JSON 与压测脚本均已回传并逐文件核对 SHA-256。

**4K/8K 与分配边界**（[结果](platforms/hygon/results/hygon-boundary-longctx.json) · [压测脚本](scripts/hygon/stress_boundary_check.py)）。

- 设置 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，BF16/FP16 共 **86/86** 通过，其中 slot 9 / 0 / 16 各 54 / 26 / 6 例。六算子含两种 Add 共 14 例先预热再偏移 2 B，全部执行原生回退，首部哨兵完好。覆盖 Conv 通道尾块、非方核、重叠步长与 padding，奇数末维 Add/Gelu/RMS、RoPE m=16。B=8、页长 256 命中 slot 9，页长 512/1024 回退 slot 16。公共接口要求页长为 256 的倍数。紧贴存储末端、同步与参考比对未发现异常，未运行硬件级 memcheck。
- Split-KV 按线程、设备与流复用 scratch。实测 B=1/2/4/8，S=1、256、257、8192，覆盖 S4/S16 切换。B=4 是预分配下限。独立 ROCTracer 探针中，S=8192 首次分配 1 次，扩到 B=8 时分配与释放各 1 次，随后交替 16 次调用 **0 hipMalloc、0 hipFree**。
- HIP Event 3 次预热、7 组各 20 次迭代取中位数。4K/8K 共 **18/18** 组命中 slot 9 并快于原生。广播 Add 2.90–4.29×、残差 Add 2.91–2.99×、Gelu 2.96–3.72×。Split-KV Decode（B=1 的 4096、8192 与 B=2 的 [512, 4096]）加速 **3.16–5.70×**，对 FP32 最大绝对误差 **0.0001373**。
- BF16 中文 4096 输入 + 16 输出，提示词 ID 指纹与 §3.17 一致。Paged KV 64×256，解码跨入第 17 页，1 次预热 + 3 次实测中位数。OFF → ON 的 TTFT 258.66 → 253.05 ms（1.022×），TPOT 17.30 → 15.55 ms（1.112×），Total 534.03 → 502.41 ms（1.063×）。无 OOM，输出 ID **16/16** 一致，独立回放每侧 16×151666 个 Logits 全部有限。端到端差异包含全部启用的九齿算子，Split-KV 的独立收益见上项。

**复核入口**。先 `source /public/home/zxz1234/infinitensor-hygon/env.sh`，切到 `$W`，将 `$W/src/InfiniLM/python` 加到 `PYTHONPATH`。本机 json、spdlog 头文件分别位于 `$W/build/nlohmann_json/single_include` 和 `$W/build/spdlog-*/include`，通过 `CPATH` 提供。使用已配置的 `cmake --build build/InfiniOps --target infiniops -j8` 和 `cmake --install build/InfiniOps`，在 LM 仓内分别 `xmake build -j8` 并安装 `infinilm_runtime` 与 `_infinilm`，同步 SDK 库到 LM 的 `python/infinilm/_lib/`。独立 `examples/gemm` 默认链接缺 Python 符号，生产目标及 Python 入口已单独验证。

- 回归用 `python -m pytest -v src/NineToothed/tests/test_hygon_aot.py` 和 `bash src/InfiniOps/tests/hygon/run.sh`。边界和长上下文用 `python scripts/hygon/stress_boundary_check.py all`。
- OFF 设置 `INFINI_OPS_DISABLE_NINETOOTHED=1`，ON 取消该变量。分别运行 `scripts/bench-minicpmv-baseline.py`、`scripts/bench-generalization-matrix.py`，加 `--device hygon --out <对应路径>`。用 `scripts/verify-minicpmv-logits.py --device hygon` 的 `dump_off → compare_on` 和 `dump_pytorch → compare_native` 两组命令，只有 `dump_off` 关闭九齿。
- 两侧分别运行 [capture_trace.py](scripts/hygon/capture_trace.py) 并指定 `--output-dir logs/b2/NT_OFF --trace-warmup` 与 `--output-dir logs/b2/NT_ON`。用 [verify_kineto.py](scripts/hygon/verify_kineto.py) 的 `--off-trace`、`--on-trace` 读取各目录下的 `hygon-trace.json`，`--out` 输出摘要，原始轨迹不入库。

## 4. 遗留问题与待确认项

1. **上游视觉 Padding Mask（已知上游行为，非昇腾专属）**：`InfiniLM` 上游 `siglip_vision.cpp` 与 `resampler.cpp` 在混排不同长度图像切片时未构造 `tgt_sizes` 有效 key mask，padding 位置会参与 softmax。目前保持与上游一致；若后续跨平台发现混排精度问题，可在 `InfiniLM` 公共层统一修复并对比 PyTorch。
2. **赛题 1-1 正式评测待完成**。[赛题原文](<2026 秋季人工智能大赛【九齿方向】.pdf>)和[评分标准说明](赛题1-1：使用九齿（NineToothed）优化九源大模型推理框架（InfiniLM）推理性能评分标准说明.pdf)已换为 PDF。官方指定的 InfiniLM、InfiniOps 版本与工程基线不同，NineToothed 一致，详见 [CONTEXT.md §3.2](CONTEXT.md)。保留现有封板数据供工程验证，正式评测须先在指定版本上复验补丁。
   - 六个平台均须用 `test/bench/test_benchmark.py` 比较 MMLU 总准确率，优化版与基线绝对差不得超过 1 个百分点。每平台用 `examples/bench.py` 测试批量 `{1, 16}`、输入长度 `{32, 1024}`、输出长度 `{32, 1024}` 的 8 种组合，按 Prefill 与 Decode 吞吐量分别计分。
   - 评分标准第 4 页的分支命名表与示例有差异，第 5 页性能结果表右侧被截断。提交前请核对[官方原文](https://gxtctab8no8.feishu.cn/docx/VTYbdreADoqD0nx1lLFcRp15n3c?from=from_copylink)及最终 PR 截止时间。
   - **海光官方评分口径终版验收（2026-12-16 完成，基于 `4295e9c7` / `c81cd471` / `aad7f151`）**：
     * **B=16 与 Prefill 终版补强**（[hygon-task1-microbench.json](platforms/hygon/results/official-eval/hygon-task1-microbench.json) · [hygon-ops-regression-final.json](platforms/hygon/results/official-eval/hygon-ops-regression-final.json)）：新增 slot-9 128-bit 向量化 2D `div16` `SiluAndMul`（`BLOCK=4096, nw=8`，护栏 `rows>=32, hidden>=1024, hidden%16==0`，实测 BF16 `1.21×–1.69×` 误差 `0.0` / FP16 `1.25×–1.96×`）；`FusedAddRmsNorm` 切至 `nw=4` 并放宽为 `rows>=1`（`rows=1..16384` BF16 `1.41×–2.13×` / FP16 `1.49×–1.80×`）；`Split-KV Paged Decode` 零新增核优化 `B>=8` 时 `bound>512` 才切 `S16`；`RotaryEmbedding` 经零开销实测 `t=16` 为 `0.95×/0.81×` 故维持 `tokens<=4`。共 **7 个 slot-9 算子 / 24 核**，`libinfiniops.so` 三方 SHA-256 为 `cbcb0f13…`，`test_hygon_aot.py` **7/7 PASS**，`tests/hygon/run.sh` **74/74 A/B（0 倒挂）+ 6/6 护栏 PASS**。终版三仓补丁已归档至 `platforms/hygon/patches/official/`（`NineToothed` 980 行、`InfiniOps` 2,969 行、`InfiniLM` 41 行，`src/base/` 0 改动，`git apply --cached --check` 全通过）。
     * **统一测试图显存核验**：在最重点 `B=16, I=1024, O=1024` 上，`radar_final.png`（10 切片）峰值显存 **`38.62 / 38.66 GiB`**（Base/Opt），中心裁剪单切片 [bench_image_448.png](scripts/common/bench_image_448.png)（`448×448`，SHA-256 `4a4afc74…`）为 **`37.77 GiB`**，纯文本为 **`28.50 GiB`**——证实额外 `~8.5 GiB` 来自上游 `MiniCPMV` 在 `--image` 长解码（`O=1024`）下的显存增长而非 10 切片视觉特征；两图均在 40 GiB 内（略超 34 GiB 预警线），A100-40GB 实测前需留意 O=1024 显存余量。
     * **带图正式 8 测试点（`radar_final.png`，stock `aad7f151` + `NT_OFF` 真实原生基线 vs 终版，[hygon-bench8-image-final.json](platforms/hygon/results/official-eval/hygon-bench8-image-final.json)）**：全部 8 点 Prefill 加速 **+198.7%–+246.2%** 均触及 `+10.0` 上限（合计 **`+80.0`**），Decode 提升 **+9.5%–+15.5%**（合计 **`+9.3353`**）；8 点得分依次为 `10.953 / 11.021 / 10.988 / 11.044 / 11.547 / 11.236 / 11.198 / 11.348`，**总分 `+89.3353`（展示 `+89.3`）**。
     * **纯文本 8 测试点对照（[hygon-bench8-text-final.json](platforms/hygon/results/official-eval/hygon-bench8-text-final.json)）**：由探路 `+7.9312` 跃升至 **`+13.5843`（展示 `+13.6`，+71%）**，全部 8 点 Prefill（合计 `+4.9628`）与 Decode（合计 `+8.6215`）均严格为正，点 7/8 分别达 **`+2.212 / +2.571`**（Prefill `+10.1% / +10.3%`，Decode `+12.1% / +15.4%`）。
     * **全量 57 学科 MMLU 正式正确性验收（14,042 题，离线缓存，[hygon-mmlu-full57-final.json](platforms/hygon/results/official-eval/hygon-mmlu-full57-final.json)）**：Baseline **`8,300/14,042 = 59.1084%`**（`42.19 min`），优化版 **`8,279/14,042 = 58.9588%`**（`39.45 min`），**原始绝对差 `|Δacc| = 0.1496` 个百分点**（远优于 `<= 1.0 pp` 官方硬门槛，**PASS**）。
   - **天数智芯 BI-V150（2×32 GB，`ivcore11`）官方评分口径终版验收（2026-12-16 完成，基于 `4295e9c7` / `c81cd471` / `aad7f151`）**：
     * **32 GiB 显存探底与 `--tp 2` 锁定**：在最重点点 8（`B=16, I=1024, O=1024`，`radar_final.png`，`--enable-paged-attn --attn paged-attn --block-size 256`）上，单卡 `--tp 1` 原生基线于 **`32,766 / 32,768 MiB`（`32.00 GiB`）触发 OOM**；切至 **`--tp 2`**（Corex IXCCL）后基线（峰值 `[32.00, 19.50] GiB`）与优化版（峰值 **`[30.23, 17.35] GiB`**，节省 `1.77 GiB`）均 0 OOM 稳定跑通，锁定本平台官方评测 **`--tp 2`**。
     * **B=16 / TP=2 补强与 PR 级三仓重构**：双 dtype（BF16+FP16）微基准验证后，将 `Paged Prefill`（`14Q/2KV` & `28Q/4KV`，`total ∈ [32, 32768]`，实测 `1.50×–26.60×`）、`Split-KV Paged Decode`（`14Q/2KV` & `28Q/4KV`，动态按需扩容常驻 `ScratchPool` 消除 `B<=4` 限制，`B<=4` 走 `s16/w4`、`B>4` 走 `s4/w2`，`bound==0 || bound>=32`，实测 `1.14×–40.43×`）、`RoPE`（Wave64 单 warp `nw=1`，放宽至 `1<=tokens<=32` 覆盖 `14+2`/`28+4`，实测 `1.03×–1.56×`）、`LayerNorm`（升至 `nw=8`，`1.59×`）全面补强；原生已近极限的 `SiluAndMul`（`0.57×–0.74×`）、残差 `Add`（`~1.01×`）与微收益 `FusedAddRmsNorm` 按高 ROI 原则不接入。按 `AGENTS.md` §3.7 完成 PR 级重构：`src/ninetoothed/iluvatar/` 拆分为 `build.py` + `recipes/{attention,convolution,elementwise,normalization,rotary}.py` + 栈数组 `views.hpp` + 7 算子头，`tests/iluvatar/` 收敛为 `harness.cpp` + `test_iluvatar_ops.py` + `run.sh` + `ops.json`；`InfiniLM` 彻底移除 `infer_engine.cpp` 改动，仅留 `siglip_vision.cpp` 单文件 35 行最小接入。`libinfiniops.so` 三方 SHA-256 为 `343448e4…`，`test_iluvatar_aot.py` **5/5 PASS**，`tests/iluvatar/run.sh` BF16+FP16 双地址回归与护栏（含 `CacheKey::AbsorbAlignment` 与进程内开关切换）**100% 零倒挂 PASS**。官方终版三仓补丁已归档至 `platforms/iluvatar/patches/official/`（`NineToothed` 696 行、`InfiniOps` 2,760 行、`InfiniLM` 56 行，`src/base/` 0 改动，`git diff --check` 与独立 `git apply --cached --check` 全通过）。
     * **带图正式 8 测试点（`radar_final.png`，`--tp 2`，[iluvatar-bench8-image-final.json](platforms/iluvatar/results/official-eval/iluvatar-bench8-image-final.json)）**：全部 8 点 Prefill 加速 **+150.8%–+173.4%** 均触及 `+10.0` 上限（合计 **`+80.000`**），Decode 合计 **`+56.213`**（`B=16` 点 5–8 全部满分 `+20.0/20.0`，Decode 提速分别为 `+207.8% / +332.2% / +283.2% / +393.6%`，点 8 ITL `131.32 → 26.60 ms`）；8 点得分依次为 `13.166 / 10.038 / 18.208 / 14.801 / 20.000 / 20.000 / 20.000 / 20.000`，**总分 `+136.213`（展示 `+136.2 / 160.0`）**。
     * **纯文本 8 测试点对照（`--tp 2`，[iluvatar-bench8-text-final.json](platforms/iluvatar/results/official-eval/iluvatar-bench8-text-final.json)）**：Prefill 合计 `+38.516` + Decode 合计 `+51.860` = **总分 `+90.376`（展示 `+90.4 / 160.0`）**，点 4/7/8 均获满分 `+20.0/20.0`（点 8 Prefill `+330.8%`、Decode `+393.1%`）。
     * **全量 57 学科 MMLU 正式正确性验收（离线缓存，`run_mmlu_parallel.py`）**：
       - **全量 57 学科（14,042 题，双卡 `--tp 1` 并行，GPU0 Baseline / GPU1 Optimized，[iluvatar-mmlu-full57-final.json](platforms/iluvatar/results/official-eval/iluvatar-mmlu-full57-final.json)）**：Baseline **`8,307/14,042 = 59.1582%`**，优化版 **`8,291/14,042 = 59.0443%`**，**原始绝对差 `|Δacc| = 0.1139` 个百分点**（远优于 `<= 1.0 pp` 官方硬门槛，**PASS**）。
       - **`--tp 2` 5 学科交叉抽检（752 题：`abstract_algebra`、`anatomy`、`astronomy`、`business_ethics`、`clinical_knowledge`，[iluvatar-mmlu-tp2-spot5.json](platforms/iluvatar/results/official-eval/iluvatar-mmlu-tp2-spot5.json)）**：Baseline **`427/752 = 56.7819%`**，优化版 **`429/752 = 57.0479%`**，**`|Δacc| = 0.2660` 个百分点（PASS）**。
   - **沐曦 C500（64 GB，`xcore1000`，MACA `3.8.4.9`）官方评分口径终版验收（2026-12-16 完成，基于 `4295e9c7` / `c81cd471` / `aad7f151`）**：
     * **B=16 / 长解码补强与 PR 级三仓重构**：保留与容器 `flash_attn 2.6.3` 对齐的最小 24 参 `mha_varlen_fwd` 兼容修复；双 dtype（BF16+FP16）微基准全量标定后，由 6 算子扩至 **8 个高 ROI slot-9 算子**：新增 **Split-KV Paged Decode**（`S4/S16, nw=2`，`page_id.to(ntl.int64)`，动态扩容常驻 `ScratchPool`，零 `mcStreamSynchronize`，`B>=8` 时 `S<=1024` 走 `S4`，非默认流较 linked slot 16 快 **`1.19×–5.62×`**）与 **3D 动态 `token_stride` 融合 Q+K `RotaryEmbedding`**（`nw=1, tokens<=32`，实测 **`1.19×–1.37×`**，V 切片零污染）；重构 **6D 零拷贝钳位 1D 偏置 `Convolution`**（`64×64×16 w4 s2`，`[10,3,14,14364]` `396.6 → 1.71 ms = 231.4×`）、2D `div16` `SiluAndMul`（`BLOCK=2048 w4`，`rows=1..16384` **`1.60×–2.67×`**）、`div16` `FusedAddRmsNorm`（`4096 w4`，`rows=1..16384` **`1.19×–1.87×`**，原位残差零误差）、`div16` 残差/2D 广播 `Add`（`1.35×–4.47×`）、`Gelu`（`none/tanh` `2.40×–3.32×`）与 `LayerNorm`（`2048<width<=4096` `1.70×–1.95×`）。按 `AGENTS.md` §3.7 完成 PR 级重构：`NineToothed` 新增 `program_id`/`divisible_by`/`constexpr_params`/`num_stages`、LLIR ABI 校验与冷加载序列化；`InfiniOps` 整理为 `src/ninetoothed/metax/{build.py, recipes/*.py, views.hpp}` + 8 算子头 + `CacheKey::AbsorbAlignment` + 精干 `tests/metax/`；`InfiniLM` 仅 `siglip_vision.cpp` 单文件 39 行最小安全改造（校验 slot 16 活跃与 16B 对齐）。`libinfiniops.so` 三方 SHA-256 为 `2f2a4a21…`，`test_metax_aot.py` **5/5 PASS**，`tests/metax/run.sh` 全部 8 算子 BF16+FP16、2B 偏移回退、同进程消融与零倒挂回归 **100% PASS**。官方三仓补丁归档至 `platforms/metax/patches/official/`（`NineToothed` 664 行、`InfiniOps` 2,482 行、`InfiniLM` 39 行，`src/base/` 0 改动，`git diff --check` 与独立 `git apply --cached --check` 全通过）。
     * **带图正式 8 测试点（`radar_final.png`，`--tp 1`，`--attn flash-attn`，[metax-bench8-image-final.json](platforms/metax/results/official-eval/metax-bench8-image-final.json)）**：全部 8 点 Prefill 加速 **+159.3%–+198.3%** 均触及 `+10.0` 上限（合计 **`+80.000`**），Decode 全部正收益 **+14.4%–+26.4%**（合计 **`+16.718`**，B=1 ITL `15.38 → 12.27 ms`、`81.47 tok/s`，B=16 ITL `17.84–19.28 → 15.06–16.70 ms`）；8 点得分依次为 `12.530 / 12.504 / 12.638 / 12.420 / 11.846 / 11.443 / 11.793 / 11.544`，**总分 `+96.718`（展示 `+96.7 / 160.0`）**，最大峰值显存 **`39.26 GiB`**（64 GiB 单卡零 OOM）。
     * **纯文本 8 测试点对照（`--tp 1`，[metax-bench8-text-final.json](platforms/metax/results/official-eval/metax-bench8-text-final.json)）**：全部 8 点 Prefill（合计 `+3.998`）与 Decode（合计 `+18.952`，最高 `+40.4%`，B=1 达 `83.87 tok/s`，B=16 达 `1147.08 tok/s`）**16/16 阶段全正零倒挂**，**总分 `+22.950`（展示 `+23.0 / 160.0`）**，最大峰值显存 `29.16 GiB`。
     * **全量 57 学科 MMLU 正式正确性验收（14,042 题，离线缓存，`--tp 1`，[metax-mmlu-full57-final.json](platforms/metax/results/official-eval/metax-mmlu-full57-final.json)）**：因宿主机 GPU 0 驱动层卡在 P9（容器 `/sys` 只读无法热复位），全程在健康 GPU 1 顺序执行：Baseline **`8,307/14,042 = 59.1582%`**（`40.29 min`, `942.25 tok/s`），优化版 **`8,290/14,042 = 59.0372%`**（`32.61 min`, `1166.83 tok/s`, **+23.8%**），**原始绝对差 `|Δacc| = 0.1211` 个百分点**（远优于 `<= 1.0 pp` 官方硬门槛，**PASS**）。
   - **华为昇腾 910B2（2×64 GB，CANN `9.0.0`）官方评分口径终版验收（2026-12-16 完成，基于 `4295e9c7` / `c81cd471` / `aad7f151`）**：
     * **上卡实测、B=16 零倒挂护栏定型与 PR 级三仓补丁**：接续无卡前置工作区并补齐 `InfiniRT -DWITH_CPU=ON`；`NineToothed` AscendC 数值单测 `test_ascendc_backend.py` 在真实 910B2 上 **2/2 PASS**。全量双 dtype（BF16+FP16）微基准实测检出大行 Prefill 倒挂（`16,384` 行下 `SiluAndMul` `0.83×`、`RotaryEmbedding` `0.41×`、`FusedAddRmsNorm` FP16 `0.68×`、`Add` 1D 广播 `[10260,1152]` `0.57×`），据此收紧 4 项 `supports()` 零倒挂护栏（`SiluAndMul <= 256`、`RotaryEmbedding <= 512`、`FusedAddRmsNorm <= 768`、1D 广播 `Add <= 2048`）并经 CMake 重编打包优化版（`libinfiniops.so` 三方 SHA-256 `c289c641…`，官方基线版 `77816c12…`）。重编后全量 8 算子回归、42 组边界零倒挂检验、RoPE 失配回退、Softmax `512/513` 边界、`B=16` Strided/Packed Q 分页解码（`S=255/256/257/1024/2048` + 异长 + 稳态零分配 `delta_bytes=0`）与视觉 FA **100% PASS**（[ascend-task12-regression.json](platforms/ascend/results/official-eval/ascend-task12-regression.json)）。官方终版三仓补丁归档至 `platforms/ascend/patches/official/`（`NineToothed` 1,709 行、`InfiniOps` 2,743 行、`InfiniLM` 仅 `siglip_vision.cpp` 1 文件 51 行，`src/base/` 0 改动，`git diff --check` 与独立 `git apply --cached --check` 全通过）。
     * **带图正式 8 测试点（`radar_final.png`，`--tp 1`，`--attn paged-attn`，实测 `I=32` 有效输入长度为 `688` 与其余三平台一致，[ascend-bench8-image-final.json](platforms/ascend/results/official-eval/ascend-bench8-image-final.json)）**：全部 8 点 Prefill 提速 **`+21.4%–+47.5%`**（合计 **`+24.27`**），Decode 合计 **`+1.52`**（`B=16` 最高 `+6.83%`）；8 点得分依次为 `+4.53 / +3.25 / +2.71 / +2.21 / +4.43 / +3.13 / +2.37 / +3.14`，**总分 `+25.79`（展示 `+25.8 / 160.0`）**；最重点点 8 峰值显存 Baseline **`46,659 MiB`（`45.57 GiB`）** vs 优化版 **`45,967 MiB`（`44.89 GiB`）**，稳居 64 GiB 内且零 OOM。
     * **纯文本 8 测试点对照（`--tp 1`，空载单卡独立复测，[ascend-bench8-text-final.json](platforms/ascend/results/official-eval/ascend-bench8-text-final.json)）**：Decode 7/8 点为正、4 个 `B=16` 点全胜 `+5.06%–+8.82%`（Decode 合计 **`+2.92`**），受单轮超短 Prefill 主机抖动（P2 `41.7 → 58.7 ms`）影响 Prefill 合计 `-2.73`，**总分 `+0.20`（展示 `+0.2 / 160.0`）**，最大峰值显存 `35,195 / 35,159 MiB`。
     * **全量 57 学科 MMLU 正式正确性验收（14,042 题，离线缓存，`--tp 1`，[ascend-mmlu-full57-final.json](platforms/ascend/results/official-eval/ascend-mmlu-full57-final.json)）**：优化版在 Card 1 单进程连续跑完 57 学科 14,042 题且 CANN `plog` 零错误（**`8,287/14,042 = 59.0158%`**）；官方原生基线在长单进程下因上游原生 `RotaryEmbedding` 每次新长度 `aclrtMalloc` 触发 `ErrCode=207001` 泄漏，采用未改动官方基线二进制 `77816c12` 分片（`<=250` 题/进程）双卡无错跑齐全部 57 学科（**`8,264/14,042 = 58.8520%`**），**原始绝对差 `|Δacc| = 0.1638` 个百分点**（远优于 `<= 1.0 pp` 官方硬门槛，**PASS**）。
   - **摩尔线程 MTT S4000（1×48 GB，`mp_22`，MUSA `5.2.0`）官方评分口径终版验收（2026-12-17 完成，基于 `4295e9c7` / `c81cd471` / `aad7f151`）**：
     * **PR 级三仓重构与 `B=16` / 长解码零倒挂定型**：核实 `InfiniOps@c81cd471` 仍需 `stage1-baseline-moore` 5 文件最小原生注册（`NT_OFF`/`NT_ON` 共享原生基线，严格由 `INFINI_OPS_DISABLE_NINETOOTHED=1` 零九齿门控）。按 `AGENTS.md` §3.7 完成 PR 级重构：`InfiniLM` 彻底移除 `infer_engine.cpp` 改动，收敛至 `siglip_vision.cpp` 单文件 64 行（`+38/-4`，含 `INFINI_OPS_DISABLE_NINETOOTHED=1`、16B 对齐与 `kMoore` slot-9 活跃探针）；`NineToothed` 新增 `load_mutex` 冷加载序列化并重构 `test_moore_aot.py`（**7/7 PASS**）；`InfiniOps` 模块化为 `src/ninetoothed/moore/{build.py, recipes/*.py, views.hpp}` + 7 算子头（26 核，零堆分配栈数组 + 按需扩容常驻 `ScratchPool` 消除 `B<=4` 上限 + `page_id.to(ntl.int64)`）。经双 dtype（BF16+FP16）`B=16/S=2048` 微基准 A/B 标定（[moore-task1-b16-ab.json](platforms/moore/results/official-eval/moore-task1-b16-ab.json)）定型零倒挂护栏：`Paged Prefill` 收紧至 `q.size(0)∈[128,32768] && max_seqlen_q>=128`（`16×1024` 达 **`13.69×`**），`SiluAndMul` 收紧至 `rows>=32`（`1.40×–4.12×`），`RoPE` 放宽至 `1<=tokens<=32`（`B=16` **`2.14×`**），`Split-KV Decode` 分档优化（`B<=4` 走 `S4/S16` 最高 **`21.52×`**；`B>4` 走 `bound>=128` 纯 `S4` 省 4× scratch，`B=16, L=256..2048` **`2.33×–4.16×`**），`Residual Add` 维持 `>=524288`。`libinfiniops.so` 三方 SHA-256 为 `23b2e28a…`，`tests/moore/run.sh` **78/78** 双 dtype 双地址零倒挂回归 + 对齐缓存 + `B=16` 动态扩容 + 同进程 0-NT 切换 **100% PASS**（[moore-ops-regression-final.json](platforms/moore/results/official-eval/moore-ops-regression-final.json)）。官方终版三仓补丁归档至 `platforms/moore/patches/official/`（`NineToothed` 917 行、`InfiniOps` 3,128 行、`InfiniLM` 64 行，`src/base/` 0 改动，`git diff --check` 与独立 `git apply --cached --check` 全通过）。
     * **带图正式 8 测试点（`radar_final.png`，`--tp 1`，`--attn paged-attn`，`I=32` 有效输入长度严格 `688`，[moore-bench8-image-final.json](platforms/moore/results/official-eval/moore-bench8-image-final.json)）**：全部 8 点 Prefill 加速 **`+389.2%–+431.5%`** 均触及 `+10.0` 上限（合计 **`+80.000`**），Decode 合计 **`+71.986`**（点 2/3/4/8 满分 `+20.0/20.0`，点 4 Decode `+204.4%`，点 8 Decode `+108.6%`、ITL `129.47 → 62.06 ms`）；8 点得分依次为 `19.300 / 20.000 / 20.000 / 20.000 / 15.722 / 19.086 / 17.877 / 20.000`，**总分 `+151.986`（展示 `+152.0 / 160.0`，五平台最高）**，最大峰值显存 **`38.91 GiB`**（48 GiB 单卡零 OOM）。
     * **纯文本 8 测试点对照（`--tp 1`，[moore-bench8-text-final.json](platforms/moore/results/official-eval/moore-bench8-text-final.json)）**：Prefill 合计 **`+37.929`** + Decode 合计 **`+49.578`**（8/8 点 Decode 全正最高 `+203.4%`，点 3/4/8 满分 `+20.0/20.0`，点 6 单轮短 Prefill 含 76 ms 主机抖动），**总分 `+87.508`（展示 `+87.5 / 160.0`）**，最大峰值显存 `28.68 GiB`。
     * **全量 57 学科 MMLU 正式正确性验收（14,042 题，离线缓存，`--tp 1`，[moore-mmlu-full57-final.json](platforms/moore/results/official-eval/moore-mmlu-full57-final.json)）**：单卡顺序完整跑齐 57 学科（`NT_ON` 后 29 学科按每 6 科独立子进程分片以规避长单进程 `mtgpu` 驱动累积占用）：Baseline **`8,294/14,042 = 59.0657%`**，优化版 **`8,290/14,042 = 59.0372%`**，**原始绝对差 `|Δacc| = 0.0285` 个百分点（仅差 4 题，远优于 `<= 1.0 pp` 官方硬门槛，PASS）**。
   - **NVIDIA L20（单卡 48 GB，驱动可见 46,068 MiB，sm_89）官方终版验收**（2026-12-17，`4295e9c7` / `c81cd471` / `aad7f151`，MiniCPM-V-2_6，`--tp 1 --attn paged-attn`）。
     * **三仓重构与 L20 护栏定型**。候选探测 29 秒，含重编与复验在 9 分钟内完成。参数化 BF16/FP16 配方生成 12 个 AOT 核，沿用 Convolution、Add、Gelu、SiluAndMul 四个 slot-9 算子及同进程严格消融。残差 Add 的最小元素数降至 57,344，`16×3584` 双精度实测约 1.08×。SiluAndMul 新开放 `rows=16, half_width>=16384`，MiniCPM 宽度 18,944 实测 1.56× / 1.61×。FusedAddRmsNorm 保留原生实现。RoPE 原型的相邻 Q/K 依赖未进入派发缓存键，终版保留原生 RoPE 与分页 FlashAttention。InfiniLM 仅在 `siglip_vision.cpp` 增加受 `NT_OFF` 控制的原生视觉 FlashAttention。官方 `bench.py` 由 runner 将旧包名 `infinicore` 绑定到 `infinilm._core`，评测源码与协议照旧。
     * **验收与归档**。NineToothed sm_89 AOT 7/7，通过 `tests/nvidia/run.sh` 的双 dtype 52/52 组 A/B 零倒挂及护栏回归（含 16,384 行、对齐和同进程消融）。[三方 SHA-256](platforms/nvidia/results/official-eval/nvidia-lib-sha256.json) 同为 `88a1785dc05e…`。[双精度回归](platforms/nvidia/results/official-eval/nvidia-ops-regression-final.json) · [Decode 候选实测](platforms/nvidia/results/official-eval/nvidia-decode-probe.json)。三仓补丁分别为 964 / 1,625 / 63 行，均在官方对象上通过 `git diff --check` 与独立索引 `git apply --cached --check`，`InfiniOps/src/base/` 零改动。[官方补丁](platforms/nvidia/patches/official/) · [复现脚本](scripts/nvidia/official_probe/)
     * **带图正式 8 点**。Prefill +80.000，Decode +0.079，总分 **+80.079 / 160**。逐点 `+9.990 / +10.016 / +9.998 / +10.002 / +9.985 / +10.029 / +10.030 / +10.029`。`I=32` 两侧有效输入 688。点 8 TTFT 16378.47 → 5184.19 ms，峰值显存 **38.80 → 38.36 GiB**，两侧零 OOM。[带图 JSON](platforms/nvidia/results/official-eval/nvidia-bench8-image-final.json)
     * **纯文本 8 点**。Prefill +1.241，Decode +0.060，总分 **+1.301 / 160**。逐点 `+0.042 / +0.048 / +0.170 / +0.200 / +0.098 / +0.389 / +0.193 / +0.160`，峰值显存 28.27 GiB。[纯文本 JSON](platforms/nvidia/results/official-eval/nvidia-bench8-text-final.json)
     * **全量离线 MMLU 与模型 Logits**。57 学科、14,042 题，GPU 0 顺序执行 NT_OFF → NT_ON。原始准确率 **8,284/14,042 = 58.9944% → 8,289/14,042 = 59.0301%**，**|Δacc| = 0.0356 个百分点（PASS）**。相同输入 ID 与强制历史的 Teacher-Forcing argmax 匹配为 radar 127/128、纯文本 63/64，均为有限数。[MMLU JSON](platforms/nvidia/results/official-eval/nvidia-mmlu-full57-final.json) · [Logits 和完整输出 token IDs](platforms/nvidia/results/official-eval/nvidia-l20-logits-final.json)
3. **算力券余额与实例状态**：
   - 海光、天数智芯、沐曦、华为昇腾、NVIDIA A100 五平台均已完成对应阶段归档并关机停表。
   - NVIDIA L20 官方终版 17 份产物已回传并逐文件通过双端 SHA-256 校验，可立即关机停表。
   - 摩尔线程 MTT S4000 官方终版全部 12 份产物（3 份官方补丁、5 份结果 JSON、4 份脚本）已回传本地并逐文件通过双端 SHA-256 校验（`/root/autodl-tmp` 占用 `17 GiB`，系统盘 `/` 仅 `242 MiB`），可立即关机停表。

---

## 5. 下一步任务（Phase 4）

- [x] **昇腾 910B2 已封板**：全套补丁、消融、泛化矩阵、Logits 验证与两轮审计归档（§2）。
- [x] **沐曦 C500 已封板**：主控已复核 §3.8 的三仓补丁、实测形状护栏、消融与正确性数据。
- [x] **天数智芯 BI-V150 已封板**：主控最终交叉审计通过，8 个 slot-9 算子与四件套权威数据已归档（§3.11）。
- [x] **摩尔线程 MTT S4000 已封板**：Stage 2B-2 四件套、终版补丁与主控最终交叉审计完成（§3.14）。
- [x] **NVIDIA A100 Stage 2B-2 全量封板完成**（§3.17）。三仓审计打磨、正式消融、泛化矩阵、双参考 Logits 和 Kineto 已归档。
- [x] **NVIDIA A100 已封板**。主控最终交叉审计通过，完成硬件级 memcheck、极端边界与 4K/8K 补充验收（§3.17）。
- [x] **海光 BW1000 Stage 2B-2 验收归档完成**（§3.20）。
- [x] **海光 BW1000 官方终版验收完成**（§3.20、§4）：基于官方指定版本（`4295e9c7`/`c81cd471`/`aad7f151`）完成 `SiluAndMul`/`FusedAddRmsNorm`/`Split-KV` 冲分补强与 74/74 零倒挂回归，带图 8 点 **`+89.3`**、纯文本 8 点 **`+13.6`**、全量 57 学科 MMLU **`|Δacc| = 0.1496 pp`** PASS，三仓官方补丁归档 `platforms/hygon/patches/official/`。
- [x] **天数智芯 BI-V150（2×32 GB）官方终版重构与验收完成**（§3.11、§4）：单卡点 8 显存探底锁定 `--tp 2`，完成 `TP=1/2` 与 `B=1..16` 算子补强及 PR 级三仓重构（`InfiniLM` 仅 1 文件 35 行，`src/base/` 0 改动），`--tp 2` 带图 8 点 **`+136.2`**、纯文本 8 点 **`+90.4`**、全量 57 学科 MMLU **`|Δacc| = 0.1139 pp`**（+ `--tp 2` 5 学科抽检 `0.2660 pp`）全 PASS，官方三仓补丁归档 `platforms/iluvatar/patches/official/`。
- [x] **沐曦 C500（64 GB）官方终版重构与验收完成**（§3.8、§4）：扩至 8 个高 ROI slot-9 算子（新增 Split-KV Paged Decode 与 3D 融合 RoPE，全量 2D `div16` `SiluAndMul`/`FusedAddRmsNorm`/`Add`/`Gelu`/`LayerNorm` 与 6D 钳位偏置 `Conv`）并完成 PR 级三仓重构（`InfiniLM` 仅 1 文件 39 行，`src/base/` 0 改动），`--tp 1` 带图 8 点 **`+96.7`**、纯文本 8 点 **`+23.0`**（32/32 阶段全正零倒挂）、全量 57 学科 MMLU **`|Δacc| = 0.1211 pp`** PASS，官方三仓补丁归档 `platforms/metax/patches/official/`。
- [x] **华为昇腾 910B2（2×64 GB）官方终版重构与验收完成**（§2、§4）：上卡实测检出并收紧 4 项 `B=16` 大 Prefill 零倒挂护栏，完成 PR 级三仓重构（`InfiniLM` 仅 `siglip_vision.cpp` 1 文件 51 行，`src/base/` 0 改动），`--tp 1` 带图 8 点 **`+25.8`**、纯文本 8 点 **`+0.2`**（Decode `+2.9`）、全量 57 学科 MMLU **`|Δacc| = 0.1638 pp`** PASS，官方三仓补丁归档 `platforms/ascend/patches/official/`。
- [x] **摩尔线程 MTT S4000（1×48 GB）官方终版重构与验收完成**（§3.14、§4）：完成 PR 级三仓重构（`InfiniLM` 彻底移除 `infer_engine.cpp`，仅 `siglip_vision.cpp` 1 文件 64 行，`src/base/` 0 改动）与 `B=16/S=2048` 零倒挂护栏定型（78/78 回归 + 7/7 AOT 单测 100% PASS），`--tp 1` 带图 8 点 **`+152.0`**（五平台最高）、纯文本 8 点 **`+87.5`**、全量 57 学科 MMLU **`|Δacc| = 0.0285 pp`** PASS，官方三仓补丁归档 `platforms/moore/patches/official/`。
- [x] **NVIDIA L20 官方终版重构与全量验收完成**（§4）。
- [x] **六平台三仓统一合 PR 与本地静态全检完成**：基于官方锁定 commit（`4295e9c7`/`c81cd471`/`aad7f151`）将 18 份单平台终版补丁干净合为 3 份统一补丁归档至 `submissions/unified-pr/`（`NineToothed` 5,579 行、`InfiniOps` 14,788 行、`InfiniLM` 143 行单文件 `siglip_vision.cpp`；`src/base/` 0 改动；`operator.h` 去重收敛、`ascendc_vec.py` 拆为 4 模块且 8/8 黄金快照逐字节一致、`generate_wrappers.py` 12 组隔离扫描 0 泄漏、154/154 纯 CPU `pytest` 全 PASS），附 3 份 PR 说明稿与 `SMOKE_TEST_CHECKLIST.md`，待主控复核与极速冒烟后正式提上游 PR。
- [ ] **上游三仓正式提 PR & P4-4 起草中期报告（截止 2026-12-25 24:00）**：完成各平台 15 分钟极速冒烟后按规范提交上游关联 PR，并在 `reports/` 整理六平台技术方案、对比数据、正确性证据及 `HONOR_CODE.md` / `REFERENCE.md`。

---

## 6. 近期里程碑

- **2026-12-01**：在昇腾 910B2 锁定六仓库最新上游主分支，打通 `InfiniLM` 静态/分页推理（Qwen2.5 42/42 PASS）与九齿 AscendC 官方测试（2/2 PASS）。
- **2026-12-02**：补齐昇腾视觉 3 算子，正式锁定子题 2 `MiniCPM-V-2_6` 并冻结 Baseline；完成 `msprof` 热点剖析、九齿 AscendC 48 核向量化 + `dav-c220-vec` 纯 AIVEC 升级、8 算子零接口接入、视觉 FlashAttention + 2 MB 巨页修复、零同步分页解码与 FP16/多并发泛化加固。
- **2026-12-03**：闭环两轮独立交叉审计（13 项修复与加固全 PASS）、补齐 `MiniCPM-V-2_6` Teacher-Forcing Logits 验证与严格 0-NT 归因消融，昇腾平台正式封板；完成本地目录规范化整理，并将上下文文档重构为 `AGENTS.md` + `CONTEXT.md` + `HANDOFF.md` 三文件架构。
- **2026-12-07**：完成天数智芯 BI-V150 Stage 2B-2 审计修复、6 处泛化护栏放宽（双 dtype 零倒挂）及四件套全量封板（64 tok Total 1.55× / TTFT 2.56×，128 tok Total 1.41×，9 场景 8/9 胜，Logits 127/128 & 64/64 PASS），通过主控最终交叉审计正式封板。
- **2026-12-08**：完成摩尔线程 MTT S4000 Stage 1 原生基线冻结（64/128 tok Total `10586.74 / 16002.29 ms`、TTFT `5242.30 / 5218.29 ms`、TPOT `81.34 / 83.22 ms`）与 Stage 2A `mtgpu` Triton 3.2 动态 AOT 契约验证（`unset CC` 纯 AOT + `en_wmma=True` 4× WMMA 加速 + 纯 C++ 8/8 通过）及五大金矿微基准（Split-KV Decode `13.23×–29.45×`、Patch Conv `286×`、Vision FA `3.67×`、Paged Prefill `10.15×`、Broadcast Add `3.56×`、Prefill SiluAndMul `2.94×`）。
- **2026-12-09**：完成摩尔线程 MTT S4000 Stage 2B-1 PR 级三仓接入与 Stage 2B-2 审计打磨及全量封板四件套（7 个 slot-9 算子、74 组双 dtype 零倒挂回归 100% PASS、`test_moore_aot.py` 7/7 PASS）；64/128 tok 正式 5 轮实现 **Total 2.79× / 2.50×（TTFT 5.08× / 4.91×、Decode 2.01× / 2.06×）**，9 场景泛化矩阵 **9/9 Total & 9/9 TPOT 全胜**（最高 3.14×），双参考 Logits 达 `126/128` & `64/64`（vs PyTorch）与 `127/128` & `63/64`（vs NT_OFF）。
- **2026-12-12 ~ 12-13**：完成 NVIDIA A100-PCIE-40GB 原生基线冻结、动态 AOT 标定、三仓接入与 Stage 2B-2 全量封板。主控最终交叉审计与补充验收通过（§3.15–3.17）。
- **2026-12-15** 完成海光 BW1000 基线、HIP AOT 标定、三仓接入与 Stage 2B-2 四件套及边界实测（§3.18–3.20）。
- **2026-12-16**：完成海光 BW1000（带图 8 点 `+89.3`、纯文本 `+13.6`、全量 MMLU `|Δacc|=0.1496 pp`）、天数智芯 BI-V150（`--tp 2` 带图 8 点 **`+136.2`**、纯文本 **`+90.4`**、全量 MMLU `|Δacc|=0.1139 pp`）、沐曦 C500（`--tp 1` 带图 8 点 **`+96.7`**、纯文本 **`+23.0`**、全量 MMLU `|Δacc|=0.1211 pp`）与华为昇腾 910B2（`--tp 1` 带图 8 点 **`+25.8`**、纯文本 **`+0.2`**、全量 MMLU `|Δacc|=0.1638 pp`）四平台官方口径终版重构与全量验收。
- **2026-12-17**：完成摩尔线程 MTT S4000（1×48 GB）官方口径 PR 级三仓重构、`B=16/S=2048` 零倒挂定型与全量验收（`--tp 1` 带图 8 点 **`+152.0`**、纯文本 **`+87.5`**、全量 57 学科 MMLU **`|Δacc|=0.0285 pp`** PASS），五平台官方终版验收圆满闭环。
- **2026-12-17** NVIDIA L20 官方终版验收完成。六平台官方口径验收全部齐备（§4）。
- **2026-12-17**：完成六平台三仓统一合 PR、跨平台去重打磨与本地静态全检，产出 3 份统一补丁、3 份 PR 说明稿与 15 分钟冒烟清单归档至 `submissions/unified-pr/`（`src/base/` 0 改动，12 组隔离扫描 0 泄漏，154/154 纯 CPU `pytest` 与 8/8 `ascendc_vec` 黄金快照全 PASS）。
