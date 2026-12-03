# HANDOFF.md — 当前进度、权威数据与下一步

> **最后更新**：2026-12-03（北京时间）
> **一句话状态**：**昇腾 910B2（子题 2 `MiniCPM-V-2_6`）已彻底封板并通过两轮独立交叉审计**，全部终版补丁与 JSON 已校验落盘本地，昇腾实例可保持关机；下一步进入 **Phase 4：拓展第二家国产平台（天数智芯 / 沐曦）并准备 12/25 中期报告**。

---

## 1. 六平台进度总览

| 平台 | 目录 | 状态 | 当前说明 |
| --- | --- | --- | --- |
| **华为昇腾（Ascend 910B2）** | `platforms/ascend/` | **已封板** | 全链路优化、9 场景泛化矩阵、Logits 验证与 2 轮独立审计全部通过，本地完整归档 |
| **天数智芯（Iluvatar）** | `platforms/iluvatar/` | **下一步优先** | 在 ¥400 算力券范围内，待租用实例启动 Phase 4 |
| **沐曦（MetaX）** | `platforms/metax/` | **下一步优先** | 在 ¥400 算力券范围内，与天数智芯择一先行 |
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

## 3. 遗留问题与待确认项

1. **上游视觉 Padding Mask（已知上游行为，非昇腾专属）**：`InfiniLM` 上游 `siglip_vision.cpp` 与 `resampler.cpp` 在混排不同长度图像切片时未构造 `tgt_sizes` 有效 key mask，padding 位置会参与 softmax。目前保持与上游一致；若后续跨平台发现混排精度问题，可在 `InfiniLM` 公共层统一修复并对比 PyTorch。
2. **官方评判细则待发布**：最终 PR 截止时间、性能计分公式、官方基准输入集与容差阈值需关注官网更新。
3. **算力券余额与实例状态**：
   - 原昇腾实例（`dengjia-ascend910b-node01`，工作目录 `/data/infinitensor-upstream`，SSH：`ssh -p 32222 'root+vm-5lVbsRmbvxgp2C8w@36.141.21.142'`）可保持关机省费；关机 36 小时后自动销毁，本地已持有全部可复现补丁与结果。
   - 开启 Phase 4 前先核对模力方舟剩余算力券余额及天数智芯/沐曦可用镜像。

---

## 4. 下一步任务（Phase 4）

- [ ] **P4-1 选型并启动第二家国产平台**：在模力方舟确认**天数智芯（`iluvatar`）或沐曦（`metax`）**实例规格与镜像，验证编译器工具链、PyTorch 与 `InfiniLM`/`NineToothed` 上游支持状态。
- [ ] **P4-2 冻结第二平台基线与正确性**：拉取 `MiniCPM-V-2_6`，盘点缺失算子并跑通端到端图文推理，复用 `scripts/bench-minicpmv-baseline.py` 冻结基线并保存至 `platforms/<platform>/results/`。
- [ ] **P4-3 热点剖析与九齿优化闭环**：套用 `CONTEXT.md` §4.2 的四步范式，完成该平台的九齿算子优化、严格 0-NT 消融、9 场景泛化矩阵与 Logits 校验，补丁与 JSON 校验回传本地。
- [ ] **P4-4 起草中期报告（截止 2026-12-25 24:00）**：在 `reports/` 中整理昇腾 + 第二平台的技术方案、对比数据与正确性证据，并准备 `HONOR_CODE.md` / `REFERENCE.md` 草稿。

---

## 5. 近期里程碑

- **2026-12-01**：在昇腾 910B2 锁定六仓库最新上游主分支，打通 `InfiniLM` 静态/分页推理（Qwen2.5 42/42 PASS）与九齿 AscendC 官方测试（2/2 PASS）。
- **2026-12-02**：补齐昇腾视觉 3 算子，正式锁定子题 2 `MiniCPM-V-2_6` 并冻结 Baseline；完成 `msprof` 热点剖析、九齿 AscendC 48 核向量化 + `dav-c220-vec` 纯 AIVEC 升级、8 算子零接口接入、视觉 FlashAttention + 2 MB 巨页修复、零同步分页解码与 FP16/多并发泛化加固。
- **2026-12-03**：闭环两轮独立交叉审计（13 项修复与加固全 PASS）、补齐 `MiniCPM-V-2_6` Teacher-Forcing Logits 验证与严格 0-NT 归因消融，昇腾平台正式封板；完成本地目录规范化整理，并将上下文文档重构为 `AGENTS.md` + `CONTEXT.md` + `HANDOFF.md` 三文件架构。
