# CONTEXT.md — 项目背景、架构与技术决策

> **定位**：记录赛题目标、模型与平台策略、三仓库代码归属、上游锁定基线及可复用的核心技术决策。**仅在重大技术或策略决策变更时更新**。

---

## 1. 赛题目标与关键节点

- **赛事**：[InfiniTensor 2026 秋季人工智能大赛](https://www.infinitensor.com/contests/autumn2026) — **九齿开发赛道 1-1**（详见[赛题原文（PDF）](<2026 秋季人工智能大赛【九齿方向】.pdf>)和[评分标准说明（PDF）](赛题1-1：使用九齿（NineToothed）优化九源大模型推理框架（InfiniLM）推理性能评分标准说明.pdf)）。
- **核心目标**：使用 **NineToothed（九齿）** 提升 **InfiniLM** 在指定模型上的端到端推理性能（允许优化算子、替换实现或改进编译器，**必须保持 InfiniOps 公共接口不变**）。
- **评审维度**：正确性为评优门槛；综合考量**多平台适配、端到端性能提升、技术方案深度与实现质量**。
- **关键时间节点**：
  - **2026-12-25 24:00**：中期报告截止。
  - **2027-01-12 ~ 2027-01-25**：九齿赛道评审。
  - 最终 PR 截止时间仍需关注官网。正式评测配置和计分规则见评分标准第 1–3 页。

---

## 2. 模型锁定与多平台战略

### 2.1 锁定模型：子题 2 `OpenBMB/MiniCPM-V-2_6`
- **选型依据**：约 8B 多模态视觉语言模型（BF16 权重 16.21 GB，24 个文件，ModelScope 可直拉），单张 64 GB 加速卡即可完整运行图文推理；且 InfiniLM 已有原生 `minicpmv` 实现和图像处理器。
- **排除原因（单卡首轮对比）**：子题 1 `Qwen3-Next-80B-A3B-Instruct`（BF16 ~160 GB 需多卡通信）与子题 3 `Qwen3.8-27B`（BF16 ~54 GB 逼近单卡 64 GB 上限）暂不作为主攻模型。
- **统一策略**：**锁定同一个 `MiniCPM-V-2_6`**，逐平台完成基线冻结、正确性校验与九齿端到端优化。

### 2.2 六平台推进顺序与算力预算
- 官方涵盖 6 类平台：华为昇腾、天数智芯、沐曦、摩尔线程、海光、英伟达。
- **既定决策**：
  1. **昇腾（Ascend 910B2）**：已作为首个标杆平台彻底封板。
  2. **暂不等待 NVIDIA**（独立审批周期长），将 **¥400 官方算力券**（有效期至 `2027-01-30 00:00`，明确覆盖昇腾、天数智芯、沐曦等）集中投入其余 **4 家国产平台**。
  3. **后续优先级**：优先天数智芯（`iluvatar`）与沐曦（`metax`），再推进摩尔线程（`moore`）与海光（`hygon`）。

---

## 3. 三仓库架构与 PR 提交规划

### 3.1 代码归属矩阵

| 仓库 | 职责边界 | 共用与平台专用代码划分 |
| --- | --- | --- |
| **NineToothed** | 编译器后端如何为目标卡生成高性能核函数 | 优先复用现有后端；目标卡缺少数据类型、向量化或高效 codegen 时改进对应后端。语义一致的 lowering/算子描述可共用。 |
| **InfiniOps** | 算子构建、注册、派发选择与内核启动封装 | 通用九齿算子描述可共用；各平台工具链编译、启动封装、形状/布局护栏留在各自平台目录。**严禁改动 `src/base/` 公共接口**。 |
| **InfiniLM** | 模型前向算子编排、元数据传递与执行快路径 | 共用 `MiniCPM-V` 模型主流程；视觉融合注意力与零同步分页元数据快路径按设备能力启用。 |

### 3.2 工程封板基线与官方评测版本

下表为 2026-12-01 锁定的六仓工程基线，供复现已有封板数据使用。

| 组件 | 分支 | 锁定 Commit SHA |
| --- | --- | --- |
| `InfiniLM` | `main` | `3a630d18024f781d58450ada534c9318ac3c04f9` |
| `InfiniCore` | `main` | `b350edf6d06f6c312ac7eb2c115008799e05e5e6` |
| `InfiniRT` | `master` | `05865f0e342d7b8836665a950b3d3cba8ef815e9` |
| `InfiniCCL` | `master` | `eed517b0a60d820984cdec86773742364665c4d9` |
| `InfiniOps` | `master` | `3eceb3d2991e791591b841075ed169989fd1f16b` |
| `NineToothed` | `master` | `4295e9c767805b619418f9ab8d0692f186772b1b` (`0.26.0`) |

正式评测按评分标准第 1 页指定的三仓提交进行。原始实现与参赛优化均须基于这组版本。

| 仓库 | 官方指定 commit |
| --- | --- |
| InfiniLM | `aad7f15105ac2da588065dec4876ffcf8e84da3f` |
| NineToothed | `4295e9c767805b619418f9ab8d0692f186772b1b` |
| InfiniOps | `c81cd47117ca87bc7675c18117bb43eb25301670` |

### 3.3 PR 组织与提交材料规范
- **分支命名**。评分标准第 4 页表格为 `2026-autumn-<GitHub ID>-<子赛题编号>`，同页示例额外包含 `[赛题1-1]-`。本项目子赛题编号为 `2`，提交前需确认采用哪种写法。
- **PR 标题**。按第 4 页格式 `[2026秋季][赛题号][子赛题编号] GitHub ID` 填写，赛题号为 `1-1`，子赛题编号为 `2`。
- **关联策略**：按 `NineToothed`、`InfiniOps`、`InfiniLM` 分别准备关联 PR，以 `InfiniLM` PR 作为总复现入口并互链；单仓库 PR 可汇总多平台改动并逐平台列出验证证据。
- **必备材料**（归档至 `reports/`）：模型与推理配置、同条件优化前后端到端性能对比、正确性验证证据、技术方案与实现说明、署名的 `HONOR_CODE.md` 及其中要求的 `REFERENCE.md`。

---

## 4. 核心技术决策与跨平台优化范式

昇腾 910B2 全链路实战已沉淀出一套可直接迁移到后续 4 家国产平台的通用打法：

### 4.1 模型运行先决条件
1. **必须启用分页 KV Cache**：`MiniCPMVProcessor` 依赖分页缓存，静态缓存会因 `block_tables` 为空报错；统一配置 `--enable-paged-attn --num-blocks 64 --block-size 256`。
2. **视觉链缺失算子预检**：`MiniCPM-V-2_6` 的 SigLIP + Resampler 链路额外依赖 `Convolution`、`Gelu`、`LayerNorm` 及非因果视觉 `FlashAttnWithKvcache`，在新平台上机第一步应先盘点 `InfiniOps` 对应后端的注册表。
3. **纯贪心正确性对照口径**：与 PyTorch 参考对齐时必须显式设置 `repetition_penalty=1.0`（避开官方 `chat()` 默认 `1.2`），并区分 `gelu`（InfiniLM 默认）与 `gelu_pytorch_tanh`（HuggingFace SigLIP 默认）的微小差异。

### 4.2 端到端两大瓶颈与四步优化范式
`msprof` 硬件剖析表明 `MiniCPM-V-2_6` 的两大核心瓶颈为：
- **TTFT 瓶颈**：约 52.6% 耗时在未融合的 27 层 SigLIP 视觉注意力（`BatchMatMul + Softmax + Muls + Cast + Transpose`）。
- **Decode 瓶颈**：约 37.6% 耗时在 Host 调度气泡与每层流同步（~370 次 launch/tok），剩余 NPU 计算约 88.7% 为访存受限的 `MatMulV2` GEMV 与高频小算子（`RoPE`、`FusedAddRmsNorm`、`SiluAndMul`、`Add` 等）。

**新平台标准四步打法**：
1. **打通基线与冻结基准**：用 [scripts/bench-minicpmv-baseline.py](scripts/bench-minicpmv-baseline.py) 冻结 64/128 tok Baseline，用 PyTorch 参考校验正确性。
2. **定位瓶颈并检查 NineToothed 后端效率**：核对目标平台的九齿后端是否具备多核网格并行、块搬运/向量化、双缓冲与纯计算架构编译目标（避免跨引擎切换屏障）。
3. **三仓协同接入（零接口改动）**：
   - `InfiniOps`：接入九齿高频算子（覆盖 BF16 + FP16），添加零倒挂派发护栏（如超大 Softmax、特定激活近似模式、非紧凑布局自动回退原生实现）和 `INFINI_OPS_DISABLE_NINETOOTHED=1` 严格 0-九齿消融门控。
   - `InfiniLM`：在目标设备启用视觉 FlashAttention，并在分页解码快路径下预拍 CPU 标量序列长度（带 `is_contiguous()` 守卫），消除每层 `D2H + StreamSync`。
4. **泛化矩阵与 Logits 终验**：运行 [scripts/bench-generalization-matrix.py](scripts/bench-generalization-matrix.py)（9 类场景）与 [scripts/verify-minicpmv-logits.py](scripts/verify-minicpmv-logits.py)（Teacher-Forcing Logits 对照），落盘至 `platforms/<platform>/`。

### 4.3 昇腾平台已定型技术方案摘要
- **NineToothed**（[ninetoothed-ascendc-vectorized.patch](platforms/ascend/patches/ninetoothed-ascendc-vectorized.patch)）：新增通用向量化 lowering `ascendc_vec.py`（48 核 AIV 并行、2-stage 乒乓双缓冲、2D 列分块外循环、多行 UB 批归约、低精度快速 `erf`、非浮点 `cast` 与非有限常量安全回退）；工具链统一支持 `dav-c220-vec` 纯 AIVEC 编译（消除 `MIX_AIC` 切换屏障）且保留 `dav-c220-mix` 幂等归一。
- **InfiniOps**（[infiniops-ascend-full.patch](platforms/ascend/patches/infiniops-ascend-full.patch)）：补齐 `Convolution`/`Gelu`/`LayerNorm` 原生算子；单编译单元 + 含 `ccec` 工具链指纹的 SHA-256 缓存接入 8 个九齿算子（BF16 + FP16）；扩展非因果视觉 `FlashAttnWithKvcache` 并修复 `B > 1` strided Q 打包崩溃；`WorkspacePool` 切为 2 MB 巨页 `ACL_MEM_MALLOC_HUGE_FIRST`（消除 5.85× TLB 抖动）并改为 Release 安全抛错。
- **InfiniLM**（[infinilm-ascend-minicpmv-opt.patch](platforms/ascend/patches/infinilm-ascend-minicpmv-opt.patch)）：启用昇腾视觉 FlashAttention，并将均等批次（`B >= 1`）零同步标量分页解码接入 `infer_engine.cpp` / `paged_attn.cpp`。
