# Learn from Move (arXiv:2610.16720) 复现调研结论

> 调研日期：2026-11-30
> 论文：Learn from Move: the Next Step for GUI Agents（复旦大学邱锡鹏团队 / OpenMOSS，arXiv 2026-10-12 挂出，未确认中稿）
> 代码：https://github.com/ti-mm/LearnFromMove
> 数据：https://huggingface.co/datasets/OpenMOSS-Team/LatentGUIWorld

---

## 一、核心事实：LatentLearner-9B 权重未开源

已排查位置（全部确认无模型权重）：

| 排查位置 | 结果 |
|---|---|
| HF 全站搜索 `LatentLearner`（models/datasets/spaces） | 无结果 |
| `ti-mm` 组织在 HF 的全部仓库 | 全部为空 |
| `ti-mm` 在 GitHub 的全部 7 个仓库 | 只有代码仓库，无模型仓库 |
| LearnFromMove 的 issues / releases | 零 issue、零 release |
| `OpenMOSS-Team` 组织全部 100+ 模型 | 只有 MOSS 系列（TTS/音频/NLP），无 GUI 模型 |
| `OpenMOSS-Team/LatentGUIWorld` 数据集文件树 | 只有场景数据 + manifest + SFT 训练数据，**无权重** |
| arXiv 论文全文 | 只声明发布代码仓库与 benchmark 数据集，无权重发布表述 |

作者开源了：**环境运行时代码、评估/训练代码、900 个测试 episodes、24,000 条训练轨迹（含 47GB 图像）**。
未开源：LatentLearner-9B（SFT 版）、RL 版、各消融 checkpoint、grounding-MOVE 模型。

---

## 二、论文贡献分层：什么在权重里，什么在外部

### 层 1：Benchmark 本身（100% 外置，任何模型可测）

LatentGUIWorld 六环境（Drag / Ten-Choice / Rotation 各一对，1280×720，Playwright 浏览器实现）
+ I₀/I₁/I₂ 证据分类法 + 900 测试集 + 评估协议（12 轮、3 截图、strict first-release）。

**I₀**：先验知识+当前观察即可决策；**I₁**：探针动作直接揭示隐藏语义（hover 显示内容）；
**I₂**：必须把"自己的动作"和"引起的视觉变化"关联起来才能推断隐藏动力学（episode 级未知增益/映射）。

论文最有冲击力的发现不依赖它自己的模型——**所有前沿模型在 I₂ 上系统性崩塌**：

| 模型 | 外倾 Drag (I₀) | 内倾 Drag (I₂) | Δ | 外倾 TC (I₁) | 内倾 TC (I₂) | Δ | 内环 Rot (I₂) | 外环 Rot (I₂) | I₂ 平均 | 总体 |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-5.6-Sol | 100.0 | 4.7 | -95.3 | 100.0 | 0.7 | -99.3 | 18.0 | 5.3 | 7.2 | 38.1 |
| GPT-6 Astra | 100.0 | 2.0 | -98.0 | 100.0 | 56.0 | -44.0 | 65.3 | 56.7 | 45.0 | 63.3 |
| Claude Opus 5 | 100.0 | 0.0 | -100.0 | 100.0 | 1.3 | -98.7 | 32.7 | 16.7 | 12.7 | 41.8 |
| Kimi-K3 | 100.0 | 6.0 | -94.0 | 100.0 | 3.3 | -96.7 | 25.3 | 6.0 | 10.2 | 40.1 |
| DeepSeek-V4.1-Flash | 80.0 | 0.0 | -80.0 | 19.3 | 1.3 | -18.0 | 0.7 | 0.7 | 0.7 | 17.0 |
| Qwen-CUA | 99.3 | 0.7 | -98.7 | 92.7 | 1.3 | -91.3 | 0.0 | 0.7 | 0.7 | 32.4 |
| GUI-Owl-1.5-32B-Think | 59.3 | 0.0 | -59.3 | 8.0 | 1.3 | -6.7 | 1.3 | 1.3 | 1.0 | 11.9 |
| UI-TARS-1.5-7B | 34.0 | 0.0 | -34.0 | 8.7 | 1.3 | -7.3 | 2.7 | 2.7 | 1.7 | 8.2 |
| DART-GUI-7B | 21.3 | 0.0 | -21.3 | 9.3 | 0.7 | -8.7 | 3.3 | 3.3 | 1.8 | 6.3 |
| EvoCUA-32B | 7.3 | 0.0 | -7.3 | 14.7 | 0.0 | -14.7 | 2.0 | 2.0 | 1.0 | 4.3 |
| OpenCUA-72B | 32.7 | 0.7 | -32.0 | 9.3 | 0.7 | -8.7 | 0.0 | 0.0 | 0.3 | 7.2 |
| Qwen3.5-9B（原生底座） | 0.7 | 0.0 | -0.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |
| **LatentLearner-9B（SFT）** | 96.0 | 41.3 | -54.7 | 99.3 | 40.7 | -58.7 | 11.3 | 11.3 | 26.2 | 50.0 |

（TC = Ten-Choice；Rot = Rotation。Rotation 采用 strict first-release 评分。）

### 层 2：Move 动作接口（环境端已外置；增益数字在权重里）

动作三原语分离：`MOVE(p)` / `MOUSE_DOWN` / `MOUSE_UP`，每个原语执行后返回新观测（式 2/3），
click/drag 宏仍可用但中间无决策点。接口已在开源环境代码中实现，评估器为 GPT-5.6-Sol
单独暴露过 mouse_down/mouse_up 函数、为 DeepSeek-V4.1 定制过 six-action JSON schema——
**外部模型也能用 Move 接口**。

但量化证据（消融表，全部来自 LatentLearner 权重，**不可复现**）：

| 设置 | Move 接口 | 迭代交互数据 | 总体成功率 |
|---|---|---|---|
| 范式消融 | ✗（捆绑 click/drag） | ✗ | 19.6% |
| 数据消融 | ✓ | ✗（每阶段仅 1 次 move） | 27.6% |
| LatentLearner-9B 完整版 | ✓ | ✓ | **50.0%** |

### 层 3：训练配方（方法学外置；效果 = 权重，不可复现）

规则脚本生成 24k 迭代探索轨迹 + 教师 Think 标注 → SFT → GRPO RL。
训练数据与训练代码均已开源，但训练产物不可得：

| 对比 | SFT 后 | RL 后 |
|---|---|---|
| 内倾 Drag | 41.3% | **92.0%**（单环境专家 93.3） |
| 内倾 Ten-Choice | 40.7% | **75.3%**（单环境专家 78.0） |
| 内环 Rotation | 11.3% | **27.3%** |
| 外环 Rotation | 11.3% | 11.3% |
| 增益补偿 Pearson 相关（内倾 Drag） | 0.610 | **0.803** |

grounding 五基准（Qwen3-VL-8B 底座，同样不可复现）：

| 模型 | ScreenSpot-Pro | ScreenSpot-v2 | MMBench-GUI | UI-Vision | OSWorld-G | 平均 |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B 原生 | 55.98 | 94.42 | 83.67 | 27.65 | 65.29 | 65.40 |
| + 常规 SFT | 54.84 | 94.26 | 83.31 | 27.76 | 65.29 | 65.09 |
| + Move SFT | 55.72 | 94.18 | 83.11 | 28.13 | 62.94 | 64.82 |
| + 常规 RL | 56.42 | 94.73 | 84.59 | 31.19 | 66.67 | 66.72 |
| + Move RL | **58.06** | **95.28** | **84.89** | 30.37 | **68.24** | **67.37** |

### 层 4：Prompt 层发现（100% 外置，零训练可复现）

论文 Table 3：给 GPT-6 Astra 的任务指令追加两句话
（"Before attempting to solve the task, first explore the environment." +
"The current environment is egocentric."），同样 50 集/环境：

| 内倾任务 | Baseline | 加 Prompt | 提升 |
|---|---|---|---|
| Ten-Choice | 28/50 (56%) | 41/50 (82%) | **+26pp** |
| Drag | 1/50 (2%) | 11/50 (22%) | **+20pp** |

论文只在 GPT-6 Astra 上做过此消融——**在其他模型上复测属于论文没做过的增量实验**。

### 层 5：行为分析工具（外置）

`--gain-analysis` + `latentguiworld.pearson` 的"误差归一化命令 vs 理想增益补偿 1/g"
Pearson 分析方法在代码里，可对任何模型的轨迹运行。

---

## 三、UI-TARS / GUI-Owl 在论文中的评测方式（重要澄清）

**两者都是零训练、公开权重直接推理，不是重新训练。**

证据：
1. Table 2 的分组结构：`GUI agents based on general-purpose models` /
   `GUI-specialized agents`（Qwen-CUA、GUI-Owl-1.5-32B-Think、UI-TARS-1.5-7B、DART-GUI-7B、
   EvoCUA-32B、OpenCUA-72B）/ `Backbone baseline and our models`——**只有 LatentLearner 系列
   在 "our models" 组**，且论文明确 "The reported benchmark model ... receives no RL updates"。
2. 论文 5.1 节："For GUI-specialized models, **we follow the official evaluation schemas** and
   provide additional tools when the official action space is insufficient"——用各自官方动作
   schema 接入，不改权重。
3. 论文中被训练过的模型只有：Qwen3.5-9B→LatentLearner（benchmark SFT/RL/消融）、
   Qwen3-VL-8B→grounding 系列。UI-TARS/GUI-Owl 的名字从未出现在训练章节。
4. DeepSeek-V4.1-Flash 同样零训练，因无官方 computer-use schema，论文给它定制了
   six-action JSON schema（`DeepSeek-V4.1-Flash uses our six-action JSON schema, as no
   official computer-use schema was available`）。

因此：**复跑 UI-TARS / GUI-Owl 只是对论文已有数字的验证，没有信息增量**，用户的判断正确。

---

## 四、商用 API 模型替代方案（本实验采用）

用 OpenAI 兼容代理调用商用多模态模型（DeepSeek-V4.1-Flash），零训练推理接入评估框架。

**能测到的**：
- 层 1：外部模型在六环境上的表现，直接对齐论文 Table 2 的 DeepSeek-V4.1-Flash 行
  （80.0 / 0.0 / 19.3 / 1.3 / 0.7 / 0.7，总体 17.0%）——因为论文给 DeepSeek 用的就是
  six-action JSON schema + 相同协议，**数字直接可比，这是最强的对齐点**
- 层 2：Move 接口对外部模型的可用性（six-action 就是 Move 原语 + click）
- 层 4：探索 prompt 消融在 DeepSeek 上的效果（论文只在 GPT-6 上做过，属增量实验）
- 层 5：gain-analysis 行为分析

**测不到的**：层 3 的全部训练增益（SFT 41.3%→50.0% 的总体水平、RL 92.0%/75.3%、
grounding +0.65pp）——这些凝聚在 LatentLearner 权重里。

---

## 五、硬件可行性备忘（CPU-only 服务器）

机器：64 核 / 251GB RAM / 79GB 可用磁盘 / 无 GPU。

| 模型 | 底座 | 权重体积 | CPU 结论 |
|---|---|---|---|
| UI-TARS-1.5-7B | Qwen2.5-VL 8B | bf16 ~16GB；GGUF Q4 ~5.5GB | 可行（llama.cpp，8~15 tok/s），单集 10~30 分钟 |
| GUI-Owl-1.5-32B-Think | 32B（Mobile-Agent-v3.5 系） | bf16 ~65GB；Q4 ~20GB | 勉强（3~6 tok/s），不推荐 |
| LatentGUIWorld 环境 | Playwright/Chromium | — | 纯 CPU，无压力 |

本地开源模型路线的结论：小规模（--limit 5）可行，全量 900 集不现实（150~450 小时）。
商用 API 路线彻底绕开本地推理瓶颈，且与论文 DeepSeek 评测协议同构。
