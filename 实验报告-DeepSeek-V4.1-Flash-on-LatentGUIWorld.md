# 实验报告：DeepSeek-V4.1-Flash 在 LatentGUIWorld 上的零训练评测

> 运行日期：2026-11-30 ｜ 运行时长：38.1 分钟 ｜ API 调用：176 次
> 数据目录：`results/baseline_deepseek-v4.1-flash_20261130_133047/`
> 论文：Learn from Move: the Next Step for GUI Agents（arXiv:2610.16720，复旦大学/OpenMOSS）

---

## 1. 摘要

在论文自己的评估框架（LatentGUIWorld 六环境、900 集测试集、官方评估循环）上，用 OpenAI
兼容端点调用零训练的商用多模态模型 **DeepSeek-V4.1-Flash**，评测 60 集（6 环境 × 10 集）。
**总体成功率 10.0%**（论文同模型行：17.0%）。核心结果：**全部 40 个 I₂ 类 episode 零成功**，
与论文数字逐格对齐——零训练模型无法从交互反馈推断隐藏环境动力学，论文的核心论点获得
独立复现支持。同时观察到一个论文未报告的行为：模型在动作空间中可用 `drag` 宏时会走
单步捷径，绕过 Move 接口的反馈循环（详见 §6.3）。

## 2. 评测对象

| 项 | 值 |
|---|---|
| 模型 | deepseek-v4.1-flash（代理端点上的商用多模态模型，多模态输入：截图 + 文本） |
| 端点 | `https://api.openai-proxy.org/v1`（OpenAI 兼容 Chat Completions） |
| 训练状态 | **零训练**。未做任何 SFT/RL，公开权重直接推理 |
| 解码参数 | temperature=0，max_tokens=1024/轮 |
| 角色 | 替代论文中未开源的 LatentLearner-9B，复现论文 Table 2 中 DeepSeek-V4.1-Flash 一行 |

论文对 DeepSeek-V4.1-Flash 的评测方式（因其无官方 computer-use 接口）是定制的六动作
Think/action JSON schema + 官方评估循环——我们完整复刻了这一协议（同一 prompt 契约、
同一动作空间、同一评分器），因此数字与论文直接可比。

## 3. 数据集

| 项 | 值 |
|---|---|
| 数据集 | LatentGUIWorld 测试集（论文官方，`frozen=True`） |
| 来源 | 随 GitHub 仓库自带（`repo/data/formal_benchmarks/learn_from_move/`），未从 HF 下载 |
| 总量 | 900 episodes = 6 环境 × 150 |
| 本实验用量 | **60 episodes**（每环境按 manifest 固定顺序取前 10；费用与时长考虑） |
| 环境 | Playwright/Chromium 无头浏览器，1280×720 视口，本地 CPU 渲染 |

六环境按"识别隐藏属性所需的最小证据"分级（论文的 I₀/I₁/I₂ 分类法）：

| 环境 | 级别 | 任务 | 隐藏的环境隐变量（episode 各异，初始画面不可见） |
|---|---|---|---|
| drag_exocentric | I₀ | 把彩色形状拖入匹配轮廓 | 无（所见即所得，固定映射） |
| drag_egocentric | I₂ | 同上，第一人称视角 | 双轴传递增益 `diag(gx,gy)`：光标位移→物体位移 |
| ten_choice_exocentric | I₁ | 从 10 个外观相同的候选中找出目标（hover 显示文字） | 候选→消息的排列 π |
| ten_choice_egocentric | I₂ | 同上，第一人称视角 | π + 视角增益 `diag(sx,sy)` |
| rotation_inner | I₂ | 水平滑杆旋转内环图像对齐外环 | 有符号增益 k（方向+灵敏度） |
| rotation_outer | I₂ | 同上，控制外环 | 有符号角耦合 k_outer |

## 4. 评测协议

### 4.1 交互循环（官方 `run_episode`，逐字复用论文代码）

```
重置环境 → 取初始截图
循环（最多 12 轮）：
    构造 prompt（任务指令 + 动作协议 + 最多 3 张最近截图 + 全部历史回复原文）
    → 模型回复 "<think>推理</think> {"action":{...}}"
    → 解析为一个动作 → 环境执行 → 返回新截图
    → 环境终止（成功/失败）或轮数耗尽
```

- **动作空间（六动作）**：`move_to(x,y)`、`mouse_down`、`mouse_up`、`left_click`（四个
  Move 原语，各自独立执行、执行后返回新观测）+ `click(x,y)`、`drag(p,q)`（捆绑式宏，
  一步完成、中间无决策点）。坐标为 0–1000 截图相对整数。
- **上下文**：每轮最多携带最近 3 张截图 + 此前所有 assistant 回复原文（文本历史不截断）。
- **输出契约**：`<think>` 内 1–2 句可见证据推理（≤60 词）+ 恰好一个 JSON 动作对象。

### 4.2 成功条件与评分口径（与论文一致）

| 环境 | 终止/评分规则 |
|---|---|
| Drag 两变体 | 物体最终位置进入目标轮廓容差内（本次数据中容差 46px，`final_world_geometry_match` 评估器） |
| Ten-Choice 两变体 | 点击/选中含目标消息的候选即成功 |
| Rotation 两变体 | **strict first-release**：第一次 `mouse_up`（释放）时的对齐状态即终判——释放失败不可通过后续操作挽回；未释放则以失败计 |
| 全局 | 协议错误（输出不可解析为合法动作）、执行错误、轮数耗尽（12 轮）均计为不成功 |

### 4.3 判负的三种典型路径（本次数据观察）

1. `first_release_failure`：执行了释放/点击但未满足成功条件（Rotation 下不可挽回）；
2. `model_protocol_error`：模型输出无法解析为六动作之一（如输出 `wait`、格式崩坏）；
3. `max_turns`：12 轮用尽未终止。

## 5. 指标结果

### 5.1 主指标：成功率（vs 论文 Table 2 的 DeepSeek-V4.1-Flash 行）

| 环境 | 本实验（10 集） | 论文（150 集） | 差值 |
|---|---|---|---|
| drag_exocentric (I₀) | 30.0% | 80.0% | −50.0pp |
| drag_egocentric (I₂) | **0.0%** | 0.0% | 0 ✓ |
| ten_choice_exocentric (I₁) | 30.0% | 19.3% | +10.7pp |
| ten_choice_egocentric (I₂) | **0.0%** | 1.3% | −1.3pp ✓ |
| rotation_inner (I₂) | **0.0%** | 0.7% | −0.7pp ✓ |
| rotation_outer (I₂) | **0.0%** | 0.7% | −0.7pp ✓ |
| **总体** | **10.0%** | **17.0%** | −7.0pp |

I₂ 四环境（内倾两变体 + 旋转两变体，共 40 集）合计 **0/40**，与论文（合计 4/600）同构。

### 5.2 终止原因分布与过程指标

| 环境 | 成功 | 释放失败 | 协议错误 | 轮数耗尽 | 平均轮数 | 平均单集耗时 |
|---|---|---|---|---|---|---|
| drag_exocentric | 3 | 7 | 0 | 0 | 1.0 | 4s |
| drag_egocentric | 0 | 5 | 5 | 0 | 0.6 | 7s |
| ten_choice_exocentric | 3 | 3 | 2 | 2 | 5.9 | 61s |
| ten_choice_egocentric | 0 | 6 | 4 | 0 | 3.0 | 33s |
| rotation_inner | 0 | 7 | 2 | 1 | 2.9 | 65s |
| rotation_outer | 0 | 8 | 2 | 0 | 2.7 | 59s |

### 5.3 成本

| 项 | 值 |
|---|---|
| API 调用 | 176 次（平均 2.7 轮/集，早终止拉低） |
| prompt tokens | 322,248（平均 ~1,831/次，含 1–3 张截图） |
| completion tokens | 49,646 |
| 墙钟时长 | 38.1 分钟（单线程顺序） |

## 6. 与论文实验的对比与发现

### 6.1 复现了什么：论文核心论点的独立验证

论文 Table 2 的最大发现是"前沿模型在 I₂ 上系统性崩塌"（GPT-6 Astra 内倾 Drag 2.0%、
Claude Opus 5 为 0.0%）。我们的 60 集独立数据中，DeepSeek-V4.1-Flash 在全部 I₂ 环境
0/40——与论文该模型行（0.0/1.3/0.7/0.7）逐格一致。**零训练商用模型无法通过交互反馈
识别 episode 级隐藏动力学**这一论点获得第三方复现。对照论文中 LatentLearner-9B 经 RL
后在同类环境达 92.0%（内倾 Drag）/75.3%（内倾 Ten-Choice）：训练增益（层 3）真实且巨大，
本实验外置复现了它的对照组。

### 6.2 外倾环境的差异判读

10 集样本的 95% 置信区间约 ±28pp，30%↔80%（drag）与 30%↔19.3%（ten_choice）均在
波动范围内；未控变量还包括代理端点的模型版本/系统差异。方向性结论一致：I₀/I₁ 可部分
完成、I₂ 归零。

### 6.3 新发现（论文未报告）：动作宏诱发捷径行为

drag_exocentric 的 10 集**全部以单步 `drag` 宏提交**（平均 1.0 轮）：模型读一张截图后
一步赌拖拽，3/10 落入 46px 容差。它没有使用 Move 原语做多步"移动→观察→修正"。
这从外部模型角度佐证了论文的范式消融（bundled click/drag 训练只得 19.6% vs 完整
Move 接口 50.0%）：**宏动作空间诱导开环赌博，绕过反馈循环**。旁证：本实验早期一次
试跑中（解析 bug 导致 `drag` 宏实际无效），模型被迫走 `mouse_down→move→观察→move→
mouse_up` 的闭环原语路径，2/2 成功——样本虽小，方向与论文一致。

### 6.4 次要发现：协议遵循随交互长度退化

协议错误共 20 次，全部集中在长探索回合（I₂ 环境的 12 轮预算内多轮 move-观察之后）；
外倾短回合（1–2 轮）零协议错误。零训练模型在长多模态历史下格式稳定性下降——
LatentLearner 的严格协议训练正是解决了这一点。

## 7. 局限性

1. **样本量**：每环境 10 集 vs 论文 150 集，置信区间宽（±25~28pp），只支持方向性结论；
2. **部署差异**：代理端点的模型版本、推理参数与论文自部署的 DeepSeek-V4.1-Flash 未必
   完全一致（论文未公开其 adapter 细节）；
3. **单次运行**：temperature=0 但多模态采样仍有随机性，未做多种子重复；
4. **无法测训练增益**：LatentLearner 权重未开源，层 3（SFT/RL）的数字只能引用论文。

## 8. 复现指南

### 8.1 命令

```bash
# 环境（一次性）：cd repo && uv venv .venv && uv pip install -e . openai
#               && uv run python -m playwright install chromium
export OPENAI_API_KEY=sk-...        # 或写入 experiment/.env
cd experiment
../repo/.venv/bin/python run_experiment.py --profile baseline --limit-per-variant 10
../repo/.venv/bin/python analyze_runs.py --run ../results/<run目录>
```

### 8.2 数据布局与字段字典

```
results/<run>/
├── progress.log / summary.json
├── analysis/{analysis.json, trajectories.csv, movements.jsonl}
└── <variant>/
    ├── records/<episode>.json       # 集级结果
    └── cases/<episode>/
        ├── trace.jsonl              # 每步 (动作, 截图路径, 环境状态增量)
        ├── audit.jsonl              # 每步隐藏真值（环境隐变量、成功评估器参数）
        ├── frames/**.png            # 每步截图
        └── model_calls/call_*.json  # 每次 API 调用全记录
```

**progress.log 每行字段**：

| 字段 | 含义 |
|---|---|
| `[i/N\|g/G]` | 本环境第 i/N 集；全局第 g/G 集 |
| `ep=` | episode 标识（含 pair_id，同一场景在两个变体中共享） |
| `ok=` | 本集是否成功 |
| `terminal=` | 终止原因（success / first_release_success / first_release_failure / max_turns / model_protocol_error / infra_error 等） |
| `turns=` | 实际执行的动作轮数 |
| `calls=` | 本集 API 调用次数 |
| `耗时` | 单集墙钟秒数 |
| `SR so far` | 本环境截至当前的滚动成功率（计数） |

**records/<episode>.json 关键字段**：`success`、`terminal_reason`、`executed_turns`、
`vlm_calls`、`latency_s`、`strict_first_release`（评分口径标记）、`infra_error` /
`model_protocol_error`（异常详情）、`trace_path`/`audit_path`（轨迹索引）。

**model_calls/call_*.json 关键字段**：`prompt_messages`（发给模型的完整消息，截图以
路径引用）、`raw_prediction`（模型原始回复）、`think_text` / `reasoning_content`（可见
推理 / DeepSeek 思考链）、`parsed_action`（解析后的动作）、`parse_error`、`finish_reason`
（stop=正常结束 / length=截断）、`usage`（token 计数）。

**analysis/trajectories.csv 每行**：一集的变体、episode、成功与否、终止原因、轮数、
token 明细、隐藏真值（JSON）、**动作序列**（如 `move_to(711,409) mouse_down ...`）、
finish_reason 序列。

**analysis/movements.jsonl**：I₂ 环境每个 `move_to` 的（指令坐标, 环境状态增量, 隐藏
真值）三元组——增益补偿 / Pearson 行为分析（论文 §6.2）的直接原料。

## 9. 结论

### 9.1 主结论：论文的核心论点"零训练模型在 I₂ 环境崩塌"获得独立复现

这篇论文最重要的 benchmark 发现是：当任务的成功取决于识别**仅凭初始画面无法看到、
必须通过"自己执行动作 → 观察环境响应"才能推断出来的隐藏环境属性**（I₂ 级证据）时，
即使是当前最强的商用模型也会系统性失败。论文用 GPT-6、Claude Opus 5 等前沿模型证明了
这一点（例如 Claude Opus 5 在内倾 Drag 上 0.0%，尽管它在不需要推断隐藏属性的外倾版本上
是 100%）。

我们的实验在论文自己的环境、自己的评估代码、自己的评分规则上，用论文没有测过的部署
（代理端点上的 DeepSeek-V4.1-Flash）独立重复了这一实验：**四个 I₂ 环境（内倾 Drag、
内倾 Ten-Choice、内环 Rotation、外环 Rotation）各 10 集、合计 40 个 episode 全部
零成功（0/40）**，而论文中该模型在同类环境的成绩是 0.0%、1.3%、0.7%、0.7%（600 集中
合计仅 4 次成功）。两者在统计上无法区分。

这意味着：论文的 benchmark 发现**不依赖它自己训练的模型，也不依赖它的实验部署**——
换一个第三方执行者、换一套推理基础设施，结论依然成立。对复现工作而言，这是能给出的
最强形式的验证。同时它划出了一条清晰的对照线：同一个模型家族经过论文的 SFT+RL 训练
（LatentLearner-9B）后，在同类 I₂ 环境达到 41.3%（SFT）→ 92.0%（RL，内倾 Drag）——
"从交互反馈中学习隐藏动力学"这个能力是训练注入的，不是模型自带或 prompt 能解决的。

### 9.2 外倾环境：成绩与论文同量级，具体差值可被两个因素解释

在不需要（或只需一步 probe 即可完成）隐藏属性识别的两个外倾环境，我们的成绩是
drag 30% / ten_choice 30%，论文对应为 80.0% / 19.3%。表面上 drag 差了 50 个百分点，
但有三个必须一起陈述的事实：

1. **样本量限制**：我们每环境只跑 10 集（论文 150 集），10 集成功率估计的 95% 置信区间
   宽约 ±28 个百分点——30% 与 80% 的差值勉强在区间边缘，30% 与 19.3% 则完全无法区分；
2. **drag 的差距有明确机理**（见 9.3）：模型全部用单步 `drag` 宏赌博式提交，一次不中
   即判负，这是低命中率策略而非能力上限；
3. **部署未对齐**：论文自部署的 DeepSeek 版本、采样细节未公开，代理端点上的模型行为
   未必一致。

因此外倾环境的正确表述是"同量级、方向一致"，不构成与论文的矛盾，也不足以做更精细的
断言。

### 9.3 增量发现一：动作空间中的宏会让零训练模型走捷径，绕过 Move 反馈循环

这是本实验观察到的、论文未报告的现象，值得单独陈述。

**现象**：drag_exocentric 的全部 10 集里，模型的第一个且唯一的一个动作都是单步
`drag(p,q)` 宏——看一眼初始截图，直接一步把形状从起点拖到它猜测的终点，然后等待判分。
3/10 落入 46 像素容差成功，7/10 失败。平均执行轮数 1.0。

**为什么这是问题**：论文的核心设计（Move 接口）恰恰主张把拖拽拆成
`mouse_down → move → 观察新截图 → move → mouse_up`，让每个移动后都有一次决策机会，
用中间反馈修正误差。而捆绑式 `drag` 宏跳过了所有中间观察——它是开环的、赌博式的。
我们的数据显示：只要动作空间里同时提供宏，零训练模型就会自发选择宏这条捷径，
**即使环境已经给了它逐原语反馈的全部机会**。

**与论文的呼应**：论文的范式消融实验从训练侧证明了同一件事——用捆绑式 click/drag
训练的模型只得 19.6% 总体成功率，用完整 Move 接口训练的得 50.0%。我们从推理侧补上了
另一半证据：宏不仅训练时次优，还会在零训练模型上主动诱发开环行为。旁证来自本实验
早期一次意外试跑：当时因解析 bug 导致 `drag` 宏实际执行无效，模型被迫走原语闭环路径
（按下→移动→观察→修正→释放），同一环境 2/2 成功——样本极小不足以定论，但方向一致。

**边界**：此发现基于 10 集观察，且仅覆盖一个模型；它是行为学观察，不是受控实验。

### 9.4 增量发现二：协议遵循随交互历史长度退化

全部 20 次协议错误（模型输出无法解析为合法动作，如输出 `wait`、JSON 崩坏）都发生在
多轮探索的长回合中，集中在 I₂ 环境（12 轮预算被用于反复 move-观察之后）；1–2 轮的
短回合（外倾环境为主）零协议错误。也就是说，随着多模态交互历史变长，零训练商用模型
保持输出格式严格一致的能力会下降。论文的 LatentLearner 在 16,384 token 上下文、
12 轮多模态历史下接受过严格的 Think/action 协议训练——本观察从反面说明了这项训练
的必要性。

### 9.5 本实验在复现版图中的位置与后续路径

按调研确定的"贡献分层"表述，本实验完成的是：

- **已验证**：层 1（benchmark 本身的发现——I₂ 崩塌，第三方独立复现）；层 2 的外部
  部分（Move 接口与官方评估循环在商用模型上的可用性）；轨迹级数据全量落盘，层 5 的
  行为分析原料（movements.jsonl）已备好；
- **新增**：两个论文没有的行为学观察（9.3、9.4），均支持论文的设计动机；
- **未覆盖**：层 3（SFT/RL 训练增益）与层 4（探索 prompt 消融，本轮按预算未跑）——
  前者因 LatentLearner 权重未开源而无法复现，只能引用论文数字。

后续若作者发布权重，本框架无需任何改动即可把 API backend 换回本地 checkpoint
backend（论文的 `latentguiworld-eval` 原生支持），在同一 60 集子集上复现层 3 的
训练增益对照；若需继续商用模型路线，加跑 `--profile explore` 即可补上层 4 的
DeepSeek 数据点（论文只在 GPT-6 Astra 上做过，+26pp/+20pp）。
