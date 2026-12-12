# Learn from Move 复现工程（LatentGUIWorld · 商用 API 模型零训练评测）

对论文 **"Learn from Move: the Next Step for GUI Agents"**（arXiv:2610.16720，复旦 OpenMOSS）
的复现：用 OpenAI 兼容端点上的商用多模态模型 **DeepSeek-V4.1-Flash** 替代论文中未开源的
LatentLearner-9B，在论文自己的评估框架（LatentGUIWorld 六环境、900 集测试集、官方评估循环）
上做**零训练推理**评测。60 集结果与论文 Table 2 的 DeepSeek-V4.1-Flash 行逐格对齐
（四个 I₂ 环境合计 0/40，论文 600 集合计 4 次），论文核心论点"零训练模型无法从交互反馈
推断隐藏环境动力学"获得第三方独立复现。

- 📄 调研结论（论文贡献分层 / 权重开源情况排查 / 路线选型）：[`learn-from-move-调研结论.md`](learn-from-move-调研结论.md)
- 📄 实验报告（完整数据、对比分析、两个增量发现）：[`实验报告-DeepSeek-V4.1-Flash-on-LatentGUIWorld.md`](实验报告-DeepSeek-V4.1-Flash-on-LatentGUIWorld.md)
- 🔬 实验脚本使用细节：[`experiment/README.md`](experiment/README.md)

---

## 一、本仓库包含什么

```
learnFromMove/
├── experiment/          # 本复现的自研代码（不依赖任何被修改的上游代码）
│   ├── api_backend.py       # OpenAI 兼容 API backend，实现论文 run_episode 的 backend 协议
│   ├── run_experiment.py    # 主实验脚本（六环境 × N 集、断点续跑、summary.json）
│   ├── smoke_test.py        # 冒烟测试（无需 API key）
│   ├── analyze_runs.py      # 事后分析（trajectories.csv / movements.jsonl / analysis.json）
│   ├── .env.example         # API key 配置模板（真实 .env 不入库）
│   └── README.md
├── results/             # 实验结果落盘（轻量部分入库，见下文"结果说明"）
├── learn-from-move-调研结论.md
├── 实验报告-DeepSeek-V4.1-Flash-on-LatentGUIWorld.md
├── .gitignore            # 排除 repo/（上游代码）、.env（密钥）、results/**/cases/（原始截图）
└── README.md             # 本文件
```

**⚠️ 目录布局是硬约束**：`experiment/` 下的脚本用相对路径定位
`../repo/data/formal_benchmarks/learn_from_move/manifest.json` 和 `../results/`，
因此克隆本仓库后，**上游代码必须放在同级 `repo/` 目录**（见下一步）。

## 二、不在本仓库中的资源清单（新机器需要自行获取）

| 资源 | 是否需要 | 体积 | 获取方式 |
|---|---|---|---|
| 上游代码 `repo/` | **必需** | 克隆后约 300MB 磁盘 | `git clone https://github.com/ti-mm/LearnFromMove.git repo`，并 checkout 固定提交 `bd72fde`（见下方命令） |
| LatentGUIWorld 测试集（900 episodes，含场景图片） | **必需** | 约 158MB | **随上游仓库自带**（`repo/data/formal_benchmarks/learn_from_move/`），clone 即得，无需单独下载 |
| Playwright Chromium 内核 | **必需** | 约 170MB | `playwright install chromium` 自动下载到 `~/.cache/ms-playwright` |
| API key（OPENAI 兼容代理端点） | 正式评测**必需**，冒烟测试不需要 | — | 自备；填入 `experiment/.env`（模板见 `.env.example`） |
| LatentLearner-9B / RL / 消融 / grounding 模型权重 | **不需要，也拿不到** | — | 论文只开源了代码与数据，**全部权重未开源**（调研已排查 HF/GitHub/issues，见调研结论§一）；本复现路线用商用 API 模型替代，无需任何模型权重 |
| HF 数据集 [OpenMOSS-Team/LatentGUIWorld](https://huggingface.co/datasets/OpenMOSS-Team/LatentGUIWorld)（24,000 条 SFT 训练轨迹 + 约 47GB 图像） | **仅复现"训练"时需要**；本仓库的推理评测路线不需要 | 约 50GB | 上游命令：`latentguiworld-prepare-training --download --dataset-root data/LatentGUIWorld --output data/training/benchmark/train.parquet`（见上游 README "Training data"） |
| 本地开源 GUI 模型权重（UI-TARS / GUI-Owl 等，可选路线） | 可选 | 5–20GB+ | 若想走本地开源模型路线（而非商用 API），自行从 HF 下载；CPU-only 机器的可行性分析见调研结论§五 |

### 硬件与环境需求（本路线）

- **无 GPU 要求**：环境是 Playwright 无头浏览器（1280×720，CPU 渲染），模型走 API。
- 本机实测配置：64 核 / 251GB RAM / 无 GPU / aarch64。
- Python **3.10**（实测 3.10.12；上游要求 >=3.10）。
- 包管理用 [uv](https://docs.astral.sh/uv/)（也可用普通 venv + pip，见下）。

## 三、新机器完整复现步骤

```bash
# 1. 克隆本仓库
git clone https://github.com/Yelingyun-sudo/learnfrommove.git learnFromMove
cd learnFromMove

# 2. 克隆上游代码到同级 repo/，并固定到本复现使用的提交
git clone https://github.com/ti-mm/LearnFromMove.git repo
cd repo
git checkout bd72fde97f20ad7db5228330cbc542e45cbf7c8a   # "Use the renamed LatentGUIWorld HF dataset"
cd ..

# 3. 创建虚拟环境 + 安装依赖（一次性）
cd repo
uv venv .venv                          # 或: python3.10 -m venv .venv
uv pip install -e . openai              # 或: .venv/bin/pip install -e . openai
uv run python -m playwright install chromium   # 浏览器内核；或 .venv/bin/python -m playwright install chromium
cd ..

# 4. 配置 API key
cp experiment/.env.example experiment/.env
#    编辑 experiment/.env，填入真实 OPENAI_API_KEY

# 5. 冒烟测试（不需要 API key；六环境各 1 集，1–2 分钟，预期输出 SMOKE TEST PASSED）
cd experiment
../repo/.venv/bin/python smoke_test.py
cd ..

# 6. 正式评测：基线 6 环境 × 10 集 = 60 集（对齐论文协议：12 轮 / 3 截图 / strict first-release）
cd experiment
../repo/.venv/bin/python run_experiment.py \
    --base-url https://api.openai-proxy.org/v1 \
    --model deepseek-v4.1-flash \
    --profile baseline --limit-per-variant 10
cd ..

# 7. 事后分析（分析第 6 步生成的 results/<run目录>）
cd experiment
../repo/.venv/bin/python analyze_runs.py --run ../results/baseline_deepseek-v4.1-flash_<时间戳>
```

说明：

- 第 6 步的 `--model` 必须与代理商端点上的模型 ID 完全一致（可先
  `curl $BASE_URL/models -H "Authorization: Bearer $KEY"` 查询）。`--base-url` / `--model`
  也可用环境变量 `LFM_BASE_URL` / `LFM_MODEL` 配置（见 `.env.example`）。
- `--profile explore` 可追加论文 Table 3 的探索+egocentric 提示（论文只在 GPT-6 上做过，
  属增量实验）；`--variants` 可只跑部分环境；`--limit-per-variant` 每环境集数（论文全量 150）。
- 断点续跑：中断后重新运行同一命令，已完成 episode 自动跳过。
- 60 集参考成本（本机实测）：约 176 次 API 调用、0.32M prompt tokens + 0.05M completion
  tokens、38 分钟墙钟（单线程顺序执行）。
- 想改跑其他商用模型：只需换 `--base-url` / `--model` / API key，动作协议由
  `api_backend.py` 统一封装，无需改环境代码。

## 四、结果说明（入库与未入库）

- **已入库**：每次 run 的 `summary.json`、每环境 `*.json` 指标、`progress.log` 逐集进度、
  `records/*.json` 集级轨迹索引、`analysis/`（trajectories.csv / movements.jsonl /
  analysis.json）——即实验报告引用的全部数字与行为分析原料，合计 <1MB。
- **未入库**：`results/<run>/<variant>/cases/<episode>/`（每步截图 PNG、trace/audit、
  `model_calls/` 每次 API 调用全记录），约 175MB，体积大且含 base64 图像，
  已被 `.gitignore` 的 `results/**/cases/` 规则排除。**当前完整原始数据保留在原机器**
  `results/` 下；换机器后重新运行实验会按相同布局重新生成。
- `results/` 下各 run 目录含义：
  - `baseline_deepseek-v4.1-flash_20261130_133047/` — **正式基线结果**（实验报告数据来源）
  - `smoke/`、`trial/` — 冒烟测试与小规模试跑
  - `_failed_run_20261130_125431_broken_prompt/`、`_polluted_run_click_parse_bug_20261130/`
    — 两次作废的历史 run（prompt 契约错误 / click 解析 bug），保留 records 用于追溯
    实验报告 §6.3"旁证"试跑的来源，**其数字不可引用**

## 五、参考链接

| 项 | 链接 |
|---|---|
| 论文 | arXiv:2610.16720 "Learn from Move: the Next Step for GUI Agents" |
| 上游代码 | https://github.com/ti-mm/LearnFromMove |
| 基准数据集（HF） | https://huggingface.co/datasets/OpenMOSS-Team/LatentGUIWorld |
| 本仓库的实验报告 | `实验报告-DeepSeek-V4.1-Flash-on-LatentGUIWorld.md` |
| 本仓库的调研结论 | `learn-from-move-调研结论.md` |
