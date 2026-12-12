# Learn from Move · 商用 API 模型评测实验

用 OpenAI 兼容端点上的商用多模态模型（默认 DeepSeek-V4.1-Flash）替代未开源的
LatentLearner-9B，在论文自己的评估框架上做**零训练推理**评测——与论文评测
DeepSeek-V4.1-Flash 的方式同构（six-action Think/action JSON schema），数字可直接
与论文 Table 2 的 DeepSeek 行对比（80.0 / 0.0 / 19.3 / 1.3 / 0.7 / 0.7，总体 17.0%）。

## 文件说明

| 文件 | 作用 |
|---|---|
| `api_backend.py` | OpenAI 兼容 API backend，实现论文 `run_episode` 的 backend 协议；prompt 复用论文 with-think 契约（六动作 + 3 截图 + 完整回复历史） |
| `run_experiment.py` | 主实验脚本：六环境 × N 集，实时进度（控制台 + progress.log），断点续跑，结束写 summary.json |
| `smoke_test.py` | 冒烟测试：**不需要 API key**，用伪随机策略验证环境/浏览器/评估循环/落盘全链路 |

## 环境准备（一次性）

以下命令都从本仓库根目录（`experiment/` 的上一级）执行。

```bash
cd repo
uv venv .venv                        # 创建虚拟环境（uv 自动管理 Python）
uv pip install -e . openai           # 项目依赖 + openai SDK（无需 torch）
uv run python -m playwright install chromium   # 浏览器内核（约 170MB）
```

## 第一步：冒烟测试（无 API key）

```bash
cd experiment
../repo/.venv/bin/python smoke_test.py
# 或： cd ../repo && uv run python ../experiment/smoke_test.py
```

预期输出 `SMOKE TEST PASSED`。六个环境各跑 1 集（3 轮上限），约 1-2 分钟。
结果落在 `results/smoke/`，可随时删除。

## 第二步：正式评测（填好 API key 后）

```bash
export OPENAI_API_KEY="sk-真实key"          # 替换占位符 skxxxxxxx
cd experiment

# 基线：6 环境 × 10 集 = 60 集（对齐论文协议：12 轮/3 截图/strict first-release）
../repo/.venv/bin/python run_experiment.py \
    --base-url https://api.openai-proxy.org/v1 \
    --model deepseek-v4.1-flash \
    --profile baseline --limit-per-variant 10
```

可选参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--profile` | `baseline` | `explore` = 追加论文 Table 3 的探索+egocentric 提示（论文只在 GPT-6 上做过，属增量实验） |
| `--variants` | 全部六个 | 可只跑部分环境，如 `--variants drag_exocentric drag_egocentric` |
| `--limit-per-variant` | `10` | 每环境集数（论文全量 150；Table 3 用 50） |
| `--model` | `deepseek-v4.1-flash` | 代理端点上的模型名，以代理商实际命名为准 |
| `--max-tokens` | `1024` | 每次 API 调用的生成上限 |

**注意**：`--model` 的名字必须与代理商 OpenAI 兼容端点上的模型 ID 完全一致
（先用 `curl $BASE_URL/models -H "Authorization: Bearer $KEY"` 查询确认）。

## 输出与指标

输出目录：`results/<profile>_<model>_<时间戳>/`

| 指标 | 含义 | 论文对照 |
|---|---|---|
| 每环境 success_rate | 集级成功率（rotation 为 strict first-release） | Table 2 DeepSeek 行 |
| 总体 success_rate | 六环境宏平均 | Table 2 总体 17.0% |
| terminal_reasons 分布 | success / first_release_failure / max_turns / model_protocol_error / infra_error | 协议遵循度观察点 |
| mean_executed_turns | 每集实际轮数（低=快速终止，高=用满预算） | — |
| model_protocol_errors | 模型输出不合动作协议的次数 | 商用模型格式遵循度 |
| api_usage | 累计调用数 / prompt / completion tokens | 费用核算 |
| progress.log | 控制台同款逐集进度（时间戳、环境、episode、成功、耗时、滚动 SR） | — |
| records/*.json、model_calls/*.json | 每集轨迹 + 每次 API 调用的完整 prompt/回复/解析 | 事后分析（含层 5 行为分析） |

断点续跑：中断后重新运行同一命令，已完成的 episode（record_status=complete）自动跳过。

## 费用与时长预估（60 集）

- API 调用：≤ 60 集 × 12 轮 ≈ 720 次（多数集会提前终止，实际约 300-600 次）
- token：prompt 约 3-9M（每轮含最多 3 张截图）、completion 约 0.1M
- 时长：主要取决于 API 延迟，约 1-3 小时（单线程顺序执行）
