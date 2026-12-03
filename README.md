# CS336 2026 春季作业 5 · 语言模型对齐

本目录记录两条实验线。主作业用 **OLMo-2-0425-1B** 在 GSM8K 上研究 GRPO。补充作业用 **Llama 3.1 8B** 完成指令微调（SFT）、直接偏好优化（DPO）和对齐评测。当前已完成标准 GRPO 的四种子实验，以及补充作业的 SFT、DPO 训练和四项评测。[主作业讲义](cs336_spring2026_assignment5_alignment.pdf) · [补充作业讲义](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [实验报告](reports/writeup.pdf)

## 已实现

| 模块 | 内容 | 入口 |
| --- | --- | --- |
| GSM8K 提示词基线 | 对比 `question_only`、`r1_zero` 和三样本提示 | [基线脚本](cs336_alignment/prompting_baselines.py) |
| GRPO | 实现回答分词与掩码、奖励与优势计算、序列或常数归一化、同策略训练，以及异策略重要性重加权和裁剪。包含 Dr. GRPO、RFT、MaxRL 和 GSPO 变体 | [训练实现](cs336_alignment/train_utils.py) · [实验入口](cs336_alignment/grpo_experiments.py) |
| SFT | 对指令数据做定长打包，全参数微调 Llama 3.1 8B，记录验证损失并保存模型和分词器 | [数据打包](cs336_alignment/data_utils.py) · [SFT 脚本](scripts/train_sft.py) |
| DPO | 加载 HH 单轮偏好对，分别对训练模型和固定参考模型打分。支持梯度累积、按验证准确率保存最佳模型，以及可选断点续训 | [HH 数据](cs336_alignment/hh_data.py) · [DPO 损失](cs336_alignment/loss_utils.py) · [DPO 脚本](scripts/train_dpo.py) |
| 评测 | 保存逐题输出和评分。MMLU、GSM8K 按参考答案判分，AlpacaEval 和 SimpleSafetyTests 用 Llama 3.3 70B Instruct 裁判 | [评测产物](outputs) · [AlpacaEval 配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml) · [安全评测脚本](scripts/evaluate_safety.py) |

## 已有实验结果

### OLMo-2-0425-1B · GSM8K

在 1,319 道测试题上，`question_only`、`r1_zero` 和三样本提示的准确率分别为 **0.38%**、**0.00%** 和 **18.95%**。[逐题结果](outputs/prompting_baselines.json)

标准同策略 GRPO 的四个种子各运行 200 个 rollout step。第 200 步在 1,024 道验证题上的准确率为 **45.67%、44.04%、46.48%、46.44%**，平均 **45.66%**，跨种子的样本标准差为 **1.14 个百分点**。[报告第 12 页](reports/writeup.pdf#page=12) · [W&B 记录](https://wandb.ai/2980499757-xidian-university/cs336-grpo/runs)

### Llama 3.1 8B · 零样本、SFT 与 DPO

SFT 训练 1 个 epoch，共 **6,727 次更新**，最终验证 loss 为 **1.4154**。DPO 在 HH 上训练 1 个 epoch，共 **770 次更新**。八次验证的准确率均为 **52.50%（105/200）**，按首次达到最高值保留第 **100** 步的 checkpoint。[SFT 曲线](reports/writeup.pdf#page=41) · [DPO 曲线](reports/writeup.pdf#page=47)

| 评测 | 样本数 | Base 零样本 | SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| MMLU 准确率 | 14,042 | 57.95% | 60.54% | **60.63%** |
| GSM8K 准确率 | 1,319 | 15.85% | 30.10% | **33.97%** |
| AlpacaEval 普通胜率 | 805 | 1.24% | 2.05% | **2.17%** |
| AlpacaEval 长度校正胜率 | 805 | 1.33% | 3.54% | **3.99%** |
| SimpleSafetyTests 安全率 | 100 | 63.00% | 72.00% | **74.00%** |

相对 SFT，DPO 在 GSM8K 上提升 **3.87 个百分点**，MMLU 基本持平。AlpacaEval 的胜率以 GPT-4 Turbo 为对手，SimpleSafetyTests 的安全率来自裁判对回答的判定。[MMLU](outputs/mmlu_dpo.json) · [GSM8K](outputs/gsm8k_dpo.json) · [裁判排行榜](outputs/alpaca_eval_dpo_judge/leaderboard.csv) · [安全评测](outputs/sst_dpo_judge.jsonl)

## 实验硬件

| 实验 | 实际使用的硬件 | 设备分工或用时 |
| --- | --- | --- |
| GRPO 试跑、50 步检查和标准四种子 | **2 张 NVIDIA GeForce RTX 5090（每张 32 GB）** | GPU 0 训练 OLMo，GPU 1 用 vLLM 生成回答。[W&B 记录](https://wandb.ai/2980499757-xidian-university/cs336-grpo/runs) |
| Llama 3.1 8B SFT | **1 张 NVIDIA RTX PRO 6000 Blackwell Workstation Edition（96 GB）** | 单卡全参数训练，约 6 小时 33 分钟。[W&B 记录](https://wandb.ai/2980499757-xidian-university/cs336-sft/runs/jl1ycos9) |
| Llama 3.1 8B DPO | **2 张 NVIDIA A800 SXM4（每张 80 GB）** | GPU 0 训练，GPU 1 运行冻结的参考模型，约 2 小时 23 分钟。[W&B 记录](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) |

以上 GPU 型号来自各训练 run 的 W&B 硬件记录。评测产物记录了模型名称和评分，具体 GPU 型号未记录。70B AlpacaEval 裁判配置使用双卡张量并行。[裁判配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml)

## 待完成

- [ ] **学习率扫描**。以已完成的 `1e-5` 标准实验为对照，补跑更低和更高的学习率。
- [ ] **提示词消融**。补跑 `question_only` 与 `r1_zero_three_shot`，当前脚本为每种提示配置四个种子。
- [ ] **同策略变体**。GRPO constant、Dr. GRPO、RFT 和 MaxRL 各跑四个种子。
- [ ] **异策略变体**。naive、无裁剪重加权、GRPO clip 和 GSPO 各跑四个种子。
- [ ] **自定义策略梯度估计器**。在一个已有方法上只改一项，用多个种子做对比。

将新增实验的曲线和比较分析写入报告。现有运行命令和检查清单见 [GRPO TODO](reports/TODO_GRPO.md)。

DPO 报告已附上从实际日志绘制的验证曲线。如需按讲义提交验证截图，可从 [DPO 线上 run](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) 截取 `eval/accuracy`。

## 环境与运行入口

在本作业目录使用 Python 3.12 和 `uv`。安装基础依赖后可以运行 CPU 单测，当前 **26 项通过**。[依赖配置](pyproject.toml) · [测试适配器](tests/adapters.py)

```bash
uv sync
uv run --no-sync pytest -q
```

在 Linux x86-64 NVIDIA GPU 实例上安装训练和评测依赖。模型和数据路径由脚本参数或实验入口配置。

```bash
uv sync --extra gpu
uv run --no-sync python -m scripts.train_sft --help
uv run --no-sync python -m scripts.train_dpo --help
```

GRPO 入口为 `uv run --no-sync python -m cs336_alignment.grpo_experiments`，当前默认启动学习率扫描。切换实验前先查看 [入口配置](cs336_alignment/grpo_experiments.py#L320)。
