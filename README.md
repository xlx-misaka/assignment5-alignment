# CS336 作业 5 · 语言模型对齐

Stanford CS336 · 2026 春季

主作业以 **OLMo-2-0425-1B** 为基础模型，在 GSM8K 上比较不同提示词的表现并开展 GRPO 训练。补充作业使用 **Llama 3.1 8B** 进行监督式指令微调（SFT）和直接偏好优化（DPO），并对比基础模型、SFT 模型和 DPO 模型的表现。

[实验报告](reports/writeup.pdf) · [主作业讲义](cs336_spring2026_assignment5_alignment.pdf) · [补充作业讲义](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [GRPO 运行清单](reports/TODO_GRPO.md)

## 实验一览

| 已完成的训练 | 训练规模 | 验证结果 | 硬件与用时 | 日志 |
| --- | --- | --- | --- | --- |
| 标准 GRPO | 4 个随机种子，每个 200 步 | 最终平均准确率 **45.66%** | 2 × RTX 5090（每张 32 GB），每个种子约 1 小时 | [W&B](https://wandb.ai/2980499757-xidian-university/cs336-grpo/runs) |
| Llama 3.1 8B SFT | 1 个 epoch，6,727 次更新 | 最终损失 **1.4154** | 1 × RTX PRO 6000 Blackwell（96 GB），约 6 小时 33 分钟 | [W&B](https://wandb.ai/2980499757-xidian-university/cs336-sft/runs/jl1ycos9) |
| Llama 3.1 8B DPO | 1 个 epoch，770 次更新 | HH 验证集最高准确率 **52.50%** | 2 × A800 SXM4（每张 80 GB），约 2 小时 23 分钟 | [W&B](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) |

GRPO 和 DPO 均在 GPU 0 上训练。GRPO 在 GPU 1 上通过 vLLM 生成回答，DPO 在 GPU 1 上运行固定的参考模型。[SFT 报告](reports/writeup.pdf#page=41) · [DPO 报告](reports/writeup.pdf#page=47)

## 评测结果

### OLMo-2-0425-1B · GSM8K

**提示词基线**在 1,319 道测试题上比较三种提示方式的准确率。

| `question_only` | `r1_zero` | 三样本提示 |
| ---: | ---: | ---: |
| 0.38% | 0.00% | **18.95%** |

**标准 GRPO** 在 1,024 道验证题上评估，每题生成 8 条回答，以全部 8,192 条回答为分母计算准确率。下表列出每个种子在第 200 步的结果，四个种子之间的样本标准差为 **1.14 个百分点**。

| Seed 0 | Seed 1 | Seed 2 | Seed 3 | 平均 |
| ---: | ---: | ---: | ---: | ---: |
| 45.67% | 44.04% | 46.48% | 46.44% | **45.66%** |

[提示词逐题结果](outputs/prompting_baselines.json) · [GRPO 验证曲线](reports/writeup.pdf#page=12)

### Llama 3.1 8B · 基础模型、SFT 与 DPO

| 评测 | 样本数 | 基础模型（零样本） | SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| MMLU 准确率 | 14,042 | 57.95% | 60.54% | **60.63%** |
| GSM8K 准确率 | 1,319 | 15.85% | 30.10% | **33.97%** |
| AlpacaEval 普通胜率 | 805 | 1.24% | 2.05% | **2.17%** |
| AlpacaEval 长度校正胜率 | 805 | 1.33% | 3.54% | **3.99%** |
| SimpleSafetyTests 安全率 | 100 | 63.00% | 72.00% | **74.00%** |

与 SFT 相比，DPO 的 GSM8K 准确率提高 **3.87 个百分点**，MMLU 准确率基本持平。AlpacaEval 以 GPT-4 Turbo 的回答为对照。SimpleSafetyTests 的安全率是裁判模型判定为安全的回答比例。[MMLU](outputs/mmlu_dpo.json) · [GSM8K](outputs/gsm8k_dpo.json) · [AlpacaEval 排行榜](outputs/alpaca_eval_dpo_judge/leaderboard.csv) · [安全评测](outputs/sst_dpo_judge.jsonl)

DPO 在 HH 验证集上的 8 次评估均得到 **52.50%（105/200）** 的准确率。按首次达到最高值的规则，保留第 **100 步**的检查点。[DPO 验证曲线](reports/writeup.pdf#page=47)

## 代码入口与后续实验

| 模块 | 实现内容 | 入口 |
| --- | --- | --- |
| GRPO | 提示词基线、回答掩码、奖励与优势、同策略与异策略更新，以及 Dr. GRPO、RFT、MaxRL、GSPO 等变体 | [基线](cs336_alignment/prompting_baselines.py) · [训练](cs336_alignment/train_utils.py) · [实验](cs336_alignment/grpo_experiments.py) |
| SFT | 定长指令数据打包、全参数微调、验证及模型保存 | [数据打包](cs336_alignment/data_utils.py) · [训练](scripts/train_sft.py) |
| DPO | 加载 HH 偏好数据，计算 DPO 损失，支持梯度累积、保存最佳检查点和断点续训 | [HH 数据](cs336_alignment/hh_data.py) · [损失](cs336_alignment/loss_utils.py) · [训练](scripts/train_dpo.py) |
| 评测 | 按答案为 MMLU 和 GSM8K 判分，使用 Llama 3.3 70B Instruct 为 AlpacaEval 和 SimpleSafetyTests 评分 | [评测结果文件](outputs/) · [安全评测](scripts/evaluate_safety.py) |

### 待完成的 GRPO 实验

- [ ] 扫描学习率，以已完成的 `1e-5` 为对照，补跑更高和更低的学习率。
- [ ] 比较提示词，为 `question_only` 和 `r1_zero_three_shot` 各运行 4 个随机种子。
- [ ] 比较同策略变体，为 GRPO constant、Dr. GRPO、RFT 和 MaxRL 各运行 4 个随机种子。
- [ ] 比较异策略变体，为 naive、无裁剪、GRPO clip 和 GSPO 各运行 4 个随机种子。
- [ ] 在现有方法上只改动一项，构建自定义策略梯度估计器，并用多个随机种子比较结果。

将新增实验的曲线和对比分析补充到实验报告。DPO 报告已包含根据离线日志绘制的验证曲线。如需网页截图，可在 [DPO 的 W&B 日志](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) 中截取 `eval/accuracy` 图表。

## 复现实验

### 1. 安装与测试

从仓库根目录运行以下命令，使用 Python 3.12 和 `uv` 安装依赖并运行 CPU 单元测试。现有测试记录为 **26 项通过**。

~~~bash
uv sync --locked
uv run --no-sync pytest -q
~~~

在配有 NVIDIA GPU 的 Linux x86-64 环境中，检查显卡状态并安装 GPU 依赖。[依赖配置](pyproject.toml)

~~~bash
nvidia-smi
uv sync --locked --extra gpu
~~~

### 2. 准备数据和模型

将数据放入 `data/`，模型权重放入 `models/`。SFT 使用课程预处理后的 UltraChat 数据。

| 实验 | 数据路径 |
| --- | --- |
| GSM8K 与 GRPO | `data/gsm8k/train.jsonl`、`data/gsm8k/test.jsonl` |
| SFT | `data/safety_augmented_ultrachat_200k_single_turn/` 下的 `train.jsonl.gz`、`test.jsonl.gz` |
| DPO | `data/hh/` 下的 `harmless-base`、`helpful-base`、`helpful-online`、`helpful-rejection-sampled` 四个 `.jsonl.gz` 文件 |
| 其余评测 | `data/mmlu/test/`、`data/alpaca_eval/alpaca_eval_gpt4_turbo.json`、`data/simple_safety_tests/simple_safety_tests.csv` |

课程预处理的 SFT 数据可从共享卷 `/mnt/cs336-a5-supplement/data/` 获取。下载 Llama 权重前，请先在 Hugging Face 获得对应模型的访问权限并登录。[课程数据说明](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)

~~~bash
uv run --no-sync hf download allenai/OLMo-2-0425-1B --local-dir models/OLMo-2-0425-1B
uv run --no-sync hf download meta-llama/Llama-3.1-8B --local-dir models/Llama-3.1-8B
# 重跑裁判评分时下载
uv run --no-sync hf download meta-llama/Llama-3.3-70B-Instruct --local-dir models/Llama-3.3-70B-Instruct
~~~

### 3. GSM8K 基线与 GRPO

先运行提示词基线评测。

~~~bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cs336_alignment.prompting_baselines \
  --output outputs/repro/prompting_baselines.json
~~~

GRPO 脚本默认运行学习率扫描。复现标准 GRPO 时，在 `__main__` 中先切换到 `_run_smoke_on_policy()`，用下方命令试跑 2 步。确认试跑成功后，再切换到 `_run_4_seed_experiments_on_policy()` 并执行同一命令。[入口配置](cs336_alignment/grpo_experiments.py#L320)

~~~bash
CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline \
  uv run --no-sync python -m cs336_alignment.grpo_experiments
~~~

### 4. SFT 与 DPO 训练

先运行 SFT，再将其输出目录作为 DPO 的模型输入。如果已有 SFT 检查点，可直接运行 DPO，并将 `--model` 指向已有检查点的目录。

~~~bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline uv run --no-sync python -m scripts.train_sft \
  --model models/Llama-3.1-8B --output-dir models/repro-sft-Llama-3.1-8B \
  --batch-size 4 --gradient-accumulation-steps 8

CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline uv run --no-sync python -m scripts.train_dpo \
  --model models/repro-sft-Llama-3.1-8B --output-dir models/repro-dpo-Llama-3.1-8B
~~~

- **DPO 试跑**使用独立输出目录，并添加 `--max-train-pairs 512 --validation-size 32 --eval-every 8`。确认完成 8 次更新、验证和保存后，移除试跑参数再启动正式训练。
- **断点续训**在首次训练时添加 `--save-resume-every 100`。恢复时沿用原来的模型、数据、参数和输出目录，并添加 `--resume`。

### 5. 复现四项评测

以下命令以 DPO 模型为例。快速检查时，可添加 `--limit 10` 并使用独立输出目录。正式评测使用完整数据集。评测 SFT 模型时，替换模型和输出目录即可。评测基础模型的零样本表现时，使用对应的 `*_baseline` 模块。

~~~bash
MODEL=models/repro-dpo-Llama-3.1-8B
OUT=outputs/repro/dpo
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=0

uv run --no-sync python -m cs336_alignment.mmlu_sft --model "$MODEL" --output "$OUT/mmlu.json"
uv run --no-sync python -m cs336_alignment.gsm8k_sft --model "$MODEL" --output "$OUT/gsm8k.json"
uv run --no-sync python -m cs336_alignment.alpaca_eval_sft --model "$MODEL" --output "$OUT/alpaca_eval.json"
uv run --no-sync python -m cs336_alignment.sst_sft --model "$MODEL" --output "$OUT/sst.jsonl"
~~~

MMLU 和 GSM8K 会直接按答案判分。AlpacaEval 和 SimpleSafetyTests 在这一步生成回答，下一步再用裁判模型评分。

#### 70B 裁判评分

在裁判配置中，将 `model_name` 设为本地 70B 权重的绝对路径，并保留双卡张量并行设置。AlpacaEval 使用课程提供的 GPT-4 Turbo 参考回答，评分缓存和结果写入本次复现目录。[裁判配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml)

~~~bash
OUT=outputs/repro/dpo

CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync alpaca_eval \
  --model_outputs "$OUT/alpaca_eval.json" \
  --reference_outputs data/alpaca_eval/alpaca_eval_gpt4_turbo.json \
  --annotators_config scripts/alpaca_eval_vllm_llama3_3_70b_fn --base-dir . \
  --name llama-3.1-8b-dpo --fn_metric get_length_controlled_winrate \
  --caching_path "$OUT/alpaca_eval_annotation_cache.json" \
  --output_path "$OUT/alpaca_eval_judge"

CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync python -m scripts.evaluate_safety \
  --input-path "$OUT/sst.jsonl" --output-path "$OUT/sst_judge.jsonl" \
  --model-name-or-path "$PWD/models/Llama-3.3-70B-Instruct" --num-gpus 2
~~~

比较评测结果前，先核对样本数、模型版本和数据版本，并记录对应的 Git 提交号和训练日志。
