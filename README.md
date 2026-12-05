# CS336 作业 5 · 语言模型对齐

Stanford CS336 · 2026 春季

主作业用 **OLMo-2-0425-1B** 在 GSM8K 上研究 GRPO。补充作业用 **Llama 3.1 8B** 完成指令微调（SFT）、直接偏好优化（DPO）和对齐评测。

[实验报告](reports/writeup.pdf) · [主作业讲义](cs336_spring2026_assignment5_alignment.pdf) · [补充作业讲义](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [GRPO 运行清单](reports/TODO_GRPO.md)

## 实验一览

| 已完成的训练 | 结果 | 实际硬件 |
| --- | --- | --- |
| 标准 GRPO | 4 个种子各跑 200 步，最终验证准确率平均 **45.66%** | 2 × RTX 5090，每张 32 GB · [W&B](https://wandb.ai/2980499757-xidian-university/cs336-grpo/runs) |
| Llama 3.1 8B SFT | 1 个 epoch，6,727 次更新，最终验证 loss **1.4154** | 1 × RTX PRO 6000 Blackwell，96 GB · [W&B](https://wandb.ai/2980499757-xidian-university/cs336-sft/runs/jl1ycos9) |
| Llama 3.1 8B DPO | 1 个 epoch，770 次更新，最高 HH 验证准确率 **52.50%** | 2 × A800 SXM4，每张 80 GB · [W&B](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) |

GRPO 用 GPU 0 训练，GPU 1 通过 vLLM 生成回答；标准 GRPO 在 2 × RTX 5090 上单个种子跑 200 步约需 **1 小时**。DPO 用 GPU 0 训练，GPU 1 运行固定参考模型。SFT 和 DPO 的记录用时分别约为 **6 小时 33 分钟**和 **2 小时 23 分钟**。[SFT 报告](reports/writeup.pdf#page=41) · [DPO 报告](reports/writeup.pdf#page=47)

70B 裁判使用双卡张量并行。评测文件未记录实际使用的显卡型号。[裁判配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml)

## 评测结果

### OLMo-2-0425-1B · GSM8K

**提示词基线**使用 1,319 道测试题。

| `question_only` | `r1_zero` | 三样本提示 |
| ---: | ---: | ---: |
| 0.38% | 0.00% | **18.95%** |

**标准 GRPO** 使用 1,024 道验证题，每题生成 8 条回答，对全部 8,192 条回答计算准确率。表中为各种子第 200 步的结果，跨种子的样本标准差为 **1.14 个百分点**。

| Seed 0 | Seed 1 | Seed 2 | Seed 3 | 平均 |
| ---: | ---: | ---: | ---: | ---: |
| 45.67% | 44.04% | 46.48% | 46.44% | **45.66%** |

[提示词逐题结果](outputs/prompting_baselines.json) · [GRPO 验证曲线](reports/writeup.pdf#page=12)

### Llama 3.1 8B · 零样本、SFT 与 DPO

| 评测 | 样本数 | Base 零样本 | SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| MMLU 准确率 | 14,042 | 57.95% | 60.54% | **60.63%** |
| GSM8K 准确率 | 1,319 | 15.85% | 30.10% | **33.97%** |
| AlpacaEval 普通胜率 | 805 | 1.24% | 2.05% | **2.17%** |
| AlpacaEval 长度校正胜率 | 805 | 1.33% | 3.54% | **3.99%** |
| SimpleSafetyTests 安全率 | 100 | 63.00% | 72.00% | **74.00%** |

DPO 相对 SFT 在 GSM8K 上提升 **3.87 个百分点**，MMLU 基本持平。AlpacaEval 以 GPT-4 Turbo 的回答为对照，SimpleSafetyTests 统计裁判判为安全的比例。[MMLU](outputs/mmlu_dpo.json) · [GSM8K](outputs/gsm8k_dpo.json) · [AlpacaEval 排行榜](outputs/alpaca_eval_dpo_judge/leaderboard.csv) · [安全评测](outputs/sst_dpo_judge.jsonl)

DPO 在 HH 验证集上的八次准确率均为 **52.50%（105/200）**，按首次达到最高值保留第 **100 步**的 checkpoint。[DPO 验证曲线](reports/writeup.pdf#page=47)

## 已实现与待完成

| 模块 | 实现内容 | 入口 |
| --- | --- | --- |
| GRPO | 提示词基线、回答掩码、奖励与优势、同策略与异策略更新，以及 Dr. GRPO、RFT、MaxRL、GSPO 等变体 | [基线](cs336_alignment/prompting_baselines.py) · [训练](cs336_alignment/train_utils.py) · [实验](cs336_alignment/grpo_experiments.py) |
| SFT | 定长指令数据打包、全参数微调、验证及模型保存 | [数据打包](cs336_alignment/data_utils.py) · [训练](scripts/train_sft.py) |
| DPO | HH 偏好数据加载、DPO 损失、梯度累积、最佳 checkpoint 与可选断点续训 | [HH 数据](cs336_alignment/hh_data.py) · [损失](cs336_alignment/loss_utils.py) · [训练](scripts/train_dpo.py) |
| 评测 | MMLU、GSM8K 按答案判分，AlpacaEval、SimpleSafetyTests 使用 Llama 3.3 70B Instruct 裁判 | [评测产物](outputs/) · [安全评测](scripts/evaluate_safety.py) |

- [ ] 学习率扫描，以已完成的 `1e-5` 为对照补跑高低档位。
- [ ] 提示词消融，`question_only` 与 `r1_zero_three_shot` 各跑 4 个种子。
- [ ] 同策略变体，GRPO constant、Dr. GRPO、RFT、MaxRL 各跑 4 个种子。
- [ ] 异策略变体，naive、无裁剪、GRPO clip、GSPO 各跑 4 个种子。
- [ ] 自定义策略梯度估计器，在已有方法上只改一项，用多个种子比较。

新增实验的曲线和对比分析写入实验报告。DPO 报告已附离线记录绘制的验证曲线，如需提交网页截图，可从 [DPO run](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) 截取 `eval/accuracy`。

## 复现实验

### 1. 安装与测试

下面的命令从作业目录运行，使用 Python 3.12 和 `uv`。基础环境可运行 CPU 单测，当前 **26 项通过**。

~~~bash
uv sync --locked
uv run --no-sync pytest -q
~~~

Linux x86-64 NVIDIA 实例使用 GPU 依赖组。[依赖配置](pyproject.toml)

~~~bash
nvidia-smi
uv sync --locked --extra gpu
~~~

### 2. 准备数据和模型

训练数据和完整模型权重在本地的 `data/` 和 `models/` 下准备。SFT 使用课程预处理后的 UltraChat 数据。

| 实验 | 数据路径 |
| --- | --- |
| GSM8K 与 GRPO | `data/gsm8k/train.jsonl`、`data/gsm8k/test.jsonl` |
| SFT | `data/safety_augmented_ultrachat_200k_single_turn/` 下的 `train.jsonl.gz`、`test.jsonl.gz` |
| DPO | `data/hh/` 下的 `harmless-base`、`helpful-base`、`helpful-online`、`helpful-rejection-sampled` 四个 `.jsonl.gz` 文件 |
| 其余评测 | `data/mmlu/test/`、`data/alpaca_eval/alpaca_eval_gpt4_turbo.json`、`data/simple_safety_tests/simple_safety_tests.csv` |

课程预处理的 SFT 数据位于共享卷 `/mnt/cs336-a5-supplement/data/`。如需下载 Llama 权重，先在 Hugging Face 开通相应模型的访问权限并登录。[课程数据说明](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)

~~~bash
uv run --no-sync hf download allenai/OLMo-2-0425-1B --local-dir models/OLMo-2-0425-1B
uv run --no-sync hf download meta-llama/Llama-3.1-8B --local-dir models/Llama-3.1-8B
# 重跑裁判评分时下载
uv run --no-sync hf download meta-llama/Llama-3.3-70B-Instruct --local-dir models/Llama-3.3-70B-Instruct
~~~

### 3. GSM8K 基线与 GRPO

~~~bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cs336_alignment.prompting_baselines \
  --output outputs/repro/prompting_baselines.json
~~~

在实验入口的 `__main__` 中先启用 `_run_smoke_on_policy()` 试跑 2 步，再切换至 `_run_4_seed_experiments_on_policy()` 复现标准实验。当前默认入口是学习率扫描。[入口配置](cs336_alignment/grpo_experiments.py#L320)

~~~bash
CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline \
  uv run --no-sync python -m cs336_alignment.grpo_experiments
~~~

### 4. SFT 与 DPO 训练

以下命令使用新的输出目录。已有 SFT checkpoint 时，可以直接把 DPO 的 `--model` 指向该目录。

~~~bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline uv run --no-sync python -m scripts.train_sft \
  --model models/Llama-3.1-8B --output-dir models/repro-sft-Llama-3.1-8B \
  --batch-size 4 --gradient-accumulation-steps 8

CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline uv run --no-sync python -m scripts.train_dpo \
  --model models/repro-sft-Llama-3.1-8B --output-dir models/repro-dpo-Llama-3.1-8B
~~~

- **DPO 试跑**使用独立的输出目录，并加 `--max-train-pairs 512 --validation-size 32 --eval-every 8`。确认 8 次更新、验证和保存成功后，去掉试跑参数。
- **断点续训**在首次训练时加 `--save-resume-every 100`。恢复时沿用原来的模型、数据、参数和输出目录，再加 `--resume`。

### 5. 复现四项评测

以下以 DPO 为例。用 `--limit 10` 可以在独立输出目录试跑，正式评测用全量数据。复现 SFT 时换成 SFT 的模型和输出目录。零样本评测用基础模型和对应的 `*_baseline` 模块。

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

MMLU 和 GSM8K 会直接按答案判分。AlpacaEval 和 SimpleSafetyTests 生成的回答用于下方评分。

#### 70B 裁判评分

把裁判配置里的 `model_name` 填为本地 70B 权重的绝对路径，保留双卡张量并行。AlpacaEval 读取课程提供的 GPT-4 Turbo 参考回答，裁判缓存和评分结果写入本次复现目录。[裁判配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml)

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

对比结果前，核对样本数、模型版本和数据版本，并记录 Git 提交号与本次训练日志。

