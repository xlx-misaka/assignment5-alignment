# CS336 作业 5 · 语言模型对齐

> **Stanford CS336 · 2026 春季**  
> **主作业**：以 **OLMo-2-0425-1B** 为基础模型，在 GSM8K 上比较提示词基线并开展 GRPO 训练。  
> **补充作业**：以 **Llama 3.1 8B** 为基础模型，完成监督式指令微调（SFT）与直接偏好优化（DPO），并系统对比基础模型、SFT 与 DPO 的能力与安全性表现。

[实验报告](reports/writeup.pdf) · [主作业讲义](cs336_spring2026_assignment5_alignment.pdf) · [补充作业讲义](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [GRPO 运行清单](reports/TODO_GRPO.md)

**快速导航**：[实验一览](#实验一览) · [评测结果](#评测结果) · [代码结构与入口](#代码结构与入口) · [后续实验清单](#后续实验清单) · [复现指南](#复现指南)

---

## 实验一览

| 已完成训练 | 训练规模 | 核心验证指标 | 硬件与用时 | 日志与报告 |
| --- | --- | --- | --- | --- |
| **标准 GRPO**（on-policy） | 4 个随机种子，每个 200 步 | GSM8K 验证集最终平均准确率 **45.66%** | 2 × RTX 5090（每张 32 GB），每个种子约 1 小时 | [W&B](https://wandb.ai/2980499757-xidian-university/cs336-grpo/runs) · [曲线](reports/writeup.pdf#page=12) |
| **Llama 3.1 8B SFT** | 1 个 epoch，6,727 次更新 | 最终验证损失 **1.4154** | 1 × RTX PRO 6000 Blackwell（96 GB），约 6 小时 33 分钟 | [W&B](https://wandb.ai/2980499757-xidian-university/cs336-sft/runs/jl1ycos9) · [报告](reports/writeup.pdf#page=41) |
| **Llama 3.1 8B DPO** | 1 个 epoch，770 次更新 | HH 验证集最高准确率 **52.50%**（第 100 步） | 2 × A800 SXM4（每张 80 GB），约 2 小时 23 分钟 | [W&B](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) · [报告](reports/writeup.pdf#page=47) |

- **双卡分工**：GRPO 与 DPO 均在 GPU 0 上执行策略模型训练；GPU 1 在 GRPO 中通过 vLLM 生成回答，在 DPO 中运行冻结的参考模型。

---

## 评测结果

### 1. OLMo-2-0425-1B · GSM8K

- **提示词基线**（1,319 道测试题）：

| `question_only` | `r1_zero` | `r1_zero_three_shot`（三样本） | 逐题结果 |
| ---: | ---: | ---: | --- |
| 0.38% | 0.00% | **18.95%** | [prompting_baselines.json](outputs/prompting_baselines.json) |

- **标准 GRPO 第 200 步验证结果**（1,024 道验证题，每题生成 8 条回答，以全部 8,192 条回答为分母计算准确率）：

| Seed 0 | Seed 1 | Seed 2 | Seed 3 | 平均准确率 | 样本标准差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 45.67% | 44.04% | 46.48% | 46.44% | **45.66%** | 1.14 个百分点 |

---

### 2. Llama 3.1 8B · 基础模型、SFT 与 DPO

| 评测基准 | 样本数 | 基础模型（零样本） | SFT | DPO | DPO 相对 SFT 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMLU 准确率 | 14,042 | 57.95% | 60.54% | **60.63%** | +0.09 pp |
| GSM8K 准确率 | 1,319 | 15.85% | 30.10% | **33.97%** | **+3.87 pp** |
| AlpacaEval 普通胜率 | 805 | 1.24% | 2.05% | **2.17%** | +0.12 pp |
| AlpacaEval 长度校正胜率 | 805 | 1.33% | 3.54% | **3.99%** | +0.45 pp |
| SimpleSafetyTests 安全率 | 100 | 63.00% | 72.00% | **74.00%** | +2.00 pp |

- **评测口径说明**：AlpacaEval 以 GPT-4 Turbo 的回答为对照；SimpleSafetyTests 的安全率是裁判模型（Llama 3.3 70B Instruct）判定为安全的回答比例。
- **DPO 检查点选择**：DPO 在 HH 验证集上的 8 次评估均得到 **52.50%（105/200）** 的准确率，按“首次达到最高值”规则保留第 **100 步**的检查点。
- **结果文件**：[MMLU](outputs/mmlu_dpo.json) · [GSM8K](outputs/gsm8k_dpo.json) · [AlpacaEval 排行榜](outputs/alpaca_eval_dpo_judge/leaderboard.csv) · [安全评测](outputs/sst_dpo_judge.jsonl)

---

## 代码结构与入口

| 模块 | 实现内容 | 核心入口 |
| --- | --- | --- |
| **GRPO** | 提示词基线、回答掩码、奖励与优势、同策略与异策略更新，以及 GRPO constant、Dr. GRPO、RFT、MaxRL、GSPO 等变体 | [基线](cs336_alignment/prompting_baselines.py) · [训练](cs336_alignment/train_utils.py) · [实验](cs336_alignment/grpo_experiments.py) |
| **SFT** | 定长指令数据打包、全参数微调、验证及模型保存 | [数据打包](cs336_alignment/data_utils.py) · [训练](scripts/train_sft.py) |
| **DPO** | 加载 HH 偏好数据、计算 DPO 损失、支持梯度累积、保存最佳检查点与断点续训 | [HH 数据](cs336_alignment/hh_data.py) · [损失](cs336_alignment/loss_utils.py) · [训练](scripts/train_dpo.py) |
| **评测与裁判** | 按答案为 MMLU 和 GSM8K 判分，使用 Llama 3.3 70B Instruct 为 AlpacaEval 和 SimpleSafetyTests 评分 | [评测工具](cs336_alignment/eval_utils.py) · [评测结果](outputs/) · [安全评测](scripts/evaluate_safety.py) · [裁判配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml) |

---

## 后续实验清单

当前主作业待补齐的实验集中在 GRPO 消融与变体对比，详细执行步骤见 [GRPO 运行清单](reports/TODO_GRPO.md)：

### 阻塞核对与实验运行

- [ ] **GRPO 显存核对**：当前配置在 24 GB 显存下不足；记录 OOM 阶段、运行配置与双卡显存峰值，再确认后续实例选型。
- [ ] **学习率扫描**（`_run_learning_rate_ablation_on_policy`）：以已完成的 `1e-5` 为对照，补跑 `3e-6`、`3e-5`、`1e-4`。
- [ ] **提示词消融**（`_run_prompt_ablation_on_policy`）：为 `question_only` 和 `r1_zero_three_shot_gsm8k` 各运行 4 个随机种子。
- [ ] **同策略变体**（`_run_variant_ablation_on_policy`）：为 `GRPO_constant`、`Dr. GRPO`、`RFT` 和 `MaxRL` 各运行 4 个随机种子。
- [ ] **异策略变体**（`_run_variant_ablation_off_policy`）：为 `none`（`offpolicy_naive`）、`noclip`、`grpo`（`GRPO clip`）和 `gspo` 各运行 4 个随机种子。
- [ ] **自定义估计器**（`try_your_own`）：在现有方法上仅改动一项构建新策略梯度估计器，并用多个随机种子对比结果。

### 报告与图表同步

- [ ] **补充实验报告**：将新增实验的曲线、样本观察与对比分析同步到 [实验报告](reports/writeup.pdf)。
  > **备注**：DPO 报告已包含根据离线日志绘制的验证曲线；如需网页原图，可在 [DPO 的 W&B 日志](https://wandb.ai/2980499757-xidian-university/cs336-dpo/runs/pf9xk33u) 中截取 `eval/accuracy` 图表。

---

## 复现指南

### 1. 环境与测试

- **环境要求**：Python **3.12**（`>=3.12,<3.13`）与 `uv`；GPU 依赖使用 CUDA 12.9 版 PyTorch 与 `vllm==0.19.1`（见 [pyproject.toml](pyproject.toml)）。
- **GPU 需求**：提示词基线、SFT 与 8B 评测使用 **1 张 GPU**；GRPO、DPO（`cuda:0` + `cuda:1`）和 70B 裁判评分（`tensor_parallel_size: 2`）需要 **2 张 GPU**。
- **GRPO 显存限制**：当前实验配置在 **24 GB 显存下不足**。已有标准 GRPO 的完成记录使用 **2 × RTX 5090（每张 32 GB）**；其余变体是否适用相同显存仍需单独核对，详见 [GRPO 运行清单](reports/TODO_GRPO.md)。

> **路径说明**：当前本地仓库根目录为 `/home/xlx-misaka/projects/assignment5-alignment`（不在 `cs336-2026/assignments/` 下）；在 AutoDL 等远程环境使用时，请先 `cd` 到实际仓库根目录，下文的 `data/`、`models/`、`outputs/` 均相对根目录。

安装基础依赖并运行 CPU 单元测试（现有测试记录为 **26 项通过**）：

~~~bash
uv sync --locked
uv run --no-sync pytest -q
~~~

在配有 NVIDIA GPU 的 Linux x86-64 环境中检查显卡并安装 GPU 依赖：

~~~bash
nvidia-smi
uv sync --locked --extra gpu
~~~

### 2. 准备数据与模型

将数据放入 `data/`，模型权重放入 `models/`。SFT 使用课程预处理后的 UltraChat 数据。

| 实验 | 数据路径 |
| --- | --- |
| GSM8K 与 GRPO | `data/gsm8k/train.jsonl`、`data/gsm8k/test.jsonl` |
| SFT | `data/safety_augmented_ultrachat_200k_single_turn/` 下的 `train.jsonl.gz`、`test.jsonl.gz` |
| DPO | `data/hh/` 下的 `harmless-base`、`helpful-base`、`helpful-online`、`helpful-rejection-sampled` 四个 `.jsonl.gz` 文件 |
| 其余评测 | `data/mmlu/test/`、`data/alpaca_eval/alpaca_eval_gpt4_turbo.json`、`data/simple_safety_tests/simple_safety_tests.csv` |

> **说明**：课程预处理的 SFT 数据位于共享卷 `/mnt/cs336-a5-supplement/data/`（外部环境需自行准备至 `data/`）。从 Hugging Face 下载 Llama 权重前需先申请模型访问权限并登录（详见 [课程数据说明](cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)）；国内网络环境也可改用魔搭社区（ModelScope）下载到相同目录。

#### 方式一：Hugging Face

~~~bash
uv run --no-sync hf download allenai/OLMo-2-0425-1B --local-dir models/OLMo-2-0425-1B
uv run --no-sync hf download meta-llama/Llama-3.1-8B --local-dir models/Llama-3.1-8B
# 重跑 70B 裁判评分时下载
uv run --no-sync hf download meta-llama/Llama-3.3-70B-Instruct --local-dir models/Llama-3.3-70B-Instruct
~~~

#### 方式二：魔搭社区（ModelScope）

~~~bash
# pyproject.toml 未默认包含 modelscope，可先临时安装
pip install modelscope

modelscope download --model allenai/OLMo-2-0425-1B --local_dir models/OLMo-2-0425-1B
modelscope download --model LLM-Research/Meta-Llama-3.1-8B --local_dir models/Llama-3.1-8B
# 重跑 70B 裁判评分时下载
modelscope download --model LLM-Research/Llama-3.3-70B-Instruct --local_dir models/Llama-3.3-70B-Instruct
~~~

### 3. GSM8K 基线与 GRPO

先运行提示词基线评测：

~~~bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cs336_alignment.prompting_baselines \
  --output outputs/repro/prompting_baselines.json
~~~

GRPO 入口必须显式指定一个实验模式，不带参数会退出，不启动训练。先选 `smoke` 试跑 2 步；确认双卡正常后，用 `standard` 复现标准四种子实验：

~~~bash
CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline \
  uv run --no-sync python -m cs336_alignment.grpo_experiments smoke
~~~

| 模式 | 运行内容 |
| --- | --- |
| `smoke` / `correctness` / `standard` | 2 步试跑 / 50 步检查 / 标准四种子 |
| `learning-rate` | 4 个学习率（含 `1e-5` 对照） |
| `prompt` | 两种提示词，每种 4 个种子 |
| `variant-on` / `variant-off` | 仅同策略 / 仅异策略变体，各 16 次 |
| `all` | 依次执行四组消融，共 44 次双卡训练；不含试跑、正确性检查或标准四种子 |

可在任一模式后加 `--dry-run` 预览，不启动训练，例如：

~~~bash
uv run --no-sync python -m cs336_alignment.grpo_experiments all --dry-run
~~~

双卡试跑减少的是步数和验证题数，不代表每卡 24 GB 的显存问题已解决。换机和日志步骤见 [AutoDL 双卡执行说明](reports/TODO_GRPO.md#三autodl-双卡执行步骤)。

### 4. SFT 与 DPO 训练

先运行 SFT，再将其输出目录作为 DPO 的模型输入；如果已有 SFT 检查点，可直接运行 DPO 并将 `--model` 指向已有检查点目录。

~~~bash
# 1. SFT（--output-dir 必须为新目录或空目录）
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline uv run --no-sync python -m scripts.train_sft \
  --model models/Llama-3.1-8B --output-dir models/repro-sft-Llama-3.1-8B \
  --batch-size 4 --gradient-accumulation-steps 8

# 2. DPO（默认使用 cuda:0 与 cuda:1，非断点续训时输出目录不能已存在）
CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline uv run --no-sync python -m scripts.train_dpo \
  --model models/repro-sft-Llama-3.1-8B --output-dir models/repro-dpo-Llama-3.1-8B
~~~

- **显存适配**：[train_sft.py](scripts/train_sft.py) 默认为 `--batch-size 2 --gradient-accumulation-steps 16`（等效总批大小 32）；上方示例的 `4 × 8` 适用于大显存卡，显存紧张时可改回默认值。
- **DPO 试跑**：使用独立输出目录，并添加 `--max-train-pairs 512 --validation-size 32 --eval-every 8`；确认完成 8 次更新、验证和保存后，移除试跑参数再启动正式训练。
- **断点续训**：首次训练时添加 `--save-resume-every 100`；恢复时沿用原来的模型、数据、参数和输出目录，并添加 `--resume`。
- **离线 W&B 同步**：离线运行完成后，可执行 `uv run --no-sync wandb sync wandb/offline-run-<id>` 上传日志（详见 [GRPO 运行清单](reports/TODO_GRPO.md)）。

### 5. 复现四项评测与 70B 裁判评分

以下命令以 DPO 模型为例。快速检查时可添加 `--limit 10` 并使用独立输出目录，正式评测使用完整数据集；评测 SFT 模型时替换模型和输出目录即可，评测基础模型零样本表现时改用对应的 `*_baseline` 模块。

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

> **提示**：MMLU 与 GSM8K 在这一步直接按答案判分，若 `outputs/` 下存在对应 `*_baseline.json`，会自动输出相对基线的变化；AlpacaEval 与 SimpleSafetyTests 在这一步生成回答，下一步再用 70B 裁判模型评分。

#### 70B 裁判评分

1. 修改 [裁判配置](scripts/alpaca_eval_vllm_llama3_3_70b_fn/configs.yaml)，将 `model_name`（当前为 `/root/autodl-tmp/models/Llama-3.3-70B-Instruct`）改为本地 70B 权重的实际绝对路径，并保留 `tensor_parallel_size: 2`。
2. `alpaca_eval_sft.py` 输出的 JSON 中 `generator` 字段默认写入 `llama-3.1-8b-sft`，因此评测 DPO 等模型时请保留 `--name` 参数以在排行榜中区分模型名称：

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
