# GRPO 实验运行与核对清单

> **模型与任务**：`OLMo-2-0425-1B` × GSM8K（`cuda:0` 训练策略模型、`cuda:1` 运行 vLLM 服务，固定端口 `8000`）  
> **参考文档**：[项目 README](../README.md) · [实验报告（GRPO 部分）](writeup.pdf#page=11) · [课程题面](../cs336_spring2026_assignment5_alignment.pdf) · [实验入口](../cs336_alignment/grpo_experiments.py)

---

## 一、显存要求与当前阻塞

| 状态 | 硬件规格 | 说明 |
| --- | --- | --- |
| 当前显存阻塞 | **2 × 24 GB** | 当前配置在 24 GB 单卡显存下不足；不再将双 24 GB 卡作为试跑或正式运行建议 |
| 已有完成记录 | **2 × RTX 5090（32 GB）** | 标准 on-policy 四种子已完成；其余变体（含 GSPO）仍需单独核对显存余量 |

- **双卡显存分工**：`GPU 0` 存放策略模型权重、梯度、优化器状态和训练激活（峰值随回答长度变化）；`GPU 1` 主要容纳 vLLM 权重与 KV cache。两张卡显存不可简单相加。
- **监控建议**：在另一个终端运行 `nvidia-smi -l 1` 观察双卡显存峰值；进入 GSPO 等新变体时重新记录一次。

### 显存核对清单

- [ ] **记录 24 GB OOM 现场**：明确不足发生在模型加载、rollout 生成、训练反向传播还是验证阶段，保存 OOM 日志、实验配置与双卡显存峰值，确认后续实例显存规格。

---

## 二、GRPO 实验进度与入口对照

正式训练默认规格（见 [train_utils.py](../cs336_alignment/train_utils.py#L602) 与 [课程题面](../cs336_spring2026_assignment5_alignment.pdf)）：**200 个 rollout step**，每 10 步验证（1,024 题 × 8 条回答），每 40 步记录训练回答表；每步生成 256 条回答（`group_size=8`），on-policy 使用 1 个训练批（`train_batch_size=256`，`gradient_accumulation_steps=32`），off-policy 切分为 32 个训练批（`train_batch_size=8`，`gradient_accumulation_steps=1`）。

| 实验阶段 | 状态 | 入口函数 | 配置与说明 |
| --- | --- | --- | --- |
| 双卡试跑 | 每次换机执行 | `_run_smoke_on_policy` | 2 步，每步验证 32 题，确认双卡与 W&B 正常 |
| 正确性检查 | **已完成** | `_run_correctness_check_on_policy` | 50 步（`seed 0`），验证奖励从 0.93% 升至 40.21%，见 [报告](writeup.pdf#page=11) |
| 标准四种子 | **已完成** | `_run_4_seed_experiments_on_policy` | `r1_zero`、`lr=1e-5`、`seed 0–3`，第 200 步平均 **45.66%**（标准差 1.14 pp），见 [报告](writeup.pdf#page=12) |
| 学习率消融 | **待运行** | `_run_learning_rate_ablation_on_policy` | `3e-6`、`1e-5`、`3e-5`、`1e-4`（默认 `seed=0`；`1e-5` 已有 4 种子基线） |
| 提示词消融 | **待运行** | `_run_prompt_ablation_on_policy` | `question_only` 与 `r1_zero_three_shot_gsm8k`，各 4 个 seed |
| On-policy 变体 | **待运行** | `_run_variant_ablation_on_policy` | `constant`（GRPO_constant）、`Dr`（Dr. GRPO）、`RFT`、`MaxRL`，各 4 个 seed |
| Off-policy 变体 | **待运行** | `_run_variant_ablation_off_policy` | `none`（naive）、`noclip`、`grpo`（GRPO clip）、`gspo`，各 4 个 seed |
| 自定义估计器 | **待设计运行** | `try_your_own` | 在现有方法上仅改动一项构建新策略梯度估计器，多随机种子对比 |

### 任务清单

- [x] 完成 50 步正确性检查与标准 on-policy 四种子基准实验（`r1_zero`，`lr=1e-5`）。
- [x] 在新实例完成 2 步双卡试跑（`_run_smoke_on_policy`），确认显存与日志链路正常。
- [ ] 完成学习率消融（`3e-6`、`3e-5`、`1e-4`，以已完成的 `1e-5` 为对照；确定后续是否沿用 `1e-5` 或改用最优学习率）。
- [ ] 完成提示词消融（`question_only` 与 `r1_zero_three_shot_gsm8k`，各 4 个随机种子）。
- [ ] 完成 on-policy 变体消融（`GRPO_constant`、`Dr. GRPO`、`RFT`、`MaxRL`，各 4 个随机种子）。
- [ ] 完成 off-policy 变体消融（`none`、`noclip`、`grpo`、`gspo`，各 4 个随机种子）。
- [ ] 设计并运行自定义估计器实验（`try_your_own`），与已有基线同条件对比。

---

## 三、AutoDL 双卡执行步骤

### 1. 检查实例环境、模型与数据

> **路径说明**：本地仓库根目录为 `/home/xlx-misaka/projects/assignment5-alignment`（不在 `cs336-2026/assignments/` 下）；下方的 `/root/autodl-tmp/assignment5-alignment` 为 AutoDL 示例路径，请按实际上传或克隆目录替换。

- [ ] 进入仓库根目录，确认双卡空闲显存、模型权重分片与 GSM8K 数据集就位：

~~~bash
cd /root/autodl-tmp/assignment5-alignment
nvidia-smi
ls -lh models/OLMo-2-0425-1B/config.json \
  data/gsm8k/train.jsonl data/gsm8k/test.jsonl
find models/OLMo-2-0425-1B -maxdepth 1 -name '*.safetensors'
~~~

- [ ] 如为全新实例，安装 GPU 依赖；若本地缺少模型权重，下载到 `models/OLMo-2-0425-1B`（[Ai2 模型页](https://huggingface.co/allenai/OLMo-2-0425-1B)）：

~~~bash
# 新环境安装依赖
uv sync --locked --extra gpu

# 模型缺失时下载
uv run --no-sync hf download allenai/OLMo-2-0425-1B \
  --local-dir models/OLMo-2-0425-1B
~~~

### 2. 选择实验模式

[实验入口](../cs336_alignment/grpo_experiments.py)没有默认模式，不需要改源码。每次选一个模式，所有训练均占用双卡及端口 `8000`，不要并行启动。

- 换机先选 `smoke`（2 步），但它不降低每步生成规模，不能绕过已知的 24 GB 显存不足。
- 单组消融选 `learning-rate`、`prompt`、`variant-on` 或 `variant-off`。学习率组仍含 `1e-5` 对照；若后续变体用调优后的学习率，先核对对照设置。
- 复现已有基线可选 `correctness`（50 步）或 `standard`（标准四种子）。
- 只有明确要串行跑完四组消融时才选 `all`，共 44 次双卡训练，不含试跑、正确性检查或标准四种子。

启动前可预览，例如 `uv run --no-sync python -m cs336_alignment.grpo_experiments all --dry-run`，不会启动训练。

### 3. 启动训练与保存日志

需要长时间后台运行时，先开启会话（如 `tmux new -s grpo`）再执行以下命令。

- [ ] 如使用在线日志，先登录 W&B；网络不稳时将命令中的 `WANDB_MODE=online` 改为 `WANDB_MODE=offline`：

~~~bash
uv run --no-sync wandb login
~~~

- [ ] 启动运行并保存终端日志（`GRPO_JOB` 按本次实验修改，示例默认选 `smoke`）：

~~~bash
mkdir -p outputs/grpo_logs
GRPO_JOB=smoke
GRPO_LOG="outputs/grpo_logs/$GRPO_JOB-$(date +%Y%m%d-%H%M%S).log"
set -o pipefail

CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=online \
  uv run --no-sync python -m cs336_alignment.grpo_experiments "$GRPO_JOB" \
  2>&1 | tee "$GRPO_LOG"
~~~

- [ ] 启动后检查横幅中的 run 名称、`seed`、`prompt`、学习率和设备分配（`policy cuda:0 | vLLM cuda:1`），并确认持续打印 `[TRAIN ...]` 与 `[EVAL ...]`。
- [ ] 若使用离线模式，训练结束后同步离线日志到 W&B（[W&B 同步文档](https://github.com/wandb/docs/blob/main/models/ref/cli/wandb-offline.mdx)）：

~~~bash
ls -d wandb/offline-run-*
uv run --no-sync wandb sync wandb/offline-run-YYYYMMDD_HHMMSS-RUN_ID
~~~

> **断点说明**：当前脚本每次均从 `OLMo-2-0425-1B` 基模型初始化，未提供 checkpoint 续训参数；若中途退出，请保留已有终端日志并按实验组与 `seed` 核对缺失的 run。

---

## 四、W&B 核对与报告整理清单

- [ ] **筛选与完整性检查**：在 W&B `cs336-grpo` 项目按 run 名称、group、seed 与 config 核对第 200 步验证结果；若某步出现 `eval/failed=1`，该步验证记为缺失。
- [ ] **核心曲线与样本核对**：
  - 通用指标：`train/loss`、`train/gradient_norm`、`train/token_entropy`、训练与验证的总奖励/格式奖励、`eval/mean_response_length`（字符数），以及早期与后期的 `rollouts` 样本表。
  - 学习率消融：绘制各学习率最终验证奖励对比图（或记录发散情况）。
  - 提示词消融：对比 `question_only`、`r1_zero` 与 `r1_zero_three_shot_gsm8k` 的平均表现与种子间方差。
  - 算法变体消融：按 rollout step 及统一学习率对比各组曲线；off-policy 组额外对比 `grpo` 与 `gspo` 的 `train/clip_fraction`。
- [ ] **归档与报告同步**：确认终端日志、`wandb/offline-run-*` 已同步或备份到本地，再释放 AutoDL 实例；随后将图表与分析补充至 [实验报告](writeup.pdf) 并更新 [项目 README](../README.md)。
