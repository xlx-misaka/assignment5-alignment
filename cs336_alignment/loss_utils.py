from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from cs336_alignment.data_utils import tokenize_prompt_and_output
from cs336_alignment.model_utils import get_response_log_probs

ALPACA_SFT = (
    Path(__file__).resolve().parent / "prompts_safety" / "alpaca_sft.prompt"
).read_text(encoding="utf-8")


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rewards = raw_rewards_or_advantages.view(-1, 1).contiguous()

    metadata: dict[str, torch.Tensor] = {}

    if importance_reweighting_method == "none":
        per_token_policy_gradient_loss = -policy_log_probs * rewards
    elif importance_reweighting_method == "noclip":
        assert old_log_probs is not None
        per_token_policy_gradient_loss = (
            -rewards * (policy_log_probs - old_log_probs).exp()
        )
    elif importance_reweighting_method == "grpo":
        assert old_log_probs is not None and cliprange is not None
        w = torch.exp(policy_log_probs - old_log_probs)
        per_token_policy_gradient_loss = -rewards * w
        w = w.clamp(1 - cliprange, 1 + cliprange)
        clipped_loss = -rewards * w

        if response_mask is not None:
            clipped_tokens = (
                clipped_loss > per_token_policy_gradient_loss
            ) & response_mask
            metadata["clip_count"] = clipped_tokens.sum()
            metadata["clip_total"] = response_mask.sum()

        per_token_policy_gradient_loss = torch.maximum(
            clipped_loss, per_token_policy_gradient_loss
        )

    else:
        assert (
            old_log_probs is not None
            and cliprange is not None
            and response_mask is not None
        )

        s = (policy_log_probs - old_log_probs).where(response_mask, 0.0).sum(
            dim=-1, keepdim=True
        ) / response_mask.sum(dim=-1, keepdim=True)
        s = s.exp()

        per_token_policy_gradient_loss = -rewards * s

        clipped_loss = -rewards * s.clamp(1 - cliprange, 1 + cliprange)

        clipped_tokens = clipped_loss > per_token_policy_gradient_loss

        metadata["clip_count"] = clipped_tokens.sum()
        metadata["clip_total"] = response_mask.any(-1).sum(-1)

        per_token_policy_gradient_loss = torch.maximum(
            clipped_loss, per_token_policy_gradient_loss
        ).expand_as(policy_log_probs)

    return (per_token_policy_gradient_loss, metadata)


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    per_sequence_policy_gradient_loss = per_token_policy_gradient_loss.where(
        mask == True,
        torch.tensor(
            0.0,
            device=per_token_policy_gradient_loss.device,
            dtype=per_token_policy_gradient_loss.dtype,
        ),
    ).sum(dim=-1)

    if loss_normalization == "sequence":
        per_sequence_policy_gradient_loss = (
            per_sequence_policy_gradient_loss / mask.sum(dim=-1).clamp_min(1)
        )

        total_policy_gradient_loss = (
            per_sequence_policy_gradient_loss.sum(dim=-1)
            / per_sequence_policy_gradient_loss.shape[-1]
        )

    else:
        if normalization_constant is None:
            raise ValueError(
                "Normalization constant must be provided when using 'constant' normalization."
            )
        if normalization_constant <= 0:
            raise ValueError(
                "Normalization constant must be greater than 0 when using 'constant' normalization."
            )

        total_policy_gradient_loss = (
            per_sequence_policy_gradient_loss.sum(dim=-1) / normalization_constant
        )

    return total_policy_gradient_loss


def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """
    Given two language models (`lm`, and the "reference model" `lm_ref`),
    their tokenizer, the DPO beta hyperparameter, a prompt and a pair
    of responses to the prompt, computes the value of the DPO loss for this example.

    lm: torch.nn.Module
        Language model being trained.
    lm_ref: torch.nn.Module
        Reference language model.
    tokenizer: PreTrainedTokenizerBase
        Tokenizer for both language models.
    beta: float
        DPO beta hyperparameter.
    prompt: str
        Prompt for this instance of preference pair.
    response_chosen: str
        Preferred response to the prompt.
    response_rejected: str
        Rejected response to the prompt.

    Returns:
        torch.Tensor with the DPO loss for this example.
    """
    policy_ratio, reference_ratio = compute_dpo_log_ratios(
        lm, lm_ref, tokenizer, prompt, response_chosen, response_rejected
    )
    return -F.logsigmoid(beta * (policy_ratio - reference_ratio))


def compute_dpo_log_ratios(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each model's chosen-minus-rejected log probability on the policy device."""
    format_chosen = ALPACA_SFT.format(instruction=prompt, response=response_chosen)
    format_rejected = ALPACA_SFT.format(instruction=prompt, response=response_rejected)
    eos_token = tokenizer.eos_token
    assert isinstance(eos_token, str)

    tokens = tokenize_prompt_and_output(
        ["", ""],
        [format_chosen + eos_token, format_rejected + eos_token],
        tokenizer,
    )

    device = next(lm.parameters()).device
    device_ref = next(lm_ref.parameters()).device

    def log_ratio(model: torch.nn.Module, target: torch.device) -> torch.Tensor:
        ids = tokens["input_ids"].to(target)
        labels = tokens["labels"].to(target)
        mask = tokens["response_mask"].to(target)
        log_probs = get_response_log_probs(model, ids, labels)["log_probs"]
        sum_dtype = torch.promote_types(log_probs.dtype, torch.float32)
        scores = log_probs.where(mask, 0).sum(dim=-1, dtype=sum_dtype)
        return scores[0] - scores[1]

    policy_ratio = log_ratio(lm, device)
    with torch.no_grad():
        reference_ratio = log_ratio(lm_ref, device_ref).to(device)
    return policy_ratio, reference_ratio
