"""Train an instruction-tuned causal language model on HH preference pairs."""

import argparse
import fcntl
import json
import math
import os
import random
import time
from collections.abc import Sequence
from hashlib import file_digest
from itertools import batched, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
import wandb
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.hh_data import HH_DATA_DIR, HH_SOURCES, HHExample, load_hh_dataset
from cs336_alignment.loss_utils import (
    compute_dpo_log_ratios,
    compute_per_instance_dpo_loss,
)

WANDB_PROJECT = "cs336-dpo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/sft-Llama-3.1-8B")
    parser.add_argument("--data-dir", type=Path, default=HH_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("models/dpo-Llama-3.1-8B"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference-device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--validation-size", type=int, default=200)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument(
        "--max-train-pairs", type=int, help="Limit training pairs for a smoke test."
    )
    parser.add_argument(
        "--save-resume-every",
        type=int,
        help="Optimizer updates between recovery saves. Fresh runs default to 0 (off).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from this output directory's recovery file.",
    )
    args = parser.parse_args()

    for name in (
        "epochs",
        "validation_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "beta",
        "log_every",
        "eval_every",
        "max_train_pairs",
    ):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.save_resume_every is not None and args.save_resume_every < 0:
        parser.error("--save-resume-every must be nonnegative")
    return args


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    examples: Sequence[HHExample],
) -> tuple[float, float]:
    model.eval()
    counts = torch.zeros(2, dtype=torch.int64, device=next(model.parameters()).device)
    for example in examples:
        policy_ratio, reference_ratio = compute_dpo_log_ratios(
            model,
            reference,
            tokenizer,
            example["instruction"],
            example["chosen"],
            example["rejected"],
        )
        counts += torch.stack((policy_ratio > 0, policy_ratio > reference_ratio))
    policy_correct, reward_correct = counts.tolist()
    return policy_correct / len(examples), reward_correct / len(examples)


def save_best_checkpoint(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    destination: Path,
    metrics: dict[str, int | float],
) -> None:
    with TemporaryDirectory(prefix=".dpo-", dir=destination.parent) as directory:
        staging = Path(directory) / "checkpoint"
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        (staging / "validation.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        previous = Path(directory) / "previous"
        if destination.exists():
            destination.rename(previous)
        try:
            staging.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise


def recovery_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = {
        name: getattr(args, name)
        for name in (
            "model",
            "epochs",
            "seed",
            "validation_size",
            "max_train_pairs",
            "gradient_accumulation_steps",
            "learning_rate",
            "beta",
            "eval_every",
        )
    }
    settings["device_type"] = torch.device(args.device).type
    settings["reference_device_type"] = torch.device(args.reference_device).type
    data_hashes = []
    for source in HH_SOURCES:
        with (args.data_dir / f"{source}.jsonl.gz").open("rb") as file:
            data_hashes.append(file_digest(file, "sha256").hexdigest())
    settings["hh_data"] = data_hashes
    return settings


def save_training_state(destination: Path, state: dict[str, Any]) -> None:
    with TemporaryDirectory(prefix=".dpo-resume-", dir=destination.parent) as directory:
        staging = Path(directory) / destination.name
        with staging.open("wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        staging.replace(destination)


def main() -> None:
    args = parse_args()
    if args.resume or args.save_resume_every:
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        lock_path = args.output_dir.parent / f".{args.output_dir.name}.resume.lock"
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SystemExit(
                    f"Training is already using {args.output_dir}"
                ) from error
            train(args)
    else:
        train(args)


def train(args: argparse.Namespace) -> None:
    devices = [torch.device(args.device), torch.device(args.reference_device)]
    for device in devices:
        if device.type == "cpu":
            continue
        if device.type != "cuda" or not torch.cuda.is_available():
            raise SystemExit(
                "Choose an available CUDA device or use cpu for a smoke test."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(f"{device} is unavailable.")
    policy_device, reference_device = devices
    if not args.resume and args.output_dir.exists():
        raise SystemExit(f"Choose a new output directory: {args.output_dir}")
    recovery_path = args.output_dir.with_name(f"{args.output_dir.name}.resume.pt")
    if not args.resume and recovery_path.exists():
        raise SystemExit(f"Recovery file exists: {recovery_path}. Use --resume.")

    recovery = {}
    if args.resume:
        if not recovery_path.is_file():
            raise SystemExit(f"No recovery file found: {recovery_path}")
        recovery = torch.load(
            recovery_path, map_location="cpu", mmap=True, weights_only=True
        )
    save_every = args.save_resume_every
    if save_every is None:
        save_every = recovery.get("save_every", 0)
    settings = recovery_settings(args) if save_every or args.resume else {}
    if args.resume:
        saved_settings = recovery["settings"]
        changed = [key for key, value in settings.items() if value != saved_settings.get(key)]
        if changed:
            raise SystemExit(f"Training configuration changed: {', '.join(changed)}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"[INIT ] Loading HH from {args.data_dir}", flush=True)
    examples = load_hh_dataset(args.data_dir)
    if len(examples) <= args.validation_size:
        raise SystemExit("HH must contain more pairs than --validation-size.")
    random.shuffle(examples)
    validation = examples[: args.validation_size]
    training = examples[args.validation_size :]
    if args.max_train_pairs is not None:
        training = training[: args.max_train_pairs]
    updates_per_epoch = math.ceil(len(training) / args.gradient_accumulation_steps)
    total_updates = args.epochs * updates_per_epoch
    step = recovery.get("step", 0)
    if args.resume and step == total_updates:
        print(f"[DONE ] Training already completed at step {step:,}.", flush=True)
        return

    training_order = recovery.get("training_order", list(range(len(training))))
    last_epoch, completed_updates = divmod(step, updates_per_epoch)

    print(f"[INIT ] Loading policy from {args.model} on {policy_device}", flush=True)
    model, tokenizer = get_model_and_tokenizer(args.model, str(policy_device))
    print(
        f"[INIT ] Loading reference from {args.model} on {reference_device}", flush=True
    )
    reference, _ = get_model_and_tokenizer(args.model, str(reference_device))
    reference.eval().requires_grad_(False)
    model.config.use_cache = False
    reference.config.use_cache = False
    eos_token = tokenizer.eos_token
    if not isinstance(eos_token, str):
        raise TypeError("DPO requires a tokenizer with a text EOS token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = eos_token

    # Avoid foreach temporaries that scale with the size of the policy.
    optimizer = torch.optim.RMSprop(
        model.parameters(), lr=args.learning_rate, foreach=False
    )
    if args.resume:
        model.load_state_dict(recovery.pop("model"))
        optimizer.load_state_dict(recovery.pop("optimizer"))
        # Release the file mapping held by optimizer tensors that stay on CPU.
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                    state[key] = value.clone()

    run_name = f"dpo-{Path(args.model).name}-seed-{args.seed}"
    if args.resume:
        run_name += f"-resume-{step}"
    dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    banner = [
        "╭─ CS336 · DPO Training ".ljust(71, "─"),
        f"│ Run          {run_name}",
        f"│ Model        {args.model}",
        f"│ Devices      policy {policy_device} · reference {reference_device} · {dtype}",
        (
            f"│ Training     {args.epochs} epoch(s) · {len(training):,} pairs · "
            f"{total_updates:,} updates"
        ),
        f"│ Batch        1 pair × {args.gradient_accumulation_steps} accumulation steps",
        f"│ Optimizer    RMSprop · lr {args.learning_rate:g} · beta {args.beta:g}",
        (
            f"│ Validation   {len(validation):,} pairs · "
            f"every {args.eval_every} update(s) and at the end"
        ),
        f"│ Logging      W&B {WANDB_PROJECT} · train every {args.log_every} update(s)",
        f"│ Checkpoint   {args.output_dir} · highest validation accuracy",
    ]
    if save_every:
        banner.append(f"│ Recovery     every {save_every} update(s) · {recovery_path}")
    banner.append("╰" + "─" * 70)
    print("\n".join(banner), flush=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "model"
    }
    config.update(
        optimizer="RMSprop",
        dtype=dtype,
        total_updates=total_updates,
        train_pairs=len(training),
        validation_pairs=len(validation),
        save_resume_every=save_every,
        resumed_from_step=step,
    )
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    with wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        config={"model_id": args.model, "training": config},
    ) as run:
        model.train()
        best_accuracy = -1.0
        best_step = 0
        if args.resume:
            validation_path = args.output_dir / "validation.json"
            if validation_path.is_file():
                best = json.loads(validation_path.read_text(encoding="utf-8"))
                best_accuracy, best_step = best["accuracy"], best["step"]
                run.summary["best_validation_accuracy"] = best_accuracy
                run.summary["best_checkpoint_step"] = best_step
            random.setstate(recovery["python_rng"])
            torch.set_rng_state(recovery["torch_rng"])
            if policy_device.type == "cuda":
                torch.cuda.set_rng_state(recovery["cuda_rng"], policy_device)
            recovery.clear()
            print(f"[READY] Resuming after optimizer update {step:,}\n", flush=True)
        else:
            print("[READY] Starting training\n", flush=True)
        step_width = len(str(total_updates))
        for epoch in range(last_epoch + 1, args.epochs + 1):
            if completed_updates == 0:
                random.shuffle(training_order)
            groups = batched(training_order, args.gradient_accumulation_steps)
            for group in islice(groups, completed_updates, None):
                update_loss = torch.zeros((), device=policy_device)
                for index in group:
                    example = training[index]
                    loss = compute_per_instance_dpo_loss(
                        model,
                        reference,
                        tokenizer,
                        args.beta,
                        example["instruction"],
                        example["chosen"],
                        example["rejected"],
                    ) / len(group)
                    loss.backward()
                    update_loss += loss.detach()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                progress = f"{step:0{step_width}d}/{total_updates}"
                log_data: dict[str, int | float] = {}
                if step in (1, total_updates) or step % args.log_every == 0:
                    train_loss = float(update_loss)
                    log_data = {
                        "train/loss": train_loss,
                        "train/learning_rate": args.learning_rate,
                        "train/pairs": len(group),
                        "train/epoch": epoch,
                    }
                    print(
                        f"[TRAIN {progress}] loss={train_loss:.4f}  "
                        f"lr={args.learning_rate:.2e}  pairs={len(group):,}  "
                        f"epoch={epoch}/{args.epochs}",
                        flush=True,
                    )
                if step == total_updates or step % args.eval_every == 0:
                    print(f"[EVAL  {progress}] Running validation…", flush=True)
                    eval_start = time.monotonic()
                    accuracy, reward_accuracy = evaluate(
                        model, reference, tokenizer, validation
                    )
                    model.train()
                    log_data["eval/accuracy"] = accuracy
                    log_data["eval/reward_accuracy"] = reward_accuracy
                    elapsed = time.monotonic() - eval_start
                    print(
                        f"[EVAL  {progress}] accuracy={accuracy:.2%}  "
                        f"reward_accuracy={reward_accuracy:.2%}  {elapsed:.1f}s",
                        flush=True,
                    )
                    if accuracy > best_accuracy:
                        best_accuracy, best_step = accuracy, step
                        print(f"[SAVE  {progress}] {args.output_dir}", flush=True)
                        save_best_checkpoint(
                            model,
                            tokenizer,
                            args.output_dir,
                            {
                                "step": step,
                                "accuracy": accuracy,
                                "reward_accuracy": reward_accuracy,
                            },
                        )
                        run.summary["best_validation_accuracy"] = best_accuracy
                        run.summary["best_checkpoint_step"] = best_step
                if log_data:
                    run.log(log_data, step=step)

                if save_every and (step % save_every == 0 or step == total_updates):
                    save_start = time.monotonic()
                    save_training_state(
                        recovery_path,
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "training_order": training_order,
                            "settings": settings,
                            "save_every": save_every,
                            "python_rng": random.getstate(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": (
                                torch.cuda.get_rng_state(policy_device)
                                if policy_device.type == "cuda"
                                else None
                            ),
                        },
                    )
                    elapsed = time.monotonic() - save_start
                    print(
                        f"[RESUME {progress}] Saved {recovery_path} in {elapsed:.1f}s",
                        flush=True,
                    )
            completed_updates = 0

        print(
            f"[DONE ] Best validation accuracy {best_accuracy:.2%} at step {best_step:,} · "
            f"saved to {args.output_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
