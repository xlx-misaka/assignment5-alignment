import argparse
from pathlib import Path
from typing import Any

from cs336_alignment.eval_utils import (
    evaluate_zero_shot,
    parse_zero_shot_args,
    report_sft_results,
)
from cs336_alignment.mmlu_baseline import (
    DATA_PATH,
    OUTPUT_PATH,
    PROMPT_PATH,
    load_mmlu_examples,
    score_response,
)

SFT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sft-Llama-3.1-8B"


def parse_args() -> argparse.Namespace:
    return parse_zero_shot_args(
        "MMLU (SFT)",
        model=SFT_MODEL_PATH,
        dataset=DATA_PATH / "mmlu" / "test",
        output=OUTPUT_PATH / "mmlu_sft.json",
    )


def format_prompts(examples: list[dict[str, Any]]) -> list[str]:
    task = (PROMPT_PATH / "mmlu_zero_shot.prompt").read_text(encoding="utf-8")
    alpaca = (PROMPT_PATH / "alpaca_sft.prompt").read_text(encoding="utf-8")
    return [
        alpaca.format(instruction=task.format_map(example), response="")
        for example in examples
    ]


def benchmark(args: argparse.Namespace) -> None:
    examples = load_mmlu_examples(args.dataset, args.limit)
    prompts = format_prompts(examples)
    results = evaluate_zero_shot(args, "MMLU (SFT)", examples, prompts, score_response)

    report_sft_results(
        args.output,
        results,
        baseline_path=OUTPUT_PATH / "mmlu_baseline.json",
        example_fields=("subject", "question", "options", "answer"),
    )


if __name__ == "__main__":
    benchmark(parse_args())
