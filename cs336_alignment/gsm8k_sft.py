import argparse
from pathlib import Path

from cs336_alignment.eval_utils import (
    evaluate_zero_shot,
    parse_zero_shot_args,
    report_sft_results,
)
from cs336_alignment.gsm8k_baseline import (
    PROJECT_PATH,
    PROMPT_PATH,
    load_gsm8k_examples,
    score_response,
)

OUTPUT_PATH = PROJECT_PATH / "outputs"
SFT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sft-Llama-3.1-8B"


def parse_args() -> argparse.Namespace:
    return parse_zero_shot_args(
        "GSM8K (SFT)",
        model=SFT_MODEL_PATH,
        dataset=PROJECT_PATH / "data" / "gsm8k" / "test.jsonl",
        output=OUTPUT_PATH / "gsm8k_sft.json",
    )


def format_prompts(examples: list[dict[str, str]]) -> list[str]:
    task = (PROMPT_PATH / "gsm8k_zero_shot.prompt").read_text(encoding="utf-8")
    alpaca = (PROMPT_PATH / "alpaca_sft.prompt").read_text(encoding="utf-8")
    return [
        alpaca.format(instruction=task.format_map(example), response="")
        for example in examples
    ]


def benchmark(args: argparse.Namespace) -> None:
    examples = load_gsm8k_examples(args.dataset, args.limit)
    prompts = format_prompts(examples)
    results = evaluate_zero_shot(args, "GSM8K (SFT)", examples, prompts, score_response)
    report_sft_results(
        args.output,
        results,
        baseline_path=OUTPUT_PATH / "gsm8k_baseline.json",
        example_fields=("question", "answer", "reference_solution"),
    )


if __name__ == "__main__":
    benchmark(parse_args())
