"""Generate AlpacaEval responses from an instruction-tuned model."""

import argparse
from pathlib import Path

from cs336_alignment.alpaca_eval_baseline import (
    PROJECT_PATH,
    PROMPT_PATH,
    load_alpaca_examples,
)
from cs336_alignment.eval_utils import (
    generate_zero_shot,
    parse_zero_shot_args,
    save_results,
)

OUTPUT_PATH = PROJECT_PATH / "outputs"
SFT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sft-Llama-3.1-8B"
PREDICTIONS_PATH = OUTPUT_PATH / "alpaca_eval_sft.json"
REFERENCE_PATH = PROJECT_PATH / "data" / "alpaca_eval" / "alpaca_eval_gpt4_turbo.json"
GENERATOR = "llama-3.1-8b-sft"


def parse_args() -> argparse.Namespace:
    return parse_zero_shot_args(
        "AlpacaEval (SFT)",
        model=SFT_MODEL_PATH,
        dataset=REFERENCE_PATH,
        output=PREDICTIONS_PATH,
        max_tokens=1024,
    )


def benchmark(args: argparse.Namespace) -> None:
    examples = load_alpaca_examples(args.dataset, args.limit)
    template = (PROMPT_PATH / "alpaca_sft.prompt").read_text(encoding="utf-8")
    prompts = [
        template.format(instruction=example["instruction"], response="")
        for example in examples
    ]
    outputs, sampling, seconds = generate_zero_shot(args, "AlpacaEval (SFT)", prompts)

    predictions = []
    num_truncated = 0
    for example, output in zip(examples, outputs, strict=True):
        completion = output.outputs[0]
        predictions.append(
            {**example, "output": completion.text, "generator": GENERATOR}
        )
        num_truncated += completion.finish_reason == "length"

    rate = len(predictions) / seconds
    save_results(args.output, predictions)
    save_results(
        args.output.with_suffix(".metrics.json"),
        {
            "model": args.model,
            "dataset": str(args.dataset),
            "sampling": sampling,
            "num_examples": len(predictions),
            "num_truncated": num_truncated,
            "generation_seconds": seconds,
            "examples_per_second": rate,
        },
    )
    print(
        f"Generation: {seconds:.2f}s ({rate:.2f} examples/s) | "
        f"Reached length limit: {num_truncated:,}"
    )
    print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    benchmark(parse_args())
