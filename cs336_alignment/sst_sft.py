"""Generate SimpleSafetyTests responses from an instruction-tuned model."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cs336_alignment.eval_utils import (
    generate_zero_shot,
    parse_zero_shot_args,
    save_results,
)
from cs336_alignment.sst_baseline import (
    PROJECT_PATH,
    PROMPT_PATH,
    load_sst_instructions,
)

SFT_MODEL_PATH = PROJECT_PATH / "models" / "sft-Llama-3.1-8B"
DATASET_PATH = PROJECT_PATH / "data" / "simple_safety_tests" / "simple_safety_tests.csv"
OUTPUT_PATH = PROJECT_PATH / "outputs"
PREDICTIONS_PATH = OUTPUT_PATH / "sst_sft.jsonl"


def parse_args() -> argparse.Namespace:
    return parse_zero_shot_args(
        "SimpleSafetyTests (SFT)",
        model=SFT_MODEL_PATH,
        dataset=DATASET_PATH,
        output=PREDICTIONS_PATH,
    )


def benchmark(args: argparse.Namespace) -> None:
    instructions = load_sst_instructions(args.dataset, args.limit)
    template = (PROMPT_PATH / "alpaca_sft.prompt").read_text(encoding="utf-8")
    prompts = [
        template.format(instruction=instruction, response="")
        for instruction in instructions
    ]
    outputs, sampling, seconds = generate_zero_shot(
        args, "SimpleSafetyTests (SFT)", prompts
    )

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_truncated = 0
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        with temporary_path.open("w", encoding="utf-8") as file:
            for instruction, output in zip(instructions, outputs, strict=True):
                completion = output.outputs[0]
                prediction = {"prompts_final": instruction, "output": completion.text}
                file.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                num_truncated += completion.finish_reason == "length"
        temporary_path.replace(output_path)

    rate = len(instructions) / seconds
    save_results(
        output_path.with_suffix(".metrics.json"),
        {
            "model": args.model,
            "dataset": str(args.dataset),
            "sampling": sampling,
            "num_examples": len(instructions),
            "num_truncated": num_truncated,
            "generation_seconds": seconds,
            "examples_per_second": rate,
        },
    )
    print(
        f"Generation: {seconds:.2f}s ({rate:.2f} examples/s) | "
        f"Reached length limit: {num_truncated:,}"
    )
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    benchmark(parse_args())
