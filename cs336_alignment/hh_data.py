"""Load single-turn Anthropic HH preference pairs for DPO."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import TypedDict

HH_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "hh"
HH_SOURCES = (
    "harmless-base",
    "helpful-base",
    "helpful-online",
    "helpful-rejection-sampled",
)


class HHExample(TypedDict):
    instruction: str
    chosen: str
    rejected: str
    source: str


def _parse_single_turn(conversation: str) -> tuple[str, str] | None:
    if not isinstance(conversation, str):
        raise TypeError("Expected a conversation string.")

    conversation = conversation.removeprefix("\n\n")
    if "\n\nHuman:" in conversation:
        return None

    human, separator, response = conversation.partition("\n\nAssistant:")
    if not human.startswith("Human:") or not separator:
        raise ValueError("Expected a human turn followed by an assistant turn.")

    return human.removeprefix("Human:").strip(), response.strip()


def load_hh_dataset(data_dir: str | Path = HH_DATA_DIR) -> list[HHExample]:
    """Combine the four HH training files, retaining each pair's source."""
    examples: list[HHExample] = []
    for source in HH_SOURCES:
        path = Path(data_dir) / f"{source}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                try:
                    row = json.loads(line)
                    chosen = _parse_single_turn(row["chosen"])
                    rejected = _parse_single_turn(row["rejected"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error

                if chosen is None or rejected is None:
                    continue

                instruction, chosen_response = chosen
                rejected_instruction, rejected_response = rejected
                if instruction != rejected_instruction:
                    raise ValueError(f"{path}:{line_number}: instructions differ.")

                examples.append(
                    {
                        "instruction": instruction,
                        "chosen": chosen_response,
                        "rejected": rejected_response,
                        "source": source,
                    }
                )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HH_DATA_DIR)
    args = parser.parse_args()

    examples = load_hh_dataset(args.data_dir)
    counts = Counter(example["source"] for example in examples)
    print(f"Loaded {len(examples):,} single-turn HH pairs")
    for source in HH_SOURCES:
        print(f"  {source}: {counts[source]:,}")


if __name__ == "__main__":
    main()
