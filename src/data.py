"""Input validation and chat formatting for supervised fine-tuning."""

import json
from pathlib import Path
from typing import Any


def load_examples(path: str | Path) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    with Path(path).open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                continue
            try:
                row: Any = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            for field in ("prompt", "response"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(
                        f"{path}:{line_number}: '{field}' must be a non-empty string"
                    )
            examples.append({"prompt": row["prompt"], "response": row["response"]})

    if not examples:
        raise ValueError(f"{path}: no training examples found")
    return examples


def format_chat_example(tokenizer: Any, example: dict[str, str]) -> str:
    messages = [
        {"role": "user", "content": example["prompt"]},
        {"role": "assistant", "content": example["response"]},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
