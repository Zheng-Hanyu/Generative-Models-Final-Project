#!/usr/bin/env python3
"""Create a category-stratified, prompt-disjoint SpecBench adaptation split."""
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/spec_bench/question.jsonl"
DATA = ROOT / "data/klora/specbench_disjoint_20261203_01"
SEED = 20261203


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    assert not DATA.exists(), f"Refusing to overwrite {DATA}"
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    assert len(rows) == 480
    assert len({row["question_id"] for row in rows}) == len(rows)
    assert len({norm(row["turns"][0]) for row in rows}) == len(rows)
    DATA.mkdir(parents=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    rng = random.Random(SEED)
    split_rows = {"train": [], "validation": [], "test": []}
    split_counts = {}
    for category in sorted(groups):
        candidates = list(groups[category])
        rng.shuffle(candidates)
        n = len(candidates)
        n_train = round(0.6 * n)
        n_validation = round(0.1 * n)
        partitions = {
            "train": candidates[:n_train],
            "validation": candidates[n_train:n_train + n_validation],
            "test": candidates[n_train + n_validation:],
        }
        split_counts[category] = {key: len(value) for key, value in partitions.items()}
        for split, values in partitions.items():
            split_rows[split].extend(values)
    assert {key: len(value) for key, value in split_rows.items()} == {
        "train": 288, "validation": 48, "test": 144
    }
    all_ids = [row["question_id"] for values in split_rows.values() for row in values]
    assert len(set(all_ids)) == 480
    for values in split_rows.values():
        rng.shuffle(values)

    prepared = []
    for split in ("train", "validation"):
        for row in split_rows[split]:
            prompt = row["turns"][0].strip()
            prepared.append({
                "id": f"specsplit-{row['question_id']:05d}",
                "question_id": row["question_id"],
                "category": row["category"],
                "prompt": prompt,
                "split": split,
                "normalized_prompt_sha256": hashlib.sha256(norm(prompt).encode()).hexdigest(),
                "source": "SpecBench first turn; disjoint in-domain adaptation split",
            })
    (DATA / "prepared_prompts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prepared)
    )
    (DATA / "test_question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split_rows["test"])
    )
    (DATA / "train_validation_question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split_rows["train"] + split_rows["validation"])
    )
    for path in DATA.glob("*.jsonl"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (DATA / (path.name + ".sha256")).write_text(digest + "\n")
    write_json(DATA / "split.json", {
        "schema": 1,
        "seed": SEED,
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "sampling": "uniform within each category; 60/10/30 percent with round; all question ids and first turns disjoint",
        "counts": {key: len(value) for key, value in split_rows.items()},
        "category_counts": split_counts,
        "split_question_ids": {key: [row["question_id"] for row in value] for key, value in split_rows.items()},
        "test_usage": "final online evaluation only; no target feature capture, training, validation, or checkpoint selection",
        "prompt_usage": "first turn only, matching the existing vLLM SpecBench serving path",
    })
    print(json.dumps({
        "dataset": str(DATA),
        "counts": {key: len(value) for key, value in split_rows.items()},
        "test_categories": dict(Counter(row["category"] for row in split_rows["test"])),
    }, indent=2))


if __name__ == "__main__":
    main()
