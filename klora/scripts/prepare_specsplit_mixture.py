#!/usr/bin/env python3
"""Build a test-disjoint SpecBench/mixed/Dolly training mixture from cached target features."""
import hashlib
import json
import os
import random
import re
import time
import traceback
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABEL = "prepare_specsplit_mixture_20261203_02"
RUN = ROOT / "report/klora/runs" / LABEL
DATA = ROOT / "data/klora/specsplit_mixture_20261203_02"
SPEC = ROOT / "data/klora/specbench_disjoint_20261203_01"
MIXED = ROOT / "data/klora/mixed_chat_20261201_03"
DIVERSE = ROOT / "data/klora/diverse_target_chat_20261201_01"
EOS = {248044, 248046}


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def shingles(text):
    tokens = words(text)
    return {tuple(tokens[i:i + 12]) for i in range(len(tokens) - 11)} if len(tokens) >= 24 else set()


def stratified(candidates, count, rng, length_key):
    candidates = sorted(candidates, key=lambda row: (row[length_key], row["id"]))
    chosen = []
    for part in range(4):
        group = candidates[part * len(candidates) // 4:(part + 1) * len(candidates) // 4]
        rng.shuffle(group)
        chosen.extend(group[:count // 4])
    assert len(chosen) == count
    rng.shuffle(chosen)
    return chosen


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    DATA.mkdir(parents=True, exist_ok=False)
    started = time.time()
    try:
        (RUN / "status.json").write_text(json.dumps({"state": "running", "pid": os.getpid()}, indent=2) + "\n")
        spec_rows = [json.loads(line) for line in (SPEC / "prepared_prompts.jsonl").read_text().splitlines()]
        spec_train = [row for row in spec_rows if row["split"] == "train"]
        spec_val = [row for row in spec_rows if row["split"] == "validation"]
        assert len(spec_train) == 288 and len(spec_val) == 48
        spec_features = {row["id"]: json.loads((SPEC / (row["id"] + ".json")).read_text()) for row in spec_rows}
        split = json.loads((SPEC / "split.json").read_text())
        test_ids = set(split["split_question_ids"]["test"])
        assert not test_ids & {row["question_id"] for row in spec_rows}
        forbidden_exact = {norm(row["prompt"]) for row in spec_rows}
        forbidden_shingles = set()
        test_questions = [json.loads(line) for line in (SPEC / "test_question.jsonl").read_text().splitlines()]
        for row in [*spec_rows, *test_questions]:
            prompt = row.get("prompt", row.get("turns", [""])[0])
            forbidden_exact.add(norm(prompt))
            forbidden_shingles.update(shingles(prompt))

        mixed = json.loads((MIXED / "manifest.json").read_text())["records"]
        dolly_manifest = json.loads((DIVERSE / "manifest.json").read_text())["records"]
        dolly_prepared = {row["id"]: row for row in
                          (json.loads(line) for line in (ROOT / "data/klora/diverse_target_20261201_01/prepared_prompts.jsonl").read_text().splitlines())}
        rng = random.Random(20261203)
        selected = []
        rejected = Counter()
        used_exact = {norm(row["prompt"]) for row in spec_rows}
        used_sources = set()

        def eligible(row):
            key = norm(row["prompt"])
            if key in forbidden_exact or key in used_exact:
                rejected["exact_prompt"] += 1
                return False
            if shingles(row["prompt"]) & forbidden_shingles:
                rejected["evaluation_12_word_shingle"] += 1
                return False
            first_eos = next((i for i, token in enumerate(row["output_tokens"][:128]) if token in EOS), None)
            if first_eos is not None and first_eos < 31:
                rejected["fewer_than_32_pre_eos_targets"] += 1
                return False
            if not Path(row["feature_path"]).exists():
                rejected["missing_features"] += 1
                return False
            return True

        mixed_groups = {group: [] for group in ("math", "code", "grounded", "translation")}
        for row in mixed:
            if row["split"] == "train" and eligible(row):
                mixed_groups[row["group"]].append(row)
        for group, candidates in mixed_groups.items():
            for row in stratified(candidates, 216, rng, "prompt_tokens_without_chat"):
                selected.append({**row, "dataset_source": "mixed_" + group, "presentation_weight": 1})
                used_exact.add(norm(row["prompt"]))
                used_sources.add(row["source_key"])

        dolly_groups = {}
        for row in dolly_manifest:
            if row["split"] != "train" or not row["id"].startswith("dolly-"):
                continue
            if row["id"] in used_sources:
                rejected["source_already_used_by_mixed"] += 1
                continue
            if not eligible(row):
                continue
            category = dolly_prepared[row["id"]]["category"]
            dolly_groups.setdefault(category, []).append(row)
        assert len(dolly_groups) == 8, dolly_groups.keys()
        for category, candidates in sorted(dolly_groups.items()):
            for row in stratified(candidates, 108, rng, "prompt_tokens"):
                selected.append({**row, "category": category, "dataset_source": "dolly_" + category,
                                 "presentation_weight": 1})
                used_exact.add(norm(row["prompt"]))
                used_sources.add(row["id"])

        train = []
        for row in spec_train:
            train.append({**spec_features[row["id"]], "dataset_source": "specbench_" + row["category"],
                          "presentation_weight": 2})
        train.extend(selected)
        validation = [{**spec_features[row["id"]], "dataset_source": "specbench_" + row["category"],
                       "presentation_weight": 1} for row in spec_val]
        assert len(train) == 2016 and len(validation) == 48 and len(selected) == 1728
        assert len({norm(row["prompt"]) for row in train}) == 2016
        assert not {norm(row["prompt"]) for row in train} & {norm(row["prompt"]) for row in validation}
        assert not test_ids & {row["question_id"] for row in [*train, *validation] if "question_id" in row}
        rng.shuffle(train)
        presentations_per_epoch = sum(row["presentation_weight"] for row in train)
        in_domain_presentations = sum(
            row["presentation_weight"] for row in train
            if row["dataset_source"].startswith("specbench_")
        )
        assert presentations_per_epoch == 2304 and in_domain_presentations == 576
        manifest = {
            "complete": True,
            "records": [*train, *validation],
            "unique_train_prompts": 2016,
            "validation_prompts": 48,
            "presentations_per_epoch": presentations_per_epoch,
            "in_domain_presentation_fraction": in_domain_presentations / presentations_per_epoch,
            "output_token_limit": 128,
            "stop_at_eos": True,
            "test_rows": 0,
        }
        (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        provenance = {
            "counts": dict(Counter(row["dataset_source"].split("_")[0] for row in train)),
            "groups": dict(Counter(row["dataset_source"] for row in train)),
            "rejected": dict(rejected),
            "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                              (SPEC / "split.json", MIXED / "manifest.json", DIVERSE / "manifest.json",
                               ROOT / "data/klora/diverse_target_20261201_01/prepared_prompts.jsonl")},
            "specbench_test_exact_and_12_word_shingle_overlap": 0,
            "source_rows_shared_between_mixed_and_dolly": 0,
            "selection": "four prompt-length strata per group; fixed seed 20261203",
        }
        (DATA / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
        result = {"state": "completed", "dataset": str(DATA), "train": 2016, "validation": 48,
                  "presentations_per_epoch": presentations_per_epoch, "provenance": provenance,
                  "elapsed_seconds": time.time() - started}
        (RUN / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        (RUN / "status.json").write_text(json.dumps({"state": "completed", "exit_code": 0, "pid": os.getpid(),
                                                      "finished_at": time.time()}, indent=2) + "\n")
        (RUN / "exit_code").write_text("0\n")
    except BaseException as error:
        (RUN / "failure.json").write_text(json.dumps({"error": repr(error), "traceback": traceback.format_exc()}, indent=2) + "\n")
        (RUN / "status.json").write_text(json.dumps({"state": "failed", "exit_code": 1, "error": repr(error)}, indent=2) + "\n")
        (RUN / "exit_code").write_text("1\n")
        raise


if __name__ == "__main__":
    main()
