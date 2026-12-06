"""Select trained native weights for English routes using protected validation only."""

import argparse
import gc
import json
from pathlib import Path

import torch

from check_english_retention import (
    apply_candidate,
    compact_quality,
    evaluate_quality,
    file_sha256,
    load_bundle_predict,
    protected_population,
    resident_checkpoint,
    verify_bundle_manifest,
)
from nanodecision2.english_retention import FOCUS
from nanodecision2.train_views import DatasetView


def qualifies(current, original):
    if (current["count"], current["hard_count"]) != (original["count"], original["hard_count"]):
        raise ValueError("English target validation population changed")
    gain = current["correct"] - original["correct"]
    nll_gain = original["nll"] - current["nll"]
    brier_gain = original["brier"] - current["brier"]
    improved = gain > 0 or max(nll_gain, brier_gain) > 1e-8
    return gain >= 0 and min(nll_gain, brier_gain) >= -1e-10 and improved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "cache", "confirmation-lock", "prepared", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--candidate", action="append", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    verify_bundle_manifest(args.bundle, args.bundle_manifest_sha256)
    predict = load_bundle_predict(args.bundle)
    parent_sha256 = file_sha256(resident_checkpoint(args.bundle))
    cache, protected, lock, protection_ids = protected_population(args.cache, args.confirmation_lock)
    if lock["parent"] != parent_sha256:
        raise ValueError("Protection lock belongs to another model")
    try:
        indices = []
        for index in range(len(protected)):
            row = protected[index]
            if row["language"] == "en" and row["task"] in FOCUS:
                indices.append(index)
        focus = DatasetView(protected, indices)
        loaded = predict.load(args.bundle, args.device)
        original = compact_quality(evaluate_quality(loaded[0], focus, args.device, 8))["cells"]
        del loaded
        records = []
        for path in args.candidate:
            loaded = predict.load(args.bundle, args.device)
            identity, payload = apply_candidate(loaded, path, parent_sha256)
            digest = file_sha256(args.prepared)
            if payload["settings"]["prepared_sha256"] != digest:
                raise ValueError("The candidate used a different prepared corpus")
            result = compact_quality(evaluate_quality(loaded[0], focus, args.device, 8))["cells"]
            eligible = [task for task in FOCUS if qualifies(result[f"slice:en:{task}"], original[f"slice:en:{task}"])]
            records.append({**identity, "trained_tasks": eligible,
                            "cells": {task: result[f"slice:en:{task}"] for task in FOCUS},
                            "dev": payload["dev_metrics"]})
            print(json.dumps({"step": identity["step"], "trained_tasks": eligible}), flush=True)
            del loaded
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()

        def rank(record):
            tasks = record["trained_tasks"]
            gains = sum(record["cells"][task]["correct"] - original[f"slice:en:{task}"]["correct"]
                        for task in tasks)
            nll_gain = sum(original[f"slice:en:{task}"]["nll"] - record["cells"][task]["nll"] for task in tasks)
            return len(tasks), gains, nll_gain, record["dev"]["macro_task_accuracy"]

        winner = max(records, key=rank)
        proof = {
            "protected_ids_sha256": protection_ids,
            "source_bundle_sha256": args.bundle_manifest_sha256,
            "test_accessed": False,
            "original": {task: original[f"slice:en:{task}"] for task in FOCUS},
            "focused_validation_rows": len(focus),
            "candidates": records,
            "winner": winner if winner["trained_tasks"] else None,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(proof, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(args.output)
    finally:
        cache.close()


if __name__ == "__main__":
    main()
