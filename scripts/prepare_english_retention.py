"""Prepare leakage-safe English retention rows from the original train cache.

The output intentionally contains encoded cache rows, not authored benchmark rows.
The protected caches are consulted only for their state token IDs; their labels are
never copied into the training artifact.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Iterable

import torch

from nanodecision2.data import CacheDataset
from nanodecision2.runtime import sha256 as file_sha256


TASKS = ("topic", "spam", "phishing")
DEFAULT_TRAIN_CAPS = {"topic": 1500, "spam": 700, "phishing": 400}


def json_sha256(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def state_key(row: dict) -> tuple[int, ...]:
    return tuple(int(token) for token in row["state_ids"])


def state_digest(state: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    for token in state:
        digest.update(int(token).to_bytes(4, "little", signed=True))
    return digest.hexdigest()


def replay_digest(replay: dict) -> str:
    canonical = {
        f"{language}/{task}": [int(index) for index in indices]
        for (language, task), indices in sorted(replay.items())
    }
    return json_sha256(canonical)


def write_json_atomic(path: Path, value: object) -> None:
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(scratch, path)


def validation_states(cache_path: Path) -> tuple[set[tuple[int, ...]], dict]:
    states: set[tuple[int, ...]] = set()
    manifest = None
    counts = {}
    for split in ("validation", "test"):
        cohort = CacheDataset(cache_path, split)
        try:
            cohort.verify()
            manifest = cohort.manifest
            counts[split] = len(cohort)
            # Deliberately inspect state_ids only. Protected labels never enter memory.
            for index in range(len(cohort)):
                states.add(tuple(int(token) for token in cohort[index]["state_ids"]))
        finally:
            cohort.close()
    if manifest is None:
        raise ValueError(f"No validation/test manifest found in {cache_path}")
    return states, {
        "path": str(cache_path),
        "fingerprint": manifest["fingerprint"],
        "split_counts": counts,
        "unique_state_count": len(states),
    }


def hard_label(row: dict) -> tuple[int, int] | None:
    targets = [float(value) for value in row["target_probs"]]
    if not targets or max(targets) < 1.0 - 1e-7:
        return None
    return len(targets), max(range(len(targets)), key=targets.__getitem__)


def deterministic_indices(length: int, count: int, seed: int) -> list[int]:
    if count < 1:
        raise ValueError("--scan must be positive")
    rng = random.Random(seed)
    return rng.sample(range(length), min(length, count))


def ordered_groups(groups: dict, seed: int, task: str, split: str) -> list[list[tuple[int, dict]]]:
    """Interleave hard-label buckets to avoid majority-label-only retention sets."""
    buckets: dict[tuple, list[tuple[str, list[tuple[int, dict]]]]] = collections.defaultdict(list)
    for state, rows in groups.items():
        labels = []
        for _, row in rows:
            label = hard_label(row)
            if label is None:
                raise ValueError("Retention groups require hard training labels")
            labels.append(label)
        signatures = tuple(sorted(labels))
        digest = state_digest(state)
        order = hashlib.sha256(f"{seed}:{task}:{split}:{digest}".encode()).hexdigest()
        buckets[signatures].append((order, rows))
    for values in buckets.values():
        values.sort(key=lambda item: item[0])
    keys = sorted(buckets, key=repr)
    result: list[list[tuple[int, dict]]] = []
    while keys:
        next_keys = []
        for key in keys:
            values = buckets[key]
            if values:
                result.append(values.pop(0)[1])
            if values:
                next_keys.append(key)
        keys = next_keys
    return result


def choose_groups(
    groups: dict,
    limit: int,
    seed: int,
    task: str,
    split: str,
    forbidden_states: set[tuple[int, ...]],
) -> tuple[list[tuple[int, dict]], set[tuple[int, ...]]]:
    chosen: list[tuple[int, dict]] = []
    states: set[tuple[int, ...]] = set()
    for rows in ordered_groups(groups, seed, task, split):
        state = state_key(rows[0][1])
        if state in forbidden_states or len(chosen) + len(rows) > limit:
            continue
        chosen.extend(rows)
        states.add(state)
        if len(chosen) == limit:
            break
    return chosen, states


def decorated_row(index: int, row: dict, source_prepared_sha256: str) -> dict:
    result = dict(row)
    result["retention_provenance"] = {
        "source": "original_cache_train",
        "source_index": int(index),
        "source_cache_split": "train",
        "source_state_sha256": state_digest(state_key(row)),
        "replay_prepared_sha256": source_prepared_sha256,
    }
    return result


def cell_counts(rows: Iterable[dict]) -> dict[str, int]:
    counts = collections.Counter(f'{row["language"]}/{row["task"]}' for row in rows)
    return dict(sorted(counts.items()))


def label_counts(rows: Iterable[dict]) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for row in rows:
        label = hard_label(row)
        if label is None:
            raise ValueError("Expected a hard retention label for the audit")
        counts[f'{row["task"]}/{label[0]}choices/label{label[1]}'] += 1
    return dict(sorted(counts.items()))


def prepare(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, args.threads))
    if args.output.exists():
        raise FileExistsError(f"Output must not already exist: {args.output}")

    prior_sha = file_sha256(args.replay_prepared)
    prior = torch.load(args.replay_prepared, map_location="cpu", weights_only=True)
    if not isinstance(prior, dict) or not isinstance(prior.get("replay"), dict):
        raise ValueError("--replay-prepared does not contain a replay map")
    original_replay = prior["replay"]
    original_replay_sha = replay_digest(original_replay)

    source = CacheDataset(args.cache, "train")
    try:
        source.verify()
        fingerprint = source.manifest["fingerprint"]
        if prior.get("cache_fingerprint") != fingerprint:
            raise ValueError("Replay prepared cache fingerprint does not match --cache")
        for cell, indices in original_replay.items():
            if not (isinstance(cell, tuple) and len(cell) == 2):
                raise ValueError("Replay map cell keys must be (language, task) tuples")
            if any(not isinstance(index, int) or not 0 <= index < len(source) for index in indices):
                raise ValueError(f"Out-of-range replay index in {cell}")

        excluded_states, original_audit = validation_states(args.cache)
        protected_audits = [original_audit]
        for protected_path in args.protected_cache:
            states, audit = validation_states(protected_path)
            excluded_states.update(states)
            protected_audits.append(audit)

        replay = {}
        replay_discarded: collections.Counter[str] = collections.Counter()
        replay_languages = set()
        for cell, indices in sorted(original_replay.items()):
            retained = []
            for index in indices:
                row = source[index]
                actual_cell = (row.get("language"), row.get("task"))
                if actual_cell != cell:
                    raise ValueError(
                        f"Replay index {index} declares {cell}, but cache row is {actual_cell}"
                    )
                if state_key(row) in excluded_states:
                    replay_discarded[f"{cell[0]}/{cell[1]}"] += 1
                    continue
                retained.append(index)
            if retained:
                replay[cell] = retained
                replay_languages.add(cell[0])
        if replay_languages != {"en", "ko"}:
            raise ValueError(f"Filtered replay must retain both en and ko, found {replay_languages}")
        replay_sha = replay_digest(replay)

        sampled_indices = deterministic_indices(len(source), args.scan, args.seed)
        target_replay_indices = []
        for task in TASKS:
            target_replay_indices.extend(replay.get(("en", task), []))
        candidate_indices = list(dict.fromkeys(target_replay_indices + sampled_indices))

        groups_by_task: dict[str, dict[tuple[int, ...], list[tuple[int, dict]]]] = {
            task: collections.defaultdict(list) for task in TASKS
        }
        rejected: collections.Counter[str] = collections.Counter()
        for index in candidate_indices:
            row = source[index]
            task = row.get("task")
            if row.get("language") != "en" or task not in groups_by_task:
                continue
            if row.get("split") not in (None, "train"):
                raise ValueError(f"Cache train index {index} claims split={row.get('split')!r}")
            state = state_key(row)
            if state in excluded_states:
                rejected["validation_or_test_state_overlap"] += 1
                continue
            if hard_label(row) is None:
                rejected["non_hard_target"] += 1
                continue
            groups_by_task[task][state].append((index, row))

        selected_dev: list[tuple[int, dict]] = []
        dev_states: set[tuple[int, ...]] = set()
        for task in TASKS:
            rows, states = choose_groups(
                groups_by_task[task], args.dev_per_task, args.seed, task, "dev", set()
            )
            selected_dev.extend(rows)
            dev_states.update(states)

        selected_train: list[tuple[int, dict]] = []
        train_states: set[tuple[int, ...]] = set()
        for task in TASKS:
            rows, states = choose_groups(
                groups_by_task[task], args.train_caps[task], args.seed, task, "train", dev_states
            )
            selected_train.extend(rows)
            train_states.update(states)

        if train_states & dev_states:
            raise AssertionError("State-token group leaked across derived train/dev")
        if (train_states | dev_states) & excluded_states:
            raise AssertionError("Validation/test state leaked into retention rows")
        for task in TASKS:
            if not any(row[1]["task"] == task for row in selected_train):
                raise ValueError(f"No independent train rows available for en/{task}")
            if not any(row[1]["task"] == task for row in selected_dev):
                raise ValueError(f"No independent dev rows available for en/{task}")

        train_rows = [decorated_row(index, row, prior_sha) for index, row in selected_train]
        dev_rows = [decorated_row(index, row, prior_sha) for index, row in selected_dev]
        provenance_indices = {
            "train": [int(index) for index, _ in selected_train],
            "dev": [int(index) for index, _ in selected_dev],
        }
        payload = {
            "train": train_rows,
            "dev": dev_rows,
            "replay": replay,
            "cache_fingerprint": fingerprint,
            "data_sha256": {
                "source_replay_prepared": prior_sha,
                "source_replay_map": original_replay_sha,
                "replay_map": replay_sha,
                "train_source_indices": json_sha256(provenance_indices["train"]),
                "dev_source_indices": json_sha256(provenance_indices["dev"]),
            },
        }

        args.output.mkdir(parents=True, exist_ok=False)
        scratch = args.output / "prepared.pt.tmp"
        torch.save(payload, scratch)
        os.replace(scratch, args.output / "prepared.pt")
        prepared_sha = file_sha256(args.output / "prepared.pt")

        audit = {
            "version": 1,
            "mode": "original-cache-train English retention with state-token-disjoint derived dev",
            "seed": args.seed,
            "scan_requested": args.scan,
            "scan_actual": min(args.scan, len(source)),
            "candidate_index_count": len(candidate_indices),
            "source_cache": {
                "path": str(args.cache),
                "fingerprint": fingerprint,
                "train_count": len(source),
            },
            "protected_caches": protected_audits,
            "validation_test_unique_states_excluded": len(excluded_states),
            "overlap_checks": {
                "train_dev_state_tokens": 0,
                "selected_protected_state_tokens": 0,
            },
            "caps": {"train": args.train_caps, "dev_per_task": args.dev_per_task},
            "counts": {
                "train": len(train_rows),
                "dev": len(dev_rows),
                "train_cells": cell_counts(train_rows),
                "dev_cells": cell_counts(dev_rows),
                "train_labels": label_counts(train_rows),
                "dev_labels": label_counts(dev_rows),
                "available_state_groups": {task: len(groups_by_task[task]) for task in TASKS},
                "rejected": dict(sorted(rejected.items())),
            },
            "digests": {
                "replay_prepared_sha256": prior_sha,
                "source_replay_map_sha256": original_replay_sha,
                "replay_map_sha256": replay_sha,
                "train_source_indices_sha256": payload["data_sha256"]["train_source_indices"],
                "dev_source_indices_sha256": payload["data_sha256"]["dev_source_indices"],
                "prepared_pt_sha256": prepared_sha,
            },
            "replay": {
                "cell_count": len(replay),
                "index_count": sum(len(indices) for indices in replay.values()),
                "source_index_count": sum(len(indices) for indices in original_replay.values()),
                "discarded_protected_state_count": sum(replay_discarded.values()),
                "discarded_protected_state_by_cell": dict(sorted(replay_discarded.items())),
            },
            "row_shape": {
                "required": [
                    "state_ids", "pair_ids", "option_ids", "type", "values",
                    "target_probs", "weight", "task", "language",
                ],
                "metadata": "Full original encoded row plus retention_provenance",
            },
        }
        write_json_atomic(args.output / "data-audit.json", audit)
        print(json.dumps({
            "event": "english_retention_prepared",
            "output": str(args.output),
            "train_cells": audit["counts"]["train_cells"],
            "dev_cells": audit["counts"]["dev_cells"],
            "prepared_pt_sha256": prepared_sha,
        }, sort_keys=True), flush=True)
    except Exception:
        if args.output.exists() and not any(args.output.iterdir()):
            args.output.rmdir()
        raise
    finally:
        source.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--protected-cache", type=Path, action="append", default=[],
        help="Optional sealed cache; validation/test state IDs are exclusion-only. Repeatable.",
    )
    parser.add_argument("--replay-prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scan", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--dev-per-task", type=int, default=80)
    parser.add_argument("--topic-train", type=int, default=DEFAULT_TRAIN_CAPS["topic"])
    parser.add_argument("--spam-train", type=int, default=DEFAULT_TRAIN_CAPS["spam"])
    parser.add_argument("--phishing-train", type=int, default=DEFAULT_TRAIN_CAPS["phishing"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 80 <= args.dev_per_task <= 160:
        parser.error("--dev-per-task must be between 80 and 160")
    args.train_caps = {
        "topic": args.topic_train,
        "spam": args.spam_train,
        "phishing": args.phishing_train,
    }
    if any(value < 1 for value in args.train_caps.values()):
        parser.error("train caps must be positive")
    return args


if __name__ == "__main__":
    prepare(parse_args())
