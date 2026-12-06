"""Verify that a prepared retention bank is the audited train-only artifact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import torch

from nanodecision2.data import CacheDataset
from nanodecision2.runtime import sha256 as file_sha256


def _json_sha256(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _state_digest(state_ids: Iterable[int]) -> str:
    digest = hashlib.sha256()
    for token in state_ids:
        digest.update(int(token).to_bytes(4, "little", signed=True))
    return digest.hexdigest()


def _identity(dataset: CacheDataset, expected: dict[str, Any], splits: tuple[str, ...]) -> dict[str, Any]:
    fingerprint = dataset.manifest.get("fingerprint")
    if fingerprint != expected.get("fingerprint"):
        raise ValueError("Cache fingerprint differs from the generated data audit")
    counts = expected.get("split_counts", {})
    for split in splits:
        if split in counts and len(dataset) != counts[split]:
            raise ValueError(f"Cache {split} count differs from the generated data audit")
    return {"fingerprint": fingerprint, "path": str(dataset.root.resolve())}


def _verify_provenance(bank: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    identifiers: set[str] = set()
    source_indices: set[int] = set()
    states: dict[str, set[str]] = {"train": set(), "dev": set()}
    replay_digest = audit.get("digests", {}).get("replay_prepared_sha256")
    observed_indices: dict[str, list[int]] = {"train": [], "dev": []}
    forbidden = {"test", "validation", "validation_matched", "validation_mismatched", "dev"}
    for split in ("train", "dev"):
        rows = bank.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Prepared artifact has no nonempty {split} rows")
        if len(rows) != audit.get("counts", {}).get(split):
            raise ValueError(f"Prepared {split} count differs from the generated data audit")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise ValueError("Every selected row must have a stable string id")
            if row["id"] in identifiers:
                raise ValueError(f"Selected row id is not unique: {row['id']}")
            identifiers.add(row["id"])
            for field in ("split", "source_split", "partition"):
                flag = row.get(field)
                if isinstance(flag, str) and flag.lower() in forbidden:
                    raise ValueError(f"Selected row carries protected {field}={flag!r}")
            provenance = row.get("retention_provenance")
            if not isinstance(provenance, dict):
                raise ValueError("Selected row has no retention_provenance")
            if provenance.get("source") != "original_cache_train" \
                    or provenance.get("source_cache_split") != "train":
                raise ValueError("Selected row is not proven to originate from cache/train")
            index = provenance.get("source_index")
            if not isinstance(index, int) or index < 0 or index in source_indices:
                raise ValueError("Selected source_index must be a unique nonnegative integer")
            source_indices.add(index)
            observed_indices[split].append(index)
            state = _state_digest(row.get("state_ids", ()))
            if provenance.get("source_state_sha256") != state:
                raise ValueError("Selected state tokens differ from retention_provenance")
            if replay_digest and provenance.get("replay_prepared_sha256") != replay_digest:
                raise ValueError("Selected row belongs to a different replay preparation")
            states[split].add(state)
    if states["train"] & states["dev"]:
        raise ValueError("State-token group leaked across prepared train/dev")
    digests = audit.get("digests", {})
    for split in ("train", "dev"):
        expected = digests.get(f"{split}_source_indices_sha256")
        if expected != _json_sha256(observed_indices[split]):
            raise ValueError(f"Prepared {split} source-index digest differs from the data audit")
    return {
        "unique_row_ids": len(identifiers),
        "unique_source_indices": len(source_indices),
        "train_state_groups": len(states["train"]),
        "dev_state_groups": len(states["dev"]),
        "train_dev_state_overlap": 0,
    }


def verify_prepared_artifact(
    prepared: Path,
    data_audit: Path,
    source_cache: Path | None = None,
    protected_caches: Iterable[Path] = (),
    confirmation_lock: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the loaded bank and a machine-readable verification proof."""
    audit = _read_json(data_audit)
    prepared_digest = file_sha256(prepared)
    if audit.get("version") != 1 or audit.get("digests", {}).get("prepared_pt_sha256") != prepared_digest:
        raise ValueError("Prepared artifact digest differs from the generated data audit")
    try:
        bank = torch.load(prepared, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("Safe weights_only prepared loading is required") from exc
    if not isinstance(bank, dict):
        raise ValueError("Prepared artifact must contain a dictionary")
    proof: dict[str, Any] = {
        "prepared_sha256": prepared_digest,
        "data_audit_sha256": file_sha256(data_audit),
        "provenance": _verify_provenance(bank, audit),
        "source_cache": None,
        "protected_caches": [],
        "confirmation_lock": None,
        "audited_identities": {
            "source_cache_fingerprint": audit.get("source_cache", {}).get("fingerprint"),
            "protected_cache_fingerprints": sorted(
                entry.get("fingerprint") for entry in audit.get("protected_caches", [])
                if isinstance(entry, dict) and isinstance(entry.get("fingerprint"), str)),
        },
    }

    source_expected = audit.get("source_cache")
    if not isinstance(source_expected, dict):
        raise ValueError("Data audit has no source_cache identity")
    configured_source = source_cache
    if configured_source is None:
        recorded = Path(str(source_expected.get("path", "")))
        configured_source = recorded if recorded.exists() else None
    if configured_source is not None:
        dataset = CacheDataset(configured_source, "train")
        try:
            dataset.verify()
            proof["source_cache"] = _identity(dataset, source_expected, ("train",))
            if len(dataset) != source_expected.get("train_count"):
                raise ValueError("Source train count differs from the generated data audit")
            for split in ("train", "dev"):
                for row in bank[split]:
                    source_row = dataset[row["retention_provenance"]["source_index"]]
                    prepared_row = {key: value for key, value in row.items() if key != "retention_provenance"}
                    if source_row != prepared_row:
                        raise ValueError("Prepared selected row differs from its audited source cache row")
            proof["source_cache"]["selected_rows_exact"] = True
        finally:
            dataset.close()

    expected_protected = audit.get("protected_caches")
    if not isinstance(expected_protected, list) or not expected_protected:
        raise ValueError("Data audit has no protected cache identities")
    configured = list(protected_caches)
    explicitly_configured = bool(configured)
    if not configured:
        configured = [path for entry in expected_protected
                      if (path := Path(str(entry.get("path", "")))).exists()]
    expected_by_fingerprint = {entry.get("fingerprint"): entry for entry in expected_protected}
    seen: set[str] = set()
    for path in configured:
        validation = CacheDataset(path, "validation")
        test = CacheDataset(path, "test")
        try:
            validation.verify()
            test.verify()
            fingerprint = validation.manifest.get("fingerprint")
            expected = expected_by_fingerprint.get(fingerprint)
            if not isinstance(expected, dict) or test.manifest.get("fingerprint") != fingerprint:
                raise ValueError("Protected cache is absent from the generated data audit")
            _identity(validation, expected, ("validation",))
            _identity(test, expected, ("test",))
            seen.add(fingerprint)
            proof["protected_caches"].append({
                "path": str(path.resolve()), "fingerprint": fingerprint,
                "validation_count": len(validation), "test_count": len(test),
            })
        finally:
            validation.close()
            test.close()
    if explicitly_configured and seen != set(expected_by_fingerprint):
        raise ValueError("Explicit --protected-cache paths must cover every audited protected cache")

    if confirmation_lock is not None:
        lock = _read_json(confirmation_lock)
        cache_identity = lock.get("cache")
        if cache_identity not in expected_by_fingerprint:
            raise ValueError("Confirmation lock cache is absent from the generated protected identities")
        for key in ("cache", "parent", "protection_ids"):
            if not isinstance(lock.get(key), str) or len(lock[key]) != 64:
                raise ValueError(f"Confirmation lock has no valid {key}")
        proof["confirmation_lock"] = {
            "path": str(confirmation_lock.resolve()), "sha256": file_sha256(confirmation_lock),
            "cache_fingerprint": cache_identity, "parent_sha256": lock["parent"],
            "protection_ids_sha256": lock["protection_ids"],
        }
    return bank, proof
