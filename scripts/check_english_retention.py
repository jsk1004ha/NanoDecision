"""Select an English repair without weakening the frozen bilingual guards.

Selection uses the original 6,000-row protected validation population and a
checkpoint-supplied independent development metric.  The optional test split
is evaluated only after the winner has been frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanodecision2.data import CacheDataset, collate  # noqa: E402
from nanodecision2.multilingual import language_key  # noqa: E402
from nanodecision2.probability import metrics, softmax  # noqa: E402
from nanodecision2.quality_gates import QualityReport  # noqa: E402
from nanodecision2.runtime import sha256 as file_sha256  # noqa: E402
from nanodecision2.training import INPUTS  # noqa: E402
from nanodecision2.train_views import validation_view  # noqa: E402


PROTECTION_LIMIT = 6000
PROTECTION_SEED = 20260929
NUMERIC_TOLERANCE = 1e-10


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_report(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify_bundle_manifest(bundle: Path, expected_sha256: str) -> dict[str, str]:
    """Verify the pinned recursive manifest chain without trusting filenames."""
    root = bundle.resolve()
    top = root / "manifest.json"
    if file_sha256(top) != expected_sha256:
        raise ValueError("The prediction bundle differs from the pinned manifest")
    verified = {"manifest.json": expected_sha256}
    pending = [top]
    while pending:
        manifest = pending.pop()
        files = read_json(manifest).get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError(f"Missing sealed files in {manifest}")
        for name, expected in files.items():
            if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
                raise ValueError(f"Invalid sealed bundle entry: {name!r}")
            path = (manifest.parent / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Sealed entry escapes or is absent: {name}")
            relative = path.relative_to(root).as_posix()
            if relative in verified:
                if verified[relative] != expected:
                    raise ValueError(f"Conflicting bundle seals for {relative}")
                continue
            if file_sha256(path) != expected:
                raise ValueError(f"Bundle file failed integrity check: {relative}")
            verified[relative] = expected
            if path.name == "manifest.json" and isinstance(read_json(path).get("files"), dict):
                pending.append(path)
    return verified


def load_bundle_predict(bundle: Path):
    path = bundle / "predict.py"
    if not path.is_file():
        raise ValueError(f"Bundle has no predict.py: {bundle}")
    sys.path.insert(0, str(bundle.resolve()))
    name = "_english_retention_bundle_" + hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load bundle prediction module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "load", None)):
        raise ValueError("Bundle predict.py must expose load(bundle, device)")
    return module


def resident_checkpoint(bundle: Path) -> Path:
    found = [path for path in (bundle / "previous/base/model.safetensors",
                               bundle / "base/model.safetensors") if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected one sealed resident checkpoint, found {[str(p) for p in found]}")
    return found[0]


def protected_population(cache_root: Path, lock_path: Path):
    lock = read_json(lock_path)
    for key in ("cache", "protection_ids", "parent"):
        if not isinstance(lock.get(key), str) or len(lock[key]) != 64:
            raise ValueError(f"Confirmation lock has no valid {key}")
    dataset = CacheDataset(cache_root, "validation")
    dataset.verify()
    view = validation_view(dataset, PROTECTION_LIMIT, PROTECTION_SEED)
    if len(view) != PROTECTION_LIMIT:
        raise ValueError(f"Protected validation must contain exactly {PROTECTION_LIMIT} rows")
    ids_sha256 = hashlib.sha256("\n".join(view[i]["id"] for i in range(len(view))).encode()).hexdigest()
    fingerprint = dataset.manifest.get("fingerprint")
    if fingerprint != lock["cache"] or ids_sha256 != lock["protection_ids"]:
        raise ValueError("The protected cache identity or fixed validation population changed")
    return dataset, view, lock, ids_sha256


def compact_quality(report: dict[str, Any]) -> dict[str, Any]:
    cells = report["task_quality"]["cells"]
    return {
        "count": report["count"],
        "accuracy": report["accuracy"],
        "nll": report["nll"],
        "brier": report["brier_to_target"],
        "macro_task_accuracy": report["macro_task_accuracy"],
        "macro_task_error": report["macro_task_error"],
        "cells": {key: {field: cell[field] for field in
                         ("count", "hard_count", "correct", "accuracy", "nll", "brier")}
                  for key, cell in cells.items()},
    }


def _quality(value: dict[str, Any]) -> dict[str, Any]:
    """Accept a raw validate report or its lossless compact gate representation."""
    if isinstance(value.get("cells"), dict):
        return value
    if isinstance(value.get("task_quality", {}).get("cells"), dict):
        return compact_quality(value)
    raise ValueError("Quality report has no per-task cells")


def _compare_cells(candidate: dict[str, Any], reference: dict[str, Any],
                   keys: Iterable[str], label: str, probability_metrics: tuple[str, ...] = ("nll", "brier"),
                   tolerance: float = NUMERIC_TOLERANCE) -> dict[str, Any]:
    failures: list[dict[str, str]] = []
    for key in sorted(set(keys)):
        r = reference["cells"].get(key)
        c = candidate["cells"].get(key)
        if r is None:
            continue
        if c is None or c.get("count") != r.get("count") or c.get("hard_count") != r.get("hard_count"):
            failures.append({"cell": key, "reason": "missing_or_changed_population"})
            continue
        if c.get("correct", -1) < r.get("correct", 0):
            failures.append({"cell": key, "reason": "accuracy_regression"})
        for metric in probability_metrics:
            observed = c.get(metric)
            if not isinstance(observed, (int, float)) or not math.isfinite(observed):
                failures.append({"cell": key, "reason": f"nonfinite_{metric}"})
            elif observed > r[metric] + tolerance:
                failures.append({"cell": key, "reason": f"{metric}_regression"})
    return {"name": label, "passed": not failures, "failures": failures}


def retention_gate(incumbent: dict[str, Any], korean_reference: dict[str, Any],
                   candidate: dict[str, Any]) -> dict[str, Any]:
    """Pure, zero-relaxation bilingual promotion gate used by CLI and tests."""
    parent = _quality(incumbent)
    repair = _quality(korean_reference)
    current = _quality(candidate)
    language_keys = ["language:en", "language:ko"]
    slice_keys = [key for key in parent["cells"] if key.startswith(("slice:en:", "slice:ko:"))]
    # The previous repair establishes an aggregate Korean floor.  Per-slice
    # protection remains bound to the original incumbent, exactly as in the
    # official promotion gate; do not invent a second repair-slice contract.
    repair_keys = ["language:ko"]
    languages = _compare_cells(current, parent, language_keys, "original_languages",
                               probability_metrics=("nll",), tolerance=1e-12)
    slices = _compare_cells(current, parent, slice_keys, "original_slices")
    original = {"name": "original_bilingual", "languages": languages, "slices": slices,
                "passed": languages["passed"] and slices["passed"],
                "failures": languages["failures"] + slices["failures"]}
    korean = _compare_cells(current, repair, repair_keys, "korean_repair")
    delta = current["macro_task_error"] - parent["macro_task_error"]
    improves = delta < -1e-8 or (abs(delta) <= 1e-8 and current["nll"] < parent["nll"] - 1e-8)
    return {
        "original": original,
        "korean_repair": korean,
        "promotion": {"macro_task_error_delta": delta, "improves": improves},
        "passed": original["passed"] and korean["passed"] and improves,
    }


def _dev_metric(payload: dict[str, Any], prepared: tuple[str, int] | None = None) -> dict[str, Any]:
    settings_value = payload.get("settings")
    settings = settings_value if isinstance(settings_value, dict) else {}
    value = payload.get("independent_dev_metric", settings.get("independent_dev_metric"))
    if value is None and prepared is not None:
        source_sha256, count = prepared
        scores = payload.get("dev_metrics")
        if settings.get("prepared_sha256") != source_sha256 or not isinstance(scores, dict) or scores.get("count") != count:
            raise ValueError("Candidate development scores do not identify the prepared split")
        value = {"split": "dev", "source_sha256": source_sha256, "count": count,
                 "accuracy": scores.get("accuracy"), "nll": scores.get("nll"),
                 "brier": scores.get("brier_to_target"), "macro_task_accuracy": scores.get("macro_task_accuracy")}
    if not isinstance(value, dict):
        raise ValueError("Candidate must supply independent_dev_metric in the checkpoint or settings")
    if value.get("split") != "dev" or not isinstance(value.get("source_sha256"), str) \
            or len(value["source_sha256"]) != 64:
        raise ValueError("Independent metric must identify a digest-locked dev split")
    for key in ("count", "accuracy", "nll", "brier"):
        number = value.get(key)
        if not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"Independent dev metric has invalid {key}")
    if value["count"] <= 0 or not 0 <= value["accuracy"] <= 1:
        raise ValueError("Independent dev metric has an invalid population or accuracy")
    return value


def select_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Freeze a winner using only protected validation and independent dev."""
    eligible = [record for record in records if record["gate"]["passed"]]
    if not eligible:
        raise ValueError("No candidate passed every protected retention gate")
    def rank(record: dict[str, Any]):
        dev = record["independent_dev_metric"]
        macro = dev.get("macro_task_accuracy", dev["accuracy"])
        return (-macro, -dev["accuracy"], dev["nll"], dev["brier"], record["checkpoint_sha256"])
    return min(eligible, key=rank)


def confirmation_exit_code(result: dict[str, Any], gate: dict[str, Any]) -> int:
    """Record the sealed confirmation verdict without altering selection."""
    eligible = gate.get("passed") is True
    result["deployment_eligible"] = eligible
    return 0 if eligible else 2


def _parameter_name(name: str, available: dict[str, torch.nn.Parameter]) -> str:
    variants = [name] + [name[len(prefix):] for prefix in ("base.", "model.", "module.")
                         if name.startswith(prefix)]
    matches = [variant for variant in variants if variant in available]
    if len(matches) != 1:
        raise ValueError(f"Candidate parameter does not identify one model.base parameter: {name}")
    return matches[0]


def apply_candidate(loaded, checkpoint: Path, parent_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("Safe weights_only checkpoint loading is required") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("parameters"), dict) or not payload["parameters"]:
        raise ValueError("Candidate must have nonempty {parameters,parent_sha256,step,settings}")
    if payload.get("parent_sha256") != parent_sha256 or "step" not in payload or not isinstance(payload.get("settings"), dict):
        raise ValueError("Candidate identity or required native checkpoint metadata is invalid")
    model = loaded[0]
    if not isinstance(getattr(model, "base", None), torch.nn.Module):
        raise ValueError("Bundle model has no replaceable model.base")
    available = dict(model.base.named_parameters())
    resolved: dict[str, torch.Tensor] = {}
    for source_name, tensor in payload["parameters"].items():
        if not isinstance(source_name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Candidate parameters must map names to tensors")
        name = _parameter_name(source_name, available)
        parameter = available[name]
        if not parameter.requires_grad:
            raise ValueError(f"Candidate attempts to replace a frozen parameter: {name}")
        if name in resolved or tuple(tensor.shape) != tuple(parameter.shape) or not tensor.is_floating_point():
            raise ValueError(f"Candidate parameter mismatch: {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Candidate parameter is non-finite: {name}")
        resolved[name] = tensor.detach().float().cpu()
    alpha = float(payload["settings"].get("alpha", 1.0))
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Candidate settings.alpha must be finite and in [0,1]")
    with torch.no_grad():
        for name, target in resolved.items():
            parameter = available[name]
            parent = parameter.detach().float().cpu()
            parameter.copy_(torch.lerp(parent, target, alpha).to(parameter.device, parameter.dtype))
    identity = {"path": str(checkpoint.resolve()), "checkpoint_sha256": file_sha256(checkpoint),
                "parent_sha256": parent_sha256, "step": payload["step"], "settings": payload["settings"],
                "alpha": alpha, "parameter_names": sorted(resolved)}
    return identity, payload


def attach_head(loaded, path: Path, checkpoint_sha256: str, tokenizer_sha256: str,
                source_sha256: str, bundle_manifest_sha256: str, reserve=None, incumbent_tasks=(),
                trained_model=None, trained_tasks=()):
    from nanodecision2.english_retention_head import EnglishRetentionHead, FOCUS

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("source_sha256") != source_sha256:
        raise ValueError("The head was fitted against a different prepared corpus")
    head = EnglishRetentionHead(payload, parent_sha256=checkpoint_sha256, tokenizer_sha256=tokenizer_sha256)
    model = loaded[0]
    original = model.apply_backends
    incumbent_tasks = frozenset(incumbent_tasks)
    trained_tasks = frozenset(trained_tasks)
    raw_tasks = incumbent_tasks | trained_tasks
    calibrated_incumbent = payload.get("prediction_source") == "incumbent"
    if calibrated_incumbent and (incumbent_tasks != frozenset(FOCUS)
                                 or trained_tasks
                                 or payload.get("bundle_manifest_sha256") != bundle_manifest_sha256):
        raise ValueError("Incumbent calibration requires the identical model and all train-derived routes")
    if raw_tasks:
        from nanodecision2.retention_routing import RetentionScorer

        model.base_scorer = RetentionScorer(model.base, reserve, head.match, incumbent_tasks,
                                            trained_model, trained_tasks)

    def scored(logits, inputs, backends):
        current = original(logits, inputs, backends)
        if not raw_tasks or calibrated_incumbent:
            return head.apply(current, inputs)
        fallback = [task in raw_tasks for task in head.match(inputs)]
        if all(fallback):
            return current
        adapted = head.apply(current, inputs)
        if any(fallback):
            mask = torch.tensor(fallback, device=current.device, dtype=torch.bool).unsqueeze(1)
            return torch.where(mask, current, adapted)
        return adapted

    model.apply_backends = scored
    shared = {id(parameter) for parameter in model.base.parameters()}
    copies = {id(parameter): parameter.numel() for view in (reserve, trained_model) if view is not None
              for parameter in view.parameters() if id(parameter) not in shared}
    return {"path": str(path.resolve()), "sha256": file_sha256(path), "id": head.calibrator_id,
            "incumbent_tasks": sorted(incumbent_tasks), "calibrated_incumbent": calibrated_incumbent,
            "trained_tasks": sorted(trained_tasks), "additional_native_parameters": sum(copies.values())}


def load_trial(predict, args, path, parent_sha256, tokenizer_sha256, prepared, protection_ids=None):
    loaded = predict.load(args.bundle, args.device)
    reserve = trained_model = scope = None
    trained_tasks = ()
    incumbent_tasks = args.incumbent_task
    if incumbent_tasks or args.native_scope:
        from nanodecision2.english_retention import FOCUS, install_initial_parameters
        from nanodecision2.retention_routing import clone_with_shared_weights, load_native_scope

        parameters = torch.load(path, map_location="cpu", weights_only=True)["parameters"]
        available = dict(loaded[0].base.named_parameters())
        names = {_parameter_name(name, available) for name in parameters}
        if args.native_scope:
            if prepared is None or incumbent_tasks:
                raise ValueError("Use the prepared corpus and the selected native scope's own task assignments")
            scope, scoped_parameters = load_native_scope(
                args.native_scope, args.bundle_manifest_sha256, parent_sha256, prepared[0], protection_ids)
            trained_tasks = scope["trained_tasks"]
            incumbent_tasks = sorted(set(FOCUS) - set(trained_tasks))
            mapped = {_parameter_name(name, available): value for name, value in scoped_parameters.items()}
            trained_model = clone_with_shared_weights(loaded[0].base, names | mapped.keys())
            install_initial_parameters(trained_model, mapped)
        if incumbent_tasks:
            reserve = clone_with_shared_weights(loaded[0].base, names)
    identity, payload = apply_candidate(loaded, path, parent_sha256)
    if args.head is not None:
        if prepared is None:
            raise ValueError("Head evaluation requires a prepared development set")
        identity["head"] = attach_head(loaded, args.head, identity["checkpoint_sha256"], tokenizer_sha256,
                                       prepared[0], args.bundle_manifest_sha256, reserve=reserve,
                                       incumbent_tasks=incumbent_tasks, trained_model=trained_model,
                                       trained_tasks=trained_tasks)
        if scope is not None:
            identity["head"]["native_scope"] = scope
    return loaded, identity, payload


@torch.inference_mode()
def evaluate_quality(model, dataset, device: str, batch_size: int) -> dict[str, Any]:
    model.eval()
    quality = QualityReport()
    totals: dict[str, float] = defaultdict(float)
    count = hard = correct = 0
    by_task: dict[str, dict[str, int]] = {}
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batch = {key: value.to(device) for key, value in collate(rows, model.cfg.pad_token_id).items()}
        logits = model(**{key: batch[key] for key in INPUTS}).float().cpu().tolist()
        for row, values in zip(rows, logits):
            quality.add(row, values)
            result = metrics(softmax(values[:len(row["target_probs"])]), row["target_probs"], row["values"])
            count += 1
            totals["nll"] += result["nll"]
            totals["brier_to_target"] += result["brier_to_target"]
            if "correct" in result:
                hard += 1; correct += result["correct"]
                task = by_task.setdefault(str(row.get("task", row["type"])), {"correct": 0, "count": 0})
                task["correct"] += result["correct"]; task["count"] += 1
    if not count or not by_task:
        raise ValueError("Evaluation requires nonempty hard-label tasks")
    macro = sum(cell["correct"] / cell["count"] for cell in by_task.values()) / len(by_task)
    return {"count": count, "accuracy": correct / hard, "nll": totals["nll"] / count,
            "brier_to_target": totals["brier_to_target"] / count, "macro_task_accuracy": macro,
            "macro_task_error": 1 - macro, "task_quality": quality.summary()}


def _baseline(report_path: Path, parent_sha256: str, fingerprint: str, ids_sha256: str) -> dict[str, Any]:
    report = read_json(report_path)
    baseline = report.get("protection_baseline_raw")
    population = report.get("protected_population", {})
    expected = (parent_sha256, fingerprint, ids_sha256, PROTECTION_LIMIT)
    actual = (report.get("resident_base", {}).get("sha256"), population.get("cache_fingerprint"),
              population.get("protection_ids_sha256"), population.get("count"))
    if actual != expected or not report.get("usable_for_candidate_comparison") or not isinstance(baseline, dict):
        raise ValueError("Incumbent report does not match the resident protected population")
    if report.get("protection_baseline_sha256") != canonical_sha256(baseline):
        raise ValueError("Incumbent metric digest mismatch")
    return baseline


def _korean_reference(path: Path, fingerprint: str, ids_sha256: str) -> dict[str, Any]:
    report = read_json(path)
    population = report.get("protected_population", {})
    if population.get("cache_fingerprint") != fingerprint or population.get("protection_ids_sha256") != ids_sha256:
        raise ValueError("Korean reference uses a different protected population")
    value = report.get("protection", {}).get("candidate", report.get("candidate"))
    if not isinstance(value, dict):
        raise ValueError("Korean reference has no protected repair candidate metrics")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--confirmation-lock", type=Path, required=True)
    parser.add_argument("--incumbent-report", type=Path, required=True)
    parser.add_argument("--korean-reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--prepared", type=Path, help="Digest-locked prepared data used by the native trainer")
    parser.add_argument("--head", type=Path, help="An optional fitted English-only head for a single checkpoint")
    parser.add_argument("--incumbent-task", action="append", default=[], choices=("topic", "spam", "phishing"),
                        help="Use the original native weights on this head's train-derived request signature")
    parser.add_argument("--native-scope", type=Path,
                        help="Validation-only selection of separately trained English task weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmation-test", action="store_true",
                        help="Evaluate the frozen winner on cache/test after selection")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.head is not None and (len(args.candidate) != 1 or args.prepared is None):
        raise ValueError("An optional head must identify one candidate and a prepared development split")
    if (args.incumbent_task or args.native_scope) and args.head is None:
        raise ValueError("Scoped weights require the head's train-derived routes")
    verify_bundle_manifest(args.bundle, args.bundle_manifest_sha256)
    predict = load_bundle_predict(args.bundle)
    resident = resident_checkpoint(args.bundle)
    parent_sha256 = file_sha256(resident)
    dataset, protected, lock, ids_sha256 = protected_population(args.cache, args.confirmation_lock)
    if lock["parent"] != parent_sha256:
        raise ValueError("Confirmation lock does not belong to the sealed resident model")
    incumbent = _baseline(args.incumbent_report, parent_sha256, dataset.manifest["fingerprint"], ids_sha256)
    korean = _korean_reference(args.korean_reference, dataset.manifest["fingerprint"], ids_sha256)
    dev = [] if args.prepared is None else torch.load(args.prepared, map_location="cpu", weights_only=True)["dev"]
    prepared = None if args.prepared is None else (file_sha256(args.prepared), len(dev))
    tokenizer_sha256 = file_sha256(resident.parent / "tokenizer.json")
    records: list[dict[str, Any]] = []
    for path in args.candidate:
        loaded, identity, payload = load_trial(predict, args, path, parent_sha256, tokenizer_sha256,
                                               prepared, ids_sha256)
        if args.head is not None:
            if prepared is None:
                raise ValueError("Head development evaluation requires the prepared corpus")
            head_dev = evaluate_quality(loaded[0], dev, args.device, args.batch_size)
            accepted_dev = {"split": "dev", "source_sha256": prepared[0], "count": head_dev["count"],
                            "accuracy": head_dev["accuracy"], "nll": head_dev["nll"],
                            "brier": head_dev["brier_to_target"],
                            "macro_task_accuracy": head_dev.get("macro_task_accuracy")}
        else:
            accepted_dev = _dev_metric(payload, prepared)
        print(json.dumps({"stage": "protected_validation", "candidate": str(path)}), flush=True)
        report = evaluate_quality(loaded[0], protected, args.device, args.batch_size)
        records.append({**identity, "independent_dev_metric": accepted_dev,
                        "protected": compact_quality(report),
                        "gate": retention_gate(incumbent, korean, report)})
    result: dict[str, Any] = {
        "policy": {"protected_limit": PROTECTION_LIMIT, "protected_seed": PROTECTION_SEED,
                   "zero_gate_relaxation": True,
                   "selection": "protected validation plus checkpoint-supplied digest-locked independent dev",
                   "confirmation_test_used_for_selection": False},
        "bundle_manifest_sha256": args.bundle_manifest_sha256,
        "resident_sha256": parent_sha256,
        "protected_population": {"cache_fingerprint": dataset.manifest["fingerprint"],
                                 "protection_ids_sha256": ids_sha256, "count": len(protected)},
        "candidates": records,
        "deployment_eligible": False,
    }
    try:
        winner = select_candidate(records)
    except ValueError:
        result.update(winner=None, confirmation_test=None, confirmation_test_pending=False)
        write_report(args.output, result)
        dataset.close()
        print(json.dumps({"stage": "complete_no_candidate_passed", "winner": None,
                          "confirmation_test": None, "output": str(args.output)}), flush=True)
        return
    result["winner"] = {key: winner[key] for key in ("path", "checkpoint_sha256", "step", "settings",
                                                        "independent_dev_metric", "protected", "gate")}
    if "head" in winner:
        result["winner"]["head"] = winner["head"]
    result["confirmation_test"] = None
    result["confirmation_test_pending"] = args.confirmation_test
    write_report(args.output, result)
    if args.confirmation_test:
        test = CacheDataset(args.cache, "test"); test.verify()
        parent_loaded = predict.load(args.bundle, args.device)
        winner_loaded, identity, _ = load_trial(
            predict, args, Path(winner["path"]), parent_sha256, tokenizer_sha256, prepared, ids_sha256)
        if identity["checkpoint_sha256"] != winner["checkpoint_sha256"] or identity.get("head") != winner.get("head"):
            raise ValueError("The frozen model or head changed before confirmation")
        parent_test = evaluate_quality(parent_loaded[0], test, args.device, args.batch_size)
        winner_test = evaluate_quality(winner_loaded[0], test, args.device, args.batch_size)
        test_gate = _compare_cells(_quality(winner_test), _quality(parent_test),
                                   [key for key in _quality(parent_test)["cells"] if key.startswith(
                                       ("language:en", "language:ko", "task:", "slice:en:", "slice:ko:"))],
                                   "isolated_test")
        result["confirmation_test"] = {"parent": compact_quality(parent_test),
                                       "winner": compact_quality(winner_test), "gate": test_gate,
                                       "used_for_selection": False}
        result["confirmation_test_pending"] = False
        confirmation_code = confirmation_exit_code(result, test_gate)
        test.close()
        write_report(args.output, result)
    dataset.close()
    if args.confirmation_test and confirmation_code:
        print(json.dumps({"stage": "confirmation_test_failed", "winner": winner["checkpoint_sha256"],
                          "deployment_eligible": False, "output": str(args.output)}), flush=True)
        raise SystemExit(confirmation_code)
    print(json.dumps({"stage": "complete", "winner": winner["checkpoint_sha256"],
                      "confirmation_test": args.confirmation_test,
                      "deployment_eligible": result["deployment_eligible"],
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
