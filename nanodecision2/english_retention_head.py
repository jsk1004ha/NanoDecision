"""Train-only affine score head for the three standardized English tasks.

The deployed head consumes the logits and encoded inputs already produced by
``DecisionModel``.  It never invokes an encoder.  Exact encoded question and
candidate-description signatures are the routing boundary; unknown or
ambiguous requests are returned unchanged.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import collate
from .english_retention import install_initial_parameters
from .probability import check_distribution
from .runtime import sha256
from .training import INPUTS, read_model


FOCUS = ("phishing", "spam", "topic")
FORMAT = "nanodecision2.english-retention-head.v1"
CONFIGS = (
    {"name": "identity", "steps": 0, "lr": 0.0, "bound": 0.0, "l2": 0.0},
    {"name": "very_conservative", "steps": 120, "lr": 0.015, "bound": 0.08, "l2": 4.0},
    {"name": "conservative", "steps": 180, "lr": 0.012, "bound": 0.15, "l2": 2.0},
    {"name": "moderate", "steps": 220, "lr": 0.010, "bound": 0.25, "l2": 1.0},
)


def _token_signature(ids, mask):
    """Stable signature of one unpadded encoded question/candidate pair."""
    if ids.ndim != 1 or mask.shape != ids.shape or mask.dtype != torch.bool:
        raise ValueError("Pair ids and mask must be aligned one-dimensional tensors")
    valid = ids[mask]
    if not valid.numel() or not torch.is_floating_point(ids) and ids.dtype == torch.bool:
        raise ValueError("Encoded pairs require nonempty integer token IDs")
    if torch.is_floating_point(ids) or ids.is_complex():
        raise ValueError("Encoded pairs require integer token IDs")
    payload = b"".join(int(value).to_bytes(8, "little", signed=True) for value in valid.cpu().tolist())
    return hashlib.sha256(payload).hexdigest()


def pair_signatures(inputs, row):
    required = ("pair_ids", "pair_mask", "option_mask")
    if not isinstance(inputs, dict) or any(name not in inputs for name in required):
        return None
    ids, mask, options = (inputs[name] for name in required)
    if (not all(isinstance(value, torch.Tensor) for value in (ids, mask, options))
            or ids.ndim != 3 or mask.shape != ids.shape or options.shape != ids.shape[:2]
            or mask.dtype != torch.bool or options.dtype != torch.bool or not 0 <= row < ids.shape[0]):
        return None
    indices = options[row].nonzero(as_tuple=False).flatten().tolist()
    if len(indices) < 2:
        return None
    try:
        result = tuple(_token_signature(ids[row, index], mask[row, index]) for index in indices)
    except (OverflowError, ValueError):
        return None
    return None if len(set(result)) != len(result) else result


def encoded_cpu_inputs(inputs):
    """Copy each small routing tensor once, avoiding per-option synchronization."""
    if not isinstance(inputs, dict):
        return {}
    return {key: value.cpu() for key in ("pair_ids", "pair_mask", "option_mask")
            if isinstance(value := inputs.get(key), torch.Tensor)}


def _identity_payload(payload):
    body = {key: value for key, value in payload.items() if key != "calibrator_id"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


class EnglishRetentionHead:
    """Validated, fail-closed runtime affine transform."""

    def __init__(self, payload, parent_sha256=None, tokenizer_sha256=None):
        if not isinstance(payload, dict) or payload.get("format") != FORMAT:
            raise ValueError("Unknown English retention head format")
        for expected, actual, name in (
            (parent_sha256, payload.get("parent_sha256"), "parent"),
            (tokenizer_sha256, payload.get("tokenizer_sha256"), "tokenizer"),
        ):
            if expected is not None and expected != actual:
                raise ValueError(f"English retention head {name} identity mismatch")
        if payload.get("calibrator_id") != _identity_payload(payload):
            raise ValueError("English retention head identity is invalid")
        self.calibrator_id = payload["calibrator_id"]
        self.routes = {}
        seen = {}
        for task, route in payload.get("routes", {}).items():
            if task not in FOCUS or not isinstance(route, dict):
                raise ValueError("Invalid English retention route")
            signature = tuple(route.get("signature", ()))
            affine = route.get("affine", {})
            if len(signature) < 2 or len(set(signature)) != len(signature) or set(signature) != set(affine):
                raise ValueError("A route needs unique affine parameters for its exact signature")
            route_key = frozenset(signature)
            if route_key in seen:
                raise ValueError(f"Ambiguous encoded signature for {seen[route_key]} and {task}")
            values = {}
            for key, pair in affine.items():
                if (not isinstance(key, str) or not isinstance(pair, (list, tuple)) or len(pair) != 2
                        or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in pair)
                        or not 0.5 <= pair[0] <= 2.0 or abs(pair[1]) > 2.0):
                    raise ValueError("Unsafe affine parameters")
                values[key] = (float(pair[0]), float(pair[1]))
            seen[route_key] = task
            self.routes[route_key] = (task, values)

    @classmethod
    def load(cls, path, **identities):
        return cls(torch.load(path, map_location="cpu", weights_only=True), **identities)

    def apply(self, logits, inputs):
        """Apply by exact pair signature; return the original tensor on no match."""
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
            raise ValueError("Logits must be a two-dimensional tensor")
        encoded = encoded_cpu_inputs(inputs)
        option_mask = encoded.get("option_mask")
        if not isinstance(option_mask, torch.Tensor) or option_mask.shape != logits.shape:
            return logits
        matched = []
        for row in range(logits.shape[0]):
            signatures = pair_signatures(encoded, row)
            route = self.routes.get(frozenset(signatures)) if signatures is not None else None
            matched.append((signatures, route))
        if not any(route is not None for _, route in matched):
            return logits
        result = logits.clone()
        for row, (signatures, route) in enumerate(matched):
            if route is None:
                continue
            _, affine = route
            valid = option_mask[row].nonzero(as_tuple=False).flatten().tolist()
            if len(valid) != len(signatures):
                continue
            for index, signature in zip(valid, signatures, strict=True):
                scale, bias = affine[signature]
                result[row, index] = logits[row, index] * scale + bias
        return result

    def match(self, inputs):
        """Return the matched task per batch row, or ``None`` on any mismatch."""
        encoded = encoded_cpu_inputs(inputs)
        ids = encoded.get("pair_ids")
        if not isinstance(ids, torch.Tensor) or ids.ndim != 3:
            return ()
        result = []
        for row in range(ids.shape[0]):
            signatures = pair_signatures(encoded, row)
            route = self.routes.get(frozenset(signatures)) if signatures is not None else None
            result.append(route[0] if route is not None else None)
        return tuple(result)

    __call__ = apply


def apply_backends(logits, inputs, backends):
    """Compose already-loaded score backends without invoking the model."""
    result = logits
    for backend in backends:
        result = backend.apply(result, inputs)
    return result


def _row_route(row):
    result = []
    for values in row["pair_ids"]:
        ids = torch.tensor(values, dtype=torch.long)
        result.append(_token_signature(ids, torch.ones_like(ids, dtype=torch.bool)))
    return tuple(result)


def _example_signature(row):
    payload = {"state_ids": row["state_ids"], "pair_ids": row["pair_ids"]}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _bank_routes(train, dev):
    routes = {}
    claimed = {}
    for task in FOCUS:
        signatures = {_row_route(row) for row in train if row.get("task") == task}
        if len(signatures) != 1:
            raise ValueError(f"Task {task} has no single canonical encoded request signature")
        signature = next(iter(signatures)); key = frozenset(signature)
        if len(signature) < 2 or len(key) != len(signature):
            raise ValueError(f"Task {task} has ambiguous candidate signatures")
        if key in claimed:
            raise ValueError(f"Tasks {claimed[key]} and {task} share an ambiguous signature")
        claimed[key] = task; routes[task] = signature
        if any(frozenset(_row_route(row)) != key for row in dev if row.get("task") == task):
            raise ValueError(f"Dev task {task} does not use its train-derived canonical request")
    train_ids = {row["sample_id"] for row in train if "sample_id" in row}
    dev_ids = {row["sample_id"] for row in dev if "sample_id" in row}
    if train_ids & dev_ids:
        raise ValueError("Train/dev sample replay is forbidden")
    return routes


def fit_bank(train, dev, *, parent_sha256, tokenizer_sha256, source_sha256=None,
             brier_weight=0.8, incumbent_temperature=False, bundle_manifest_sha256=None):
    """Fit from sealed one-pass logits; neither split may contain test records.

    Each record contains ``pair_ids``, ``target_probs``, ``task`` and ``logits``.
    Optional stable ``sample_id`` values are checked for train/dev replay.
    """
    if not isinstance(train, list) or not isinstance(dev, list) or not train or not dev:
        raise ValueError("Fit bank needs nonempty train and dev lists")
    if not all(isinstance(value, str) and len(value) == 64 for value in (parent_sha256, tokenizer_sha256)):
        raise ValueError("Fit bank requires SHA-256 model and tokenizer identities")
    for split, rows in (("train", train), ("dev", dev)):
        for row in rows:
            if row.get("split", split) not in {split, "validation" if split == "dev" else split}:
                raise ValueError("Fit bank may use only explicit train/dev records")
            if row.get("task") not in FOCUS or row.get("language", "en") != "en":
                raise ValueError("Fit bank is limited to the three English tasks")
            count = len(row.get("pair_ids", ()))
            if count < 2 or len(row.get("target_probs", ())) != count or len(row.get("logits", ())) != count:
                raise ValueError("Fit bank record fields are misaligned")
            check_distribution([float(value) for value in row["target_probs"]])
            values = [float(value) for value in row["logits"]]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Fit bank logits must be finite")
    routes = _bank_routes(train, dev)
    output = {}
    for task in FOCUS:
        train_rows = [row for row in train if row["task"] == task]
        dev_rows = [row for row in dev if row["task"] == task]
        if not train_rows or not dev_rows:
            raise ValueError(f"Task {task} needs train and dev records")
        train_logits = [torch.tensor(row["logits"], dtype=torch.float) for row in train_rows]
        dev_logits = [torch.tensor(row["logits"], dtype=torch.float) for row in dev_rows]
        if incumbent_temperature:
            output[task] = fit_temperature(task, routes[task], train_rows, train_logits,
                                           dev_rows, dev_logits, brier_weight)
        else:
            output[task] = fit_task(task, routes[task], train_rows, train_logits,
                                    dev_rows, dev_logits, brier_weight)
    payload = {"format": FORMAT, "parent_sha256": parent_sha256, "tokenizer_sha256": tokenizer_sha256,
               "source_sha256": source_sha256,
               "selection": "train-fitted predetermined affine candidates; dev correct count may not decrease; test untouched",
               "routes": output}
    if incumbent_temperature:
        if not isinstance(bundle_manifest_sha256, str) or len(bundle_manifest_sha256) != 64:
            raise ValueError("Incumbent temperature fitting needs the sealed source bundle")
        payload.update(prediction_source="incumbent", bundle_manifest_sha256=bundle_manifest_sha256,
                       selection="train-fitted temperatures checked on independent dev; fixed topic ranking")
    payload["calibrator_id"] = _identity_payload(payload)
    return payload


def canonical_routes(train, dev):
    """Derive one exact standardized request signature per task, train only."""
    routes = {}
    claimed = {}
    for task in FOCUS:
        signatures = {_row_route(row) for row in train if row.get("language") == "en" and row.get("task") == task}
        if len(signatures) != 1:
            raise ValueError(f"Task {task} has no single canonical encoded request signature")
        signature = next(iter(signatures))
        if len(set(signature)) != len(signature):
            raise ValueError(f"Task {task} has ambiguous candidate signatures")
        key = frozenset(signature)
        if key in claimed:
            raise ValueError(f"Tasks {claimed[key]} and {task} share an ambiguous signature")
        claimed[key] = task
        routes[task] = signature
        for row in dev:
            if row.get("language") == "en" and row.get("task") == task and frozenset(_row_route(row)) != key:
                raise ValueError(f"Dev task {task} does not use its train-derived canonical request")
    train_examples = {_example_signature(row) for row in train}
    if train_examples & {_example_signature(row) for row in dev}:
        raise ValueError("Train/dev encoded example replay is forbidden")
    return routes


@torch.inference_mode()
def collect_logits(model, rows, device, batch_size):
    model.eval()
    output = []
    for start in range(0, len(rows), batch_size):
        part = rows[start:start + batch_size]
        batch = {key: value.to(device) for key, value in collate(part, model.cfg.pad_token_id).items()}
        logits = model(**{key: batch[key] for key in INPUTS}).float().cpu()
        for row, values in zip(part, logits, strict=True):
            count = len(row["pair_ids"])
            output.append(values[:count].clone())
    return output


@torch.no_grad()
def _score(logits, targets):
    nll = brier = 0.0
    correct = 0
    for values, target in zip(logits, targets, strict=True):
        target = torch.tensor(target, dtype=torch.float)
        logp = F.log_softmax(values.float(), dim=-1)
        probability = logp.exp()
        nll += float(-(target * logp).sum())
        brier += float((probability - target).square().sum())
        correct += int(int(values.argmax()) == int(target.argmax()))
    count = len(logits)
    return {"count": count, "correct": correct, "nll": nll / count, "brier": brier / count}


def _correct_vector(logits, targets):
    return tuple(int(values.argmax()) == max(range(len(target)), key=target.__getitem__)
                 for values, target in zip(logits, targets, strict=True))


def fit_temperature(task, route, train_rows, train_logits, dev_rows, dev_logits, brier_weight):
    """Fit calibration without changing decision rankings."""
    train_targets = [row["target_probs"] for row in train_rows]
    dev_targets = [row["target_probs"] for row in dev_rows]
    baseline = _score(dev_logits, dev_targets)
    scales = (1.0,) if task == "topic" else (1.0, .80, .90, 1.05, 1.1, 1.2, 1.35, 1.6, 2.0)
    scored = []
    for scale in scales:
        dev_score = _score([score * scale for score in dev_logits], dev_targets)
        if (dev_score["correct"] < baseline["correct"] or dev_score["nll"] > baseline["nll"]
                or dev_score["brier"] > baseline["brier"]):
            continue
        train_score = _score([score * scale for score in train_logits], train_targets)
        scored.append((train_score["nll"] + brier_weight * train_score["brier"], scale, dev_score))
    _, best, dev_score = min(scored)
    return {"signature": list(route), "affine": {key: [best, 0.] for key in route},
            "selected": "train_fitted_temperature", "baseline_dev": baseline, "selected_dev": dev_score, "task": task}


def _transform(rows, logits, route, raw_scale, raw_bias, bound):
    lookup = {signature: index for index, signature in enumerate(route)}
    scale = torch.exp(bound * torch.tanh(raw_scale))
    bias = bound * torch.tanh(raw_bias)
    result = []
    for row, values in zip(rows, logits, strict=True):
        indices = torch.tensor([lookup[key] for key in _row_route(row)])
        result.append(values * scale[indices] + bias[indices])
    return result


def fit_task(task, route, train_rows, train_logits, dev_rows, dev_logits, brier_weight=0.8):
    lookup = {signature: index for index, signature in enumerate(route)}
    indices = torch.tensor([[lookup[key] for key in _row_route(row)] for row in train_rows])
    train_values = torch.stack(train_logits)
    targets = torch.tensor([row["target_probs"] for row in train_rows], dtype=torch.float)
    dev_targets = [row["target_probs"] for row in dev_rows]
    baseline = _score(dev_logits, dev_targets)
    baseline_correct = _correct_vector(dev_logits, dev_targets)
    candidates = []
    for config in CONFIGS:
        raw_scale = torch.zeros(len(route), requires_grad=True)
        raw_bias = torch.zeros(len(route), requires_grad=True)
        if config["steps"]:
            optimizer = torch.optim.Adam((raw_scale, raw_bias), lr=config["lr"])
            for _ in range(config["steps"]):
                optimizer.zero_grad(set_to_none=True)
                scale = torch.exp(config["bound"] * torch.tanh(raw_scale))
                bias = config["bound"] * torch.tanh(raw_bias)
                revised = train_values * scale[indices] + bias[indices]
                logp = F.log_softmax(revised, dim=-1)
                nll = -(targets * logp).sum(-1)
                brier = (logp.exp() - targets).square().sum(-1)
                loss = (nll + brier_weight * brier).mean() + config["l2"] * (
                    raw_scale.square().mean() + raw_bias.square().mean())
                loss.backward()
                optimizer.step()
        revised = _transform(dev_rows, dev_logits, route, raw_scale, raw_bias, config["bound"])
        score = _score(revised, dev_targets)
        correct = _correct_vector(revised, dev_targets)
        if score["correct"] >= baseline["correct"] and all(not before or after for before, after in zip(baseline_correct, correct, strict=True)):
            scale = torch.exp(config["bound"] * torch.tanh(raw_scale)).detach().tolist()
            bias = (config["bound"] * torch.tanh(raw_bias)).detach().tolist()
            candidates.append((score["nll"], score["brier"], config["name"], scale, bias, score))
    selected = min(candidates)
    affine = {key: [selected[3][index], selected[4][index]] for index, key in enumerate(route)}
    return {"signature": list(route), "affine": affine, "selected": selected[2],
            "baseline_dev": baseline, "selected_dev": selected[5], "task": task}


def train_head(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    prepared = torch.load(args.prepared, map_location="cpu", weights_only=True)
    if not isinstance(prepared, dict) or not isinstance(prepared.get("train"), list) or not isinstance(prepared.get("dev"), list):
        raise ValueError("Prepared artifact needs train and dev encoded rows")
    train, dev = prepared["train"], prepared["dev"]
    routes = canonical_routes(train, dev)
    model = read_model(args.parent)
    if args.initial:
        initial = torch.load(args.initial, map_location="cpu", weights_only=True)
        parent_digest = sha256(args.parent / "model.safetensors")
        if initial.get("parent_sha256") != parent_digest:
            raise ValueError("Initial checkpoint belongs to another parent model")
        install_initial_parameters(model, initial["parameters"])
    model.to(args.device)
    focus_train = [row for row in train if row.get("language") == "en" and row.get("task") in FOCUS]
    focus_dev = [row for row in dev if row.get("language") == "en" and row.get("task") in FOCUS]
    train_logits = collect_logits(model, focus_train, args.device, args.batch_size)
    dev_logits = collect_logits(model, focus_dev, args.device, args.batch_size)
    output = {}
    for task in FOCUS:
        train_indices = [i for i, row in enumerate(focus_train) if row["task"] == task]
        dev_indices = [i for i, row in enumerate(focus_dev) if row["task"] == task]
        if not train_indices or not dev_indices:
            raise ValueError(f"Task {task} needs train and dev rows")
        output[task] = fit_task(task, routes[task], [focus_train[i] for i in train_indices],
                                [train_logits[i] for i in train_indices], [focus_dev[i] for i in dev_indices],
                                [dev_logits[i] for i in dev_indices], args.brier_weight)
    payload = {
        "format": FORMAT,
        "parent_sha256": sha256(args.parent / "model.safetensors"),
        "tokenizer_sha256": sha256(args.parent / "tokenizer.json"),
        "prepared_sha256": sha256(args.prepared),
        "initial_sha256": sha256(args.initial) if args.initial else None,
        "selection": "train-fitted predetermined affine candidates; dev correct count may not decrease; test untouched",
        "routes": output,
    }
    payload["calibrator_id"] = _identity_payload(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(json.dumps({"out": str(args.out), "calibrator_id": payload["calibrator_id"],
                      "selected": {task: route["selected"] for task, route in output.items()}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--parent-sha256")
    parser.add_argument("--tokenizer-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--brier-weight", type=float, default=0.8)
    args = parser.parse_args()
    if args.batch_size < 1 or not math.isfinite(args.brier_weight) or args.brier_weight < 0:
        raise ValueError("Invalid fit settings")
    if args.bank:
        if args.parent or args.prepared or args.initial or not args.parent_sha256 or not args.tokenizer_sha256:
            raise ValueError("Bank mode uses --bank, both identity digests, and --out only")
        bank = torch.load(args.bank, map_location="cpu", weights_only=True)
        payload = fit_bank(bank.get("train"), bank.get("dev"), parent_sha256=args.parent_sha256,
                           tokenizer_sha256=args.tokenizer_sha256, source_sha256=sha256(args.bank),
                           brier_weight=args.brier_weight)
        args.out.parent.mkdir(parents=True, exist_ok=True); torch.save(payload, args.out)
        print(json.dumps({"out": str(args.out), "calibrator_id": payload["calibrator_id"],
                          "selected": {task: route["selected"] for task, route in payload["routes"].items()}}))
    else:
        if not args.parent or not args.prepared:
            raise ValueError("Capture mode requires --parent and --prepared")
        train_head(args)


if __name__ == "__main__":
    main()
