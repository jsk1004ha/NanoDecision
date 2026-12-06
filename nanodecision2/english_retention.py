"""Continue a native decision model with English supervision and bilingual replay."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .data import CacheDataset, collate
from .losses import proper_loss
from .runtime import sha256
from .training import INPUTS, atomic_save, read_model, validate


FOCUS = ("phishing", "spam", "topic")


def install_initial_parameters(model, initial):
    parameters = dict(model.named_parameters())
    if not initial or not initial.keys() <= parameters.keys():
        raise ValueError("Unknown continuation parameters")
    with torch.no_grad():
        for name, value in initial.items():
            parameter = parameters[name]
            if (value.shape != parameter.shape or not torch.is_floating_point(value)
                    or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid continuation parameter {name}")
            parameter.copy_(value)


def project_descent(target, references):
    """Remove negative directional agreement with each replay gradient."""
    projected = [gradient.clone() for gradient in target]
    # A later correction may intersect a previous half-space. Two sweeps limit
    # that conflict in practice while retaining the original supervised update.
    for _ in range(2):
        for reference in references:
            dot = sum((a * b).sum() for a, b in zip(projected, reference, strict=True))
            norm = sum((b * b).sum() for b in reference)
            ratio = (dot / norm.clamp_min(1e-24)).clamp_max(0)
            for gradient, anchor in zip(projected, reference, strict=True):
                gradient.sub_(ratio * anchor)
    return projected


def sampled_targets(rows, rng):
    cells = defaultdict(list)
    for row in rows:
        if row["language"] != "en" or row["task"] not in FOCUS:
            raise ValueError("Continuation targets must be the three English focus tasks")
        cells[row["task"]].append(row)
    if tuple(sorted(cells)) != FOCUS:
        raise ValueError("All three English target tasks are required")
    pools = {}
    while True:
        for task in FOCUS:
            if not pools.get(task):
                pools[task] = rng.sample(cells[task], len(cells[task]))
            yield pools[task].pop()


@torch.inference_mode()
def prioritize_difficult_rows(model, rows, fraction, device):
    """Rank original training examples by the frozen seed's supervised loss."""
    if fraction == 1.0:
        return rows
    ranked = defaultdict(list)
    for start in range(0, len(rows), 24):
        part = rows[start:start + 24]
        batch = {key: tensor.to(device) for key, tensor in collate(part, model.cfg.pad_token_id).items()}
        logits = model(**{key: batch[key] for key in INPUTS})
        _, detail = proper_loss(logits, batch["target"], batch["option_mask"],
                                batch["values"], batch["ordinal_mask"])
        for index, score in enumerate(detail["nll"].tolist(), start):
            ranked[rows[index]["task"]].append((score, index))
    chosen = []
    for task in FOCUS:
        entries = ranked[task]
        if not entries:
            raise ValueError(f"No original training samples for {task}")
        take = max(1, math.ceil(len(entries) * fraction))
        chosen.extend(rows[index] for _, index in sorted(entries, key=lambda item: (-item[0], item[1]))[:take])
    return chosen


def replay_cells(replay):
    result = {}
    for language in ("en", "ko"):
        cells = [indices for (lang, task), indices in sorted(replay.items())
                 if lang == language and not (lang == "en" and task in FOCUS) and indices]
        if not cells:
            raise ValueError(f"No non-target training replay for {language}")
        result[language] = cells
    return result


def sample_replay(cells, cache, rng, count):
    weights = [math.sqrt(len(cell)) for cell in cells]
    return [cache[rng.choice(cell)] for cell in rng.choices(cells, weights, k=count)]


def masked_kl(student, teacher, valid, temperature=2.0):
    student_log = F.log_softmax(student.float().masked_fill(~valid, -1e4) / temperature, dim=-1)
    teacher_log = F.log_softmax(teacher.float().masked_fill(~valid, -1e4) / temperature, dim=-1)
    return (teacher_log.exp() * (teacher_log - student_log)).sum(-1) * temperature ** 2


def loss(model, rows, args, teacher=None):
    batch = {name: tensor.to(args.device) for name, tensor in
             collate(rows, model.cfg.pad_token_id, shuffle=True).items()}
    inputs = {key: batch[key] for key in INPUTS}
    with torch.autocast("cuda", enabled=args.bf16, dtype=torch.bfloat16):
        logits = model(**inputs)
        supervised, parts = proper_loss(
            logits, batch["target"], batch["option_mask"], batch["values"], batch["ordinal_mask"],
            brier_weight=args.brier_weight,
        )
        if teacher is not None:
            with torch.no_grad():
                reference = teacher(**inputs)
            supervised = supervised + args.kl * masked_kl(logits, reference, batch["option_mask"])
    return supervised.mean(), parts["nll"].mean().detach()


def train(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if args.bf16 and args.device != "cuda":
        raise ValueError("This trainer uses BF16 only on CUDA")
    if min(args.steps, args.batch_size, args.eval_every, args.layers, args.accumulation) < 1:
        raise ValueError("Training dimensions must be positive")
    if args.batch_size % len(FOCUS):
        raise ValueError("Batch size must divide evenly among three English tasks")
    if not 0 < args.hard_fraction <= 1:
        raise ValueError("Hard-example fraction must be between zero and one")
    if not all(math.isfinite(value) and value > 0 for value in (
        args.encoder_lr, args.head_lr, args.kl, args.brier_weight, args.replay_weight,
    )):
        raise ValueError("Invalid continuation rates or weights")
    torch.set_num_threads(4)
    rng = random.Random(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    reference_digest = sha256(args.seed_checkpoint)
    initial = torch.load(args.seed_checkpoint, map_location="cpu", weights_only=True)
    parent_digest = sha256(args.parent / "model.safetensors")
    if initial["parent_sha256"] != parent_digest:
        raise ValueError("Continuation checkpoint does not identify the base model")
    prepared = torch.load(args.prepared, map_location="cpu", weights_only=True)
    replay = replay_cells(prepared["replay"])
    cache = CacheDataset(args.cache, "train")
    try:
        if cache.manifest["fingerprint"] != prepared["cache_fingerprint"]:
            raise ValueError("Replay indices belong to a different cache")
        cache.verify()
        student = read_model(args.parent)
        teacher = read_model(args.parent)
        for model in (student, teacher):
            install_initial_parameters(model, initial["parameters"])
            model.to(args.device).requires_grad_(False)
        teacher.eval()
        targets = prioritize_difficult_rows(teacher, prepared["train"], args.hard_fraction, args.device)
        focus = sampled_targets(targets, rng)
        if args.layers > len(student.encoder.layers):
            raise ValueError("Requested more trainable layers than the base model has")
        for layer in student.encoder.layers[-args.layers:]:
            layer.requires_grad_(True)
        student.encoder.final_norm.requires_grad_(True)
        student.head.requires_grad_(True)
        trainable = [(name, param) for name, param in student.named_parameters() if param.requires_grad]
        params = [param for _, param in trainable]
        groups = [
            {"params": [param for name, param in trainable if name.startswith("encoder.")], "lr": args.encoder_lr},
            {"params": [param for name, param in trainable if name.startswith("head.")], "lr": args.head_lr},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=0)
        args.out.mkdir(parents=True, exist_ok=False)
        settings = {
            **{name: getattr(args, name) for name in (
                "encoder_lr", "head_lr", "layers", "batch_size", "accumulation", "kl",
                "brier_weight", "replay_weight", "eval_every", "seed", "device", "bf16", "hard_fraction",
            )},
            "seed_checkpoint_sha256": reference_digest,
            "prepared_sha256": sha256(args.prepared),
            "cache_fingerprint": prepared["cache_fingerprint"],
            "focus_rows": len(targets),
        }
        begin = time.monotonic()
        with (args.out / "progress.jsonl").open("x", encoding="utf-8") as log:
            def record(value):
                line = json.dumps(value, allow_nan=False)
                print(line, flush=True)
                print(line, file=log, flush=True)

            base_dev = validate(student, prepared["dev"], args.device, args.batch_size)
            (args.out / "base-dev.json").write_text(json.dumps(base_dev, allow_nan=False), encoding="utf-8")
            record({"event": "baseline", "step": 0, "accuracy": base_dev["accuracy"], "nll": base_dev["nll"]})
            for step in range(1, args.steps + 1):
                student.eval()  # Avoid dropout noise in the replay comparison while keeping gradients enabled.
                optimizer.zero_grad(set_to_none=True)
                anchors = []
                nll = {}
                for name in ("target", "ko", "en"):
                    total = 0.0
                    for _ in range(args.accumulation):
                        if name == "target":
                            rows = [next(focus) for _ in range(args.batch_size)]
                            objective, raw_nll = loss(student, rows, args)
                        else:
                            rows = sample_replay(replay[name], cache, rng, args.batch_size)
                            objective, raw_nll = loss(student, rows, args, teacher)
                        (objective / args.accumulation).backward()
                        total += float(raw_nll) / args.accumulation
                    nll[name] = total
                    anchors.append([param.grad if param.grad is not None else torch.zeros_like(param)
                                    for param in params])
                    optimizer.zero_grad(set_to_none=True)
                target, ko_prior, en_prior = anchors
                revised = project_descent(target, (ko_prior, en_prior))
                for param, focus_grad, korean, english in zip(params, revised, ko_prior, en_prior, strict=True):
                    param.grad = focus_grad + args.replay_weight * (korean + english)
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                warmup = min(1, step / 12)
                for group, rate in zip(optimizer.param_groups, (args.encoder_lr, args.head_lr), strict=True):
                    group["lr"] = warmup * rate
                optimizer.step()
                if step == 1 or step % 8 == 0:
                    record({"event": "train", "step": step, "nll": nll, "elapsed_s": time.monotonic() - begin})
                if step % args.eval_every and step != args.steps:
                    continue
                scores = validate(student, prepared["dev"], args.device, args.batch_size)
                updates = {name: initial["parameters"][name] for name in initial["parameters"]}
                updates.update({name: param.detach().cpu().clone() for name, param in trainable})
                atomic_save({"parent_sha256": parent_digest, "step": step, "settings": settings,
                             "parameters": updates, "dev_metrics": scores}, args.out / f"candidate-{step:04d}.pt")
                record({"event": "checkpoint", "step": step, "dev_accuracy": scores["accuracy"],
                        "dev_nll": scores["nll"], "dev_brier": scores["brier_to_target"]})
    finally:
        cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "seed-checkpoint", "prepared", "cache", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--eval-every", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=9)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--encoder-lr", type=float, default=6e-7)
    parser.add_argument("--head-lr", type=float, default=9e-7)
    parser.add_argument("--kl", type=float, default=2.0)
    parser.add_argument("--brier-weight", type=float, default=.8)
    parser.add_argument("--replay-weight", type=float, default=.5)
    parser.add_argument("--hard-fraction", type=float, default=1.0,
                        help="Per-task share of original train rows ranked by frozen-seed NLL")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
