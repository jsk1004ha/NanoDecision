"""Serve one native continuation using the same loader and scorer as its audit."""

import argparse
import json
from pathlib import Path

import torch

from check_english_retention import (
    canonical_sha256,
    file_sha256,
    load_bundle_predict,
    load_trial,
    resident_checkpoint,
    verify_bundle_manifest,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "candidate", "input"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--deployment-report", type=Path,
                        help="Completed retention audit with deployment_eligible=true")
    parser.add_argument("--preview", action="store_true",
                        help="Explicitly exercise an unconfirmed validation winner without serving it")
    parser.add_argument("--head", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--incumbent-task", action="append", default=[], choices=("topic", "spam", "phishing"))
    parser.add_argument("--native-scope", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if (args.incumbent_task or args.native_scope) and not args.head:
        parser.error("Scoped weights require --head")
    if args.head and not args.prepared:
        parser.error("--head requires the original --prepared artifact")
    if not args.preview and args.deployment_report is None:
        parser.error("default serving requires --deployment-report; use --preview only for diagnostics")
    verify_bundle_manifest(args.bundle, args.bundle_manifest_sha256)
    torch.set_num_threads(4)
    resident = resident_checkpoint(args.bundle)
    predict = load_bundle_predict(args.bundle)
    prepared = (file_sha256(args.prepared), 0) if args.prepared else None
    loaded, identity, _ = load_trial(
        predict, args, args.candidate, file_sha256(resident),
        file_sha256(resident.parent / "tokenizer.json"), prepared)
    if args.deployment_report is not None:
        deployment = json.loads(args.deployment_report.read_bytes())
        winner = deployment.get("winner") if isinstance(deployment, dict) else None
        if not args.preview and (not deployment.get("deployment_eligible") or not isinstance(winner, dict)):
            raise ValueError("Deployment report has not passed the independent confirmation test")
        if isinstance(winner, dict):
            if winner.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
                raise ValueError("Deployment report belongs to a different continuation checkpoint")
            if winner.get("head") != identity.get("head"):
                raise ValueError("Deployment report belongs to different fitted head or routing weights")
    request = json.loads(args.input.read_text(encoding="utf-8"))
    answer = predict.decide(loaded, request, args.device)
    head = identity.get("head")
    answer["model_sha256"] = canonical_sha256({
        "source_bundle": args.bundle_manifest_sha256,
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "head_id": None if head is None else head["id"],
        "routing": head,
    })
    answer["preview"] = args.preview
    print(json.dumps(answer, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
