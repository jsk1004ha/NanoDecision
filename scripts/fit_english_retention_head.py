"""Fit the optional English-only head using the sealed continuation's actual logits."""

import argparse
from pathlib import Path

import torch

from check_english_retention import (
    apply_candidate,
    file_sha256,
    load_bundle_predict,
    resident_checkpoint,
    verify_bundle_manifest,
)
from nanodecision2.english_retention_head import _identity_payload, collect_logits, fit_bank
from nanodecision2.training import atomic_save
from retention_provenance import verify_prepared_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "prepared", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--data-audit", type=Path,
                        help="Generated data-audit.json (defaults beside --prepared)")
    parser.add_argument("--source-cache", type=Path,
                        help="Optional relocated source cache; recorded path is verified when accessible")
    parser.add_argument("--protected-cache", type=Path, action="append", default=[],
                        help="Relocated audited protected cache; repeat for every audited cache")
    parser.add_argument("--confirmation-lock", type=Path,
                        help="Optional confirmation lock to bind into the fitted-head proof")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--incumbent-temperature", action="store_true",
                        help="Learn rank-preserving temperatures from original model logits")
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        raise ValueError("Use a positive batch size and a new head output")
    torch.set_num_threads(4)
    verify_bundle_manifest(args.bundle, args.bundle_manifest_sha256)
    model_path = resident_checkpoint(args.bundle)
    tokenizer_digest = file_sha256(model_path.parent / "tokenizer.json")
    predict = load_bundle_predict(args.bundle)
    loaded = predict.load(args.bundle, args.device)
    if args.incumbent_temperature:
        initial = torch.load(args.candidate, map_location="cpu", weights_only=True)
        if initial["parent_sha256"] != file_sha256(model_path):
            raise ValueError("The intended continuation belongs to a different resident model")
        checkpoint_digest = file_sha256(args.candidate)
    else:
        identity, _ = apply_candidate(loaded, args.candidate, file_sha256(model_path))
        checkpoint_digest = identity["checkpoint_sha256"]
    data_audit = args.data_audit or args.prepared.with_name("data-audit.json")
    bank, provenance_proof = verify_prepared_artifact(
        args.prepared, data_audit, source_cache=args.source_cache,
        protected_caches=args.protected_cache, confirmation_lock=args.confirmation_lock)
    prepared_digest = provenance_proof["prepared_sha256"]
    splits = {}
    for split in ("train", "dev"):
        rows = bank[split]
        logs = collect_logits(loaded[0], rows, args.device, args.batch_size)
        splits[split] = [{**row, "split": split, "logits": values.tolist()}
                         for row, values in zip(rows, logs, strict=True)]
    payload = fit_bank(splits["train"], splits["dev"],
                       parent_sha256=checkpoint_digest,
                       tokenizer_sha256=tokenizer_digest, source_sha256=prepared_digest,
                       incumbent_temperature=args.incumbent_temperature,
                       bundle_manifest_sha256=args.bundle_manifest_sha256)
    payload["retention_provenance_proof"] = provenance_proof
    payload["calibrator_id"] = _identity_payload(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(payload, args.output)
    print(f"Fitted English retention head {payload['calibrator_id']}", flush=True)


if __name__ == "__main__":
    main()
