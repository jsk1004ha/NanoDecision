import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from scripts.check_english_retention import (
    apply_candidate, confirmation_exit_code, _dev_metric, retention_gate, select_candidate,
)
from scripts.retention_provenance import verify_prepared_artifact


def cell(count, correct, nll, brier):
    return {"count": count, "hard_count": count, "correct": correct,
            "accuracy": correct / count, "nll": nll, "brier": brier}


def test_native_checkpoint_dev_scores_require_the_exact_prepared_digest():
    digest = "b" * 64
    payload = {"settings": {"prepared_sha256": digest},
               "dev_metrics": {"count": 240, "accuracy": .9, "nll": .2, "brier_to_target": .15}}
    assert _dev_metric(payload, (digest, 240))["source_sha256"] == digest
    with pytest.raises(ValueError, match="prepared"):
        _dev_metric(payload, ("c" * 64, 240))


def report(*, en=90, ko=80, en_nll=.2, ko_nll=.3, macro_error=.15, nll=.25):
    cells = {
        "language:en": cell(100, en, en_nll, en_nll / 2),
        "language:ko": cell(100, ko, ko_nll, ko_nll / 2),
        "task:topic": cell(100, en, en_nll, en_nll / 2),
        "task:spam": cell(100, ko, ko_nll, ko_nll / 2),
        "slice:en:topic": cell(100, en, en_nll, en_nll / 2),
        "slice:ko:spam": cell(100, ko, ko_nll, ko_nll / 2),
    }
    return {"count": 200, "accuracy": (en + ko) / 200, "nll": nll, "brier": .1,
            "macro_task_accuracy": 1 - macro_error, "macro_task_error": macro_error, "cells": cells}


def test_gate_requires_original_and_repaired_korean_without_any_task_regression():
    incumbent = report()
    repaired = report(ko=82, ko_nll=.28, macro_error=.14, nll=.24)
    candidate = report(en=92, ko=83, en_nll=.18, ko_nll=.27, macro_error=.12, nll=.22)
    gate = retention_gate(incumbent, repaired, candidate)
    assert gate["passed"]
    assert gate["original"]["passed"]
    assert gate["korean_repair"]["passed"]


@pytest.mark.parametrize("mutation,reason", [
    (lambda value: value["cells"]["slice:en:topic"].update(correct=89, accuracy=.89),
     "accuracy_regression"),
    (lambda value: value["cells"]["slice:en:topic"].update(nll=.2000001),
     "nll_regression"),
    (lambda value: value["cells"]["slice:ko:spam"].update(brier=.151),
     "brier_regression"),
])
def test_gate_blocks_per_task_regressions(mutation, reason):
    incumbent = report()
    repaired = report(ko=80, ko_nll=.3)
    candidate = report(en=91, ko=81, en_nll=.19, ko_nll=.29, macro_error=.14, nll=.23)
    mutation(candidate)
    gate = retention_gate(incumbent, repaired, candidate)
    assert not gate["passed"]
    assert any(failure["reason"] == reason for failure in gate["original"]["failures"])


def test_gate_uses_repaired_korean_as_additional_floor():
    incumbent = report(ko=80, ko_nll=.3)
    repaired = report(ko=84, ko_nll=.26)
    candidate = report(en=92, ko=82, en_nll=.18, ko_nll=.28, macro_error=.12, nll=.22)
    gate = retention_gate(incumbent, repaired, candidate)
    assert gate["original"]["passed"]
    assert not gate["korean_repair"]["passed"]
    assert {failure["cell"] for failure in gate["korean_repair"]["failures"]} == {"language:ko"}
    assert not gate["passed"]


def test_gate_still_requires_original_macro_or_nll_promotion():
    incumbent = report()
    candidate = copy.deepcopy(incumbent)
    assert not retention_gate(incumbent, incumbent, candidate)["passed"]


def test_selection_uses_only_passed_gate_and_independent_dev_not_test():
    first = {"checkpoint_sha256": "a" * 64, "gate": {"passed": True},
             "independent_dev_metric": {"accuracy": .91, "macro_task_accuracy": .90,
                                        "nll": .2, "brier": .1},
             "confirmation_test": {"accuracy": 0.0}}
    second = {"checkpoint_sha256": "b" * 64, "gate": {"passed": True},
              "independent_dev_metric": {"accuracy": .90, "macro_task_accuracy": .89,
                                         "nll": .1, "brier": .05},
              "confirmation_test": {"accuracy": 1.0}}
    failed = {"checkpoint_sha256": "c" * 64, "gate": {"passed": False},
              "independent_dev_metric": {"accuracy": 1.0, "macro_task_accuracy": 1.0,
                                         "nll": 0.0, "brier": 0.0}}
    assert select_candidate([second, failed, first]) is first


def test_selection_refuses_to_fallback_to_failed_candidate():
    with pytest.raises(ValueError, match="No candidate passed"):
        select_candidate([{"checkpoint_sha256": "a" * 64, "gate": {"passed": False},
                           "independent_dev_metric": {"accuracy": 1, "nll": 0, "brier": 0}}])


def test_failed_confirmation_is_explicitly_nondeployable_and_nonzero():
    result = {"winner": {"checkpoint_sha256": "a" * 64}, "deployment_eligible": False}
    assert confirmation_exit_code(result, {"passed": False}) == 2
    assert result["winner"]["checkpoint_sha256"] == "a" * 64
    assert result["deployment_eligible"] is False
    assert confirmation_exit_code(result, {"passed": True}) == 0
    assert result["deployment_eligible"] is True


def test_checkpoint_metric_must_be_digest_locked_independent_dev():
    metric = {"split": "test", "source_sha256": "d" * 64, "count": 50,
              "accuracy": .9, "nll": .2, "brier": .1}
    with pytest.raises(ValueError, match="digest-locked dev"):
        _dev_metric({"settings": {"independent_dev_metric": metric}})


def test_native_overlay_checkpoint_shape_is_applied_safely(tmp_path):
    base = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        base.weight.zero_()
    checkpoint = tmp_path / "candidate.pt"
    torch.save({"parameters": {"weight": torch.ones_like(base.weight)},
                "parent_sha256": "p" * 64, "step": 7, "settings": {"alpha": .25}}, checkpoint)
    identity, payload = apply_candidate((SimpleNamespace(base=base),), checkpoint, "p" * 64)
    assert torch.equal(base.weight, torch.full_like(base.weight, .25))
    assert identity["step"] == 7 and identity["alpha"] == .25
    assert payload["parent_sha256"] == "p" * 64


def _state_sha256(tokens):
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(4, "little", signed=True))
    return digest.hexdigest()


def _json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _prepared_fixture(tmp_path):
    replay = "e" * 64
    rows = {}
    for split, index in (("train", 7), ("dev", 11)):
        state = [2, index, 1]
        rows[split] = [{
            "id": f"row-{index}", "split": "train", "state_ids": state,
            "pair_ids": [[2, 20, 1], [2, 21, 1]], "option_ids": ["a", "b"],
            "target_probs": [1.0, 0.0], "type": "choice", "values": None,
            "weight": 1.0, "task": "spam", "language": "en",
            "retention_provenance": {
                "source": "original_cache_train", "source_index": index,
                "source_cache_split": "train", "source_state_sha256": _state_sha256(state),
                "replay_prepared_sha256": replay,
            },
        }]
    prepared = tmp_path / "prepared.pt"
    torch.save({"train": rows["train"], "dev": rows["dev"]}, prepared)
    audit = {
        "version": 1,
        "source_cache": {"path": str(tmp_path / "absent-source"), "fingerprint": "a" * 64,
                         "train_count": 20},
        "protected_caches": [{"path": str(tmp_path / "absent-protected"),
                              "fingerprint": "b" * 64,
                              "split_counts": {"validation": 10, "test": 10}}],
        "counts": {"train": 1, "dev": 1},
        "digests": {
            "prepared_pt_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
            "replay_prepared_sha256": replay,
            "train_source_indices_sha256": _json_sha256([7]),
            "dev_source_indices_sha256": _json_sha256([11]),
        },
    }
    data_audit = tmp_path / "data-audit.json"
    data_audit.write_text(json.dumps(audit), encoding="utf-8")
    return prepared, data_audit, rows, audit


def test_prepared_artifact_is_bound_to_audit_and_provenance(tmp_path):
    prepared, data_audit, _, _ = _prepared_fixture(tmp_path)
    bank, proof = verify_prepared_artifact(prepared, data_audit)
    assert len(bank["train"]) == 1
    assert proof["provenance"] == {
        "unique_row_ids": 2, "unique_source_indices": 2,
        "train_state_groups": 1, "dev_state_groups": 1, "train_dev_state_overlap": 0,
    }
    assert proof["source_cache"] is None and proof["protected_caches"] == []


@pytest.mark.parametrize("mutation,error", [
    (lambda rows: rows["dev"][0].update(id=rows["train"][0]["id"]), "not unique"),
    (lambda rows: rows["dev"][0].update(state_ids=rows["train"][0]["state_ids"],
                                         retention_provenance={**rows["dev"][0]["retention_provenance"],
                                                               "source_state_sha256": _state_sha256(
                                                                   rows["train"][0]["state_ids"])}),
     "State-token group leaked"),
    (lambda rows: rows["train"][0].update(split="test"), "protected split"),
])
def test_prepared_artifact_rejects_malicious_selected_rows(tmp_path, mutation, error):
    prepared, data_audit, rows, audit = _prepared_fixture(tmp_path)
    mutation(rows)
    torch.save({"train": rows["train"], "dev": rows["dev"]}, prepared)
    audit["digests"]["prepared_pt_sha256"] = hashlib.sha256(prepared.read_bytes()).hexdigest()
    data_audit.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        verify_prepared_artifact(prepared, data_audit)


def test_prepared_artifact_rejects_audit_swap(tmp_path):
    prepared, data_audit, _, audit = _prepared_fixture(tmp_path)
    audit["digests"]["prepared_pt_sha256"] = "0" * 64
    data_audit.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="digest differs"):
        verify_prepared_artifact(prepared, data_audit)
