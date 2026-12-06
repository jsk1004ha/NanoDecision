"""Scope the original native weights to verified English classification prompts."""

from copy import deepcopy
import json
from pathlib import Path

import torch

from .english_retention import FOCUS
from .runtime import sha256


def load_native_scope(path, bundle_sha256, parent_sha256, prepared_sha256, protection_ids=None):
    proof = json.loads(Path(path).read_bytes())
    if (proof.get("source_bundle_sha256") != bundle_sha256 or proof.get("test_accessed") is not False
            or (protection_ids is not None and proof.get("protected_ids_sha256") != protection_ids)):
        raise ValueError("Native scope identity or selection population changed")
    winner = proof.get("winner")
    if not isinstance(winner, dict):
        raise ValueError("No independently selected English native weight scope")
    trained = winner.get("trained_tasks")
    if (not isinstance(trained, list) or not trained or len(trained) != len(set(trained))
            or not set(trained) <= set(FOCUS)):
        raise ValueError("Invalid trained task scope")
    path_to_weights = Path(winner["path"])
    digest = sha256(path_to_weights)
    if digest != winner.get("checkpoint_sha256"):
        raise ValueError("Scoped native weights changed after selection")
    checkpoint = torch.load(path_to_weights, map_location="cpu", weights_only=True)
    if (checkpoint.get("parent_sha256") != parent_sha256
            or checkpoint.get("settings", {}).get("prepared_sha256") != prepared_sha256):
        raise ValueError("Scoped native checkpoint has the wrong source or prepared corpus")
    identity = {"sha256": sha256(path), "trained_tasks": sorted(trained),
                "checkpoint_sha256": digest, "checkpoint_path": str(path_to_weights.resolve()),
                "step": checkpoint["step"]}
    return identity, checkpoint["parameters"]


def clone_with_shared_weights(model, private_names):
    """Clone only parameters that a continuation replaces; share frozen tensors."""
    parameters = dict(model.named_parameters())
    if not private_names or not set(private_names) <= parameters.keys():
        raise ValueError("The routed checkpoint has an unknown parameter")
    memo = {id(parameter): parameter for name, parameter in parameters.items() if name not in private_names}
    memo.update({id(buffer): buffer for buffer in model.buffers()})
    return deepcopy(model, memo).eval()


class RetentionScorer:
    """For a single request, run one native forward with the selected weights."""

    def __init__(self, continuation, incumbent, match, incumbent_tasks, trained=None, trained_tasks=()):
        self.continuation = continuation
        self.incumbent = incumbent
        self.match = match
        self.incumbent_tasks = frozenset(incumbent_tasks)
        self.trained = trained
        self.trained_tasks = frozenset(trained_tasks)
        if self.incumbent_tasks & self.trained_tasks or (self.trained_tasks and trained is None):
            raise ValueError("Routed tasks must have one verified source of native weights")

    @torch.inference_mode()
    def __call__(self, inputs):
        models = [self.trained if task in self.trained_tasks
                  else self.incumbent if task in self.incumbent_tasks else self.continuation
                  for task in self.match(inputs)]
        if not models:
            return self.continuation(**inputs)
        unique = list(dict.fromkeys(models))
        if len(unique) == 1:
            return unique[0](**inputs)
        # Validation may batch different tasks together. Preserve the original
        # batch layout so unrelated scores remain numerically identical.
        result = unique[0](**inputs)
        for model in unique[1:]:
            selected = model(**inputs)
            mask = torch.tensor([route is model for route in models], dtype=torch.bool,
                                device=result.device).unsqueeze(1)
            result = torch.where(mask, selected, result)
        return result
