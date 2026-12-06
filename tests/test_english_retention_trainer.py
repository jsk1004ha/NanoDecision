import random

import pytest
import torch

from nanodecision2.english_retention import (
    FOCUS,
    install_initial_parameters,
    masked_kl,
    project_descent,
    replay_cells,
    sampled_targets,
)


def test_bilingual_replay_projection_removes_conflicting_components():
    gradient = [torch.tensor([-2.0, 3.0, -4.0])]
    korean = [torch.tensor([1.0, 0.0, 0.0])]
    english = [torch.tensor([0.0, 0.0, 1.0])]
    projected = project_descent(gradient, (korean, english))
    torch.testing.assert_close(projected[0], torch.tensor([0.0, 3.0, 0.0]))
    torch.testing.assert_close(gradient[0], torch.tensor([-2.0, 3.0, -4.0]))


def test_masked_distillation_uses_only_real_options():
    actual = torch.tensor([[2.0, 3.0, 100.0], [3.0, 2.0, 1.0]])
    reference = torch.tensor([[2.0, 3.0, -100.0], [2.0, 3.0, 1.0]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    distillation = masked_kl(actual, reference, valid)
    assert distillation[0].item() == 0.0
    assert distillation[1].item() > 0.0


def test_targets_cycle_over_tasks_and_replay_keeps_both_languages():
    examples = [{"language": "en", "task": task, "id": i} for i in range(2) for task in FOCUS]
    sampler = sampled_targets(examples, random.Random(42))
    observed = [next(sampler) for _ in range(6)]
    assert tuple(row["task"] for row in observed) == FOCUS * 2
    assert {tuple((row["task"], row["id"])) for row in observed} == {
        (row["task"], row["id"]) for row in examples
    }
    cells = {("en", "spam"): [1], ("en", "paraphrase"): [2], ("ko", "topic"): [3]}
    assert replay_cells(cells) == {"en": [[2]], "ko": [[3]]}
    with pytest.raises(ValueError, match="ko"):
        replay_cells({("en", "paraphrase"): [2]})


def test_initial_overlay_rejects_unknown_or_malformed_parameters():
    model = torch.nn.Linear(2, 1)
    install_initial_parameters(model, {"bias": torch.tensor([3.0])})
    torch.testing.assert_close(model.bias, torch.tensor([3.0]))
    with pytest.raises(ValueError, match="Invalid"):
        install_initial_parameters(model, {"bias": torch.tensor([torch.nan])})
    with pytest.raises(ValueError, match="Unknown"):
        install_initial_parameters(model, {"unexpected": torch.tensor([1.0])})
