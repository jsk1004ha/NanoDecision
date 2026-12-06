import torch

from nanodecision2.retention_routing import RetentionScorer, clone_with_shared_weights


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 2)
        self.calls = 0

    def forward(self, *, values):
        self.calls += 1
        return self.head(self.encoder(values))


def test_scope_shares_encoder_and_runs_only_the_selected_weights():
    continued = Fixture().eval()
    original = clone_with_shared_weights(continued, {"head.weight"})
    assert original.encoder.weight is continued.encoder.weight
    assert original.head.weight is not continued.head.weight
    with torch.no_grad():
        continued.head.weight.add_(1)
    inputs = {"values": torch.randn(1, 2)}
    router = RetentionScorer(continued, original, lambda _: ("topic",), {"topic"})
    assert torch.equal(router(inputs), original(**inputs))
    assert continued.calls == 0 and original.calls == 2
    router.match = lambda _: (None,)
    assert torch.equal(router(inputs), continued(**inputs))
    assert continued.calls == 2 and original.calls == 2


def test_mixed_batch_keeps_unrelated_scores_exact():
    continued = Fixture().eval()
    original = clone_with_shared_weights(continued, {"head.bias"})
    with torch.no_grad():
        continued.head.bias.add_(1)
    inputs = {"values": torch.zeros(2, 2)}
    router = RetentionScorer(continued, original, lambda _: (None, "topic"), {"topic"})
    actual = router(inputs)
    assert torch.equal(actual[0], continued(**inputs)[0])
    assert torch.equal(actual[1], original(**inputs)[1])


def test_trained_native_scope_can_share_backbone_and_keep_incumbent_topics():
    continued = Fixture().eval()
    original = clone_with_shared_weights(continued, {"head.bias"})
    trained = clone_with_shared_weights(continued, {"head.bias"})
    with torch.no_grad():
        trained.head.bias.add_(2)
    inputs = {"values": torch.zeros(3, 2)}
    router = RetentionScorer(continued, original, lambda _: (None, "topic", "spam"),
                             {"topic"}, trained, {"spam"})
    result = router(inputs)
    assert torch.equal(result[0], continued(**inputs)[0])
    assert torch.equal(result[1], original(**inputs)[1])
    assert torch.equal(result[2], trained(**inputs)[2])
