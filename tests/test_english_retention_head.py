import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from nanodecision2.adapters import simple_source_rows
from nanodecision2.data import collate
from nanodecision2.english_retention_head import (
    FORMAT, EnglishRetentionHead, _identity_payload, _row_route, fit_bank, fit_task, fit_temperature,
)
from nanodecision2.schema import TextCodec, gold_target, normalize_question


def test_temperature_fits_binary_probabilities_without_changing_rank():
    rows = [{"target_probs": [1., 0.]}, {"target_probs": [0., 1.]}]
    scores = [torch.tensor([1., 0.]), torch.tensor([0., 1.])]
    for task, expected in (("phishing", 2.0), ("topic", 1.0)):
        fit = fit_temperature(task, ("false", "true"), rows, scores, rows, scores, .8)
        assert fit["affine"] == {"false": [expected, 0.], "true": [expected, 0.]}
        assert fit["selected_dev"]["correct"] == 2
    assert fit_temperature("spam", ("false", "true"), rows, scores,
                           rows, scores, .8)["selected_dev"]["nll"] < .2


def tokenizer(tmp_path, name, reverse=False):
    words = ["[UNK]", "TYPE", "choice", "noul", "QUESTION", "CANDIDATE", "What", "is", "the",
             "article", "topic", "World", "news", "Sports", "Business", "Science", "and", "technology",
             "Is", "this", "unsolicited", "spam", "or", "bulk", "marketing", "The", "statement", "false",
             "true", "email", "a", "phishing", "attempt", "이", "뉴스", "제목의", "주제는", "무엇인가",
             "세계", "스포츠", "경제", "과학", "기술"]
    ordered = [words[0]] + (list(reversed(words[1:])) if reverse else words[1:])
    value = Tokenizer(WordLevel({word: index for index, word in enumerate(ordered)}, unk_token="[UNK]"))
    value.pre_tokenizer = Whitespace()
    path = tmp_path / name
    value.save(str(path))
    return path


def encoded(source, raw, codec):
    row = simple_source_rows(raw, source)[0]
    spec = normalize_question(row)
    row["state_ids"] = codec.state(row["state"], 512)
    row["pair_ids"] = codec.pairs(spec, 128)
    row["target_probs"] = gold_target(row, spec)
    row["option_ids"] = [option["id"] for option in spec["options"]]
    row["values"] = spec["values"]
    row.setdefault("weight", 1.0)
    return row


def payload(route, task="topic", affine=None):
    affine = affine or {key: [1.0 + index / 10, index / 20] for index, key in enumerate(route)}
    value = {"format": FORMAT, "parent_sha256": "parent", "tokenizer_sha256": "tokenizer",
             "routes": {task: {"signature": list(route), "affine": affine}}}
    value["calibrator_id"] = _identity_payload(value)
    return value


def test_real_textcodec_signature_routes_option_permutation(tmp_path):
    first = TextCodec(tokenizer(tmp_path, "first.json"))
    second = TextCodec(tokenizer(tmp_path, "second.json", reverse=True))
    row = encoded("ag-news", {"text": "markets rally", "label": 2}, first)
    assert _row_route(row) != _row_route(encoded("ag-news", {"text": "markets rally", "label": 2}, second))
    route = _row_route(row)
    head = EnglishRetentionHead(payload(route), parent_sha256="parent", tokenizer_sha256="tokenizer")
    order = [2, 0, 3, 1]
    permuted = copy.deepcopy(row)
    for name in ("pair_ids", "target_probs", "option_ids"):
        permuted[name] = [permuted[name][index] for index in order]
    batch = collate([permuted])
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert head.match(batch) == ("topic",)
    revised = head.apply(logits, batch)
    expected = []
    affine = payload(route)["routes"]["topic"]["affine"]
    for value, signature in zip(logits[0], _row_route(permuted), strict=True):
        scale, bias = affine[signature]
        expected.append(float(value) * scale + bias)
    assert revised[0].tolist() == pytest.approx(expected)


def test_korean_and_unknown_requests_are_exact_identity(tmp_path):
    codec = TextCodec(tokenizer(tmp_path, "tokenizer.json"))
    english = encoded("ag-news", {"text": "markets rally", "label": 2}, codec)
    korean = encoded("klue-ynat", {"title": "시장 상승", "label": 2}, codec)
    head = EnglishRetentionHead(payload(_row_route(english)))
    logits = torch.tensor([[0.25, 0.5, 0.75, 1.0]])
    result = head.apply(logits, collate([korean]))
    assert result is logits and torch.equal(result, logits)
    malformed = collate([english]); malformed["pair_mask"] = malformed["pair_mask"].float()
    assert head.apply(logits, malformed) is logits
    mixed = collate([english, korean]); mixed_logits = torch.arange(14, dtype=torch.float).view(2, 7)
    mixed_result = head.apply(mixed_logits, mixed)
    assert torch.equal(mixed_result[1], mixed_logits[1])


def test_ambiguous_routes_and_tampered_identity_are_rejected(tmp_path):
    codec = TextCodec(tokenizer(tmp_path, "tokenizer.json"))
    route = _row_route(encoded("enron-spam", {"message": "offer", "label": 1}, codec))
    value = payload(route, "spam"); value["routes"]["phishing"] = copy.deepcopy(value["routes"]["spam"])
    value["calibrator_id"] = _identity_payload(value)
    with pytest.raises(ValueError, match="Ambiguous encoded signature"): EnglishRetentionHead(value)
    value = payload(route, "spam"); value["routes"]["spam"]["affine"][route[0]][1] = 0.1
    with pytest.raises(ValueError, match="identity"): EnglishRetentionHead(value)


def test_fit_never_selects_lower_dev_correct_count(tmp_path):
    codec = TextCodec(tokenizer(tmp_path, "tokenizer.json"))
    base = encoded("phishing", {"Email Text": "verify account", "Email Type": "Phishing Email"}, codec)
    train_rows, dev_rows = [], []
    for index in range(8):
        row = copy.deepcopy(base); row["state_ids"] = row["state_ids"] + [100 + index]
        (train_rows if index < 6 else dev_rows).append(row)
    fitted = fit_task("phishing", _row_route(base), train_rows, [torch.tensor([1.0, 0.0])]*6,
                      dev_rows, [torch.tensor([0.0, 0.01])]*2)
    assert fitted["selected_dev"]["correct"] >= fitted["baseline_dev"]["correct"]


def test_fit_bank_rejects_sample_replay_before_fitting(tmp_path):
    codec = TextCodec(tokenizer(tmp_path, "tokenizer.json"))
    rows = [
        encoded("ag-news", {"text": "markets", "label": 2}, codec),
        encoded("enron-spam", {"message": "offer", "label": 1}, codec),
        encoded("phishing", {"Email Text": "verify", "Email Type": "Phishing Email"}, codec),
    ]
    for index, row in enumerate(rows):
        row.update(logits=[0.0] * len(row["pair_ids"]), sample_id=f"same-{index}")
    with pytest.raises(ValueError, match="replay"):
        fit_bank(rows, copy.deepcopy(rows), parent_sha256="a"*64, tokenizer_sha256="b"*64)


def test_fit_bank_produces_bound_identity_checked_head(tmp_path):
    codec = TextCodec(tokenizer(tmp_path, "tokenizer.json"))
    train = [encoded("ag-news", {"text": "markets", "label": 2}, codec),
             encoded("enron-spam", {"message": "offer", "label": 1}, codec),
             encoded("phishing", {"Email Text": "verify", "Email Type": "Phishing Email"}, codec)]
    dev = copy.deepcopy(train)
    for split, rows in (("train", train), ("dev", dev)):
        for index, row in enumerate(rows):
            row.update(logits=[0.0] * len(row["pair_ids"]), sample_id=f"{split}-{index}", split=split)
    value = fit_bank(train, dev, parent_sha256="a"*64, tokenizer_sha256="b"*64)
    head = EnglishRetentionHead(value, parent_sha256="a"*64, tokenizer_sha256="b"*64)
    assert set(route[0] for route in head.routes.values()) == {"topic", "spam", "phishing"}
