"""Instrumentation contract tests; tiny tensor/torch doubles, no ML dependency."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch
from src.serving import app


def test_batch_timing_and_sync():
    events = []

    class Inputs(dict):
        def to(self, device):
            events.append("transfer")
            return self

    class Probabilities:
        def cpu(self):
            return self

        def tolist(self):
            return [[0.2, 0.8], [0.9, 0.1]]

    def tokenizer(a, b, **kwargs):
        assert a == ["a1", "a2"] and b == ["b1", "b2"]
        assert kwargs["max_length"] == 256
        # DistilBERT's forward() rejects token_type_ids under transformers 4.x.
        assert kwargs["return_token_type_ids"] is False
        events.append("tokenize")
        return Inputs()

    def model(**inputs):
        events.append("model")
        return SimpleNamespace(logits=None)

    torch = SimpleNamespace(
        inference_mode=contextlib.nullcontext, softmax=lambda *a, **kw: Probabilities()
    )
    with patch.dict("sys.modules", {"torch": torch}), patch.object(
        app, "_sync", side_effect=lambda d: events.append("sync")
    ):
        results = app._predict_batch(
            [("a1", "b1"), ("a2", "b2")], model, tokenizer, SimpleNamespace(type="cpu")
        )
    assert events == ["tokenize", "transfer", "sync", "model", "sync"]
    assert [r["preferred"] for r in results] == ["text_a", "text_b"]
    assert results[0]["timing"] == results[1]["timing"]
    assert all(value >= 0 for value in results[0]["timing"].values())
    assert set(results[0]["timing"]) == {
        "lock_wait_ms",
        "tokenization_ms",
        "transfer_ms",
        "model_ms",
    }


def test_accelerator_sync_dispatch():
    events = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda d: events.append("cuda")),
        mps=SimpleNamespace(synchronize=lambda: events.append("mps")),
    )
    with patch.dict("sys.modules", {"torch": torch}):
        for device in ["cpu", "mps", "cuda"]:
            app._sync(SimpleNamespace(type=device))
    assert events == ["mps", "cuda"]
