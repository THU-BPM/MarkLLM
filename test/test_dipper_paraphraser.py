# Copyright 2026 THU-BPM MarkLLM.
# Licensed under the Apache License, Version 2.0.

import re

import torch

from evaluation.tools import text_editor
from evaluation.tools.text_editor import DipperParaphraser


class _Tokenizer:
    def __call__(self, texts, return_tensors=None):
        return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}

    def batch_decode(self, outputs, skip_special_tokens=False):
        return ["A paraphrase."]


class _Model:
    def __init__(self):
        self.devices = []

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        self.devices.append(input_ids.device.type)
        return torch.tensor([[4, 5]])


def test_dipper_runs_on_the_configured_device(monkeypatch):
    # Avoid depending on NLTK's punkt data in this test.
    monkeypatch.setattr(text_editor, "sent_tokenize", lambda text: re.split(r"(?<=\.) ", text))
    model = _Model()
    editor = DipperParaphraser(_Tokenizer(), model, device="cpu")

    output = editor.edit("First sentence. Second sentence.", reference="A prompt.")

    assert output == " A paraphrase. A paraphrase."
    assert model.devices == ["cpu", "cpu"]
