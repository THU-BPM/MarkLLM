# Copyright 2026 THU-BPM MarkLLM.
# Licensed under the Apache License, Version 2.0.

import random

import torch

from evaluation.tools.text_editor import ContextAwareSynonymSubstitution, SynonymSubstitution


def test_synonym_substitution_never_puts_back_the_same_word():
    # Every WordNet synset of "online" lists "online" after another lemma, so lemmas()[1:]
    # used to return the word itself.
    editor = SynonymSubstitution(ratio=1.0)
    for seed in range(20):
        random.seed(seed)
        assert editor.edit("online").lower() != "online"


class _Inputs(dict):
    def to(self, device):
        return self


class _Tokenizer:
    """Whitespace tokenizer over a tiny vocabulary, enough for masked scoring."""

    mask_token_id = 0
    unk_token_id = 1

    def __init__(self, words):
        self.vocab = {"[MASK]": 0, "[UNK]": 1, **{word: i + 2 for i, word in enumerate(words)}}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.get(word, self.unk_token_id) for word in text.split()]

    def __call__(self, text, return_tensors=None, padding=False, truncation=False):
        return _Inputs(input_ids=torch.tensor([self.encode(text)]))


class _Output:
    def __init__(self, logits):
        self.logits = logits


class _MaskedLM:
    """Scores the original word highest, then "auto", then "machine"."""

    def __init__(self, tokenizer):
        self.scores = torch.zeros(len(tokenizer.vocab))
        for word, score in {"car": 10.0, "auto": 5.0, "machine": 3.0}.items():
            self.scores[tokenizer.vocab[word]] = score

    def __call__(self, input_ids):
        return _Output(self.scores.expand(1, input_ids.shape[1], -1))


def test_context_aware_substitution_picks_the_best_scored_synonym():
    tokenizer = _Tokenizer(["the", "car", "auto", "automobile", "machine", "is", "red"])
    editor = ContextAwareSynonymSubstitution(1.0, tokenizer, _MaskedLM(tokenizer), device="cpu")
    random.seed(0)

    # The model prefers "car" itself, but only WordNet synonyms other than the word may be chosen.
    assert editor.edit("the car is red").split()[1] == "auto"


def test_context_aware_substitution_handles_empty_text():
    tokenizer = _Tokenizer(["car", "auto", "machine"])
    editor = ContextAwareSynonymSubstitution(1.0, tokenizer, _MaskedLM(tokenizer), device="cpu")
    assert editor.edit("") == ""
