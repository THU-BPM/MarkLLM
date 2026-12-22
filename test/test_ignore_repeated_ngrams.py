# Copyright 2026 THU-BPM MarkLLM.
# Licensed under the Apache License, Version 2.0.

from types import SimpleNamespace

import torch

from watermark.kgw.kgw import KGWUtils
from watermark.unigram.unigram import UnigramUtils

VOCAB_SIZE = 1000


def _kgw_utils(ignore_repeated_ngrams):
    config = SimpleNamespace(gamma=0.5, hash_key=15485863, prefix_length=1, f_scheme="time", window_scheme="left",
                             vocab_size=VOCAB_SIZE, device="cpu", ignore_repeated_ngrams=ignore_repeated_ngrams)
    return KGWUtils(config)


def _unigram_utils(ignore_repeated_ngrams):
    config = SimpleNamespace(gamma=0.5, hash_key=15485863, vocab_size=VOCAB_SIZE,
                             ignore_repeated_ngrams=ignore_repeated_ngrams)
    return UnigramUtils(config)


def _repeated_text():
    block = torch.randint(0, VOCAB_SIZE, (50,), generator=torch.Generator().manual_seed(0))
    return block.repeat(4)


def test_kgw_counts_each_ngram_once():
    input_ids = _repeated_text()
    utils = _kgw_utils(ignore_repeated_ngrams=True)
    z_score, flags = utils.score_sequence(input_ids)

    pairs = {}
    for idx in range(1, len(input_ids)):
        pairs.setdefault((int(input_ids[idx - 1]), int(input_ids[idx])), idx)
    first_occurrences = set(pairs.values())
    assert [idx for idx, flag in enumerate(flags) if flag != -1] == sorted(first_occurrences)
    green = sum(flags[idx] == 1 for idx in first_occurrences)
    assert z_score == utils._compute_z_score(green, len(first_occurrences))


def test_unigram_counts_each_token_once():
    input_ids = _repeated_text()
    utils = _unigram_utils(ignore_repeated_ngrams=True)
    z_score, flags = utils.score_sequence(input_ids)

    unique = set(input_ids.tolist())
    assert sum(flag != -1 for flag in flags) == len(unique)
    green = sum(bool(utils.mask[token]) for token in unique)
    assert z_score == utils._compute_z_score(green, len(unique))


def test_repeats_are_counted_by_default():
    input_ids = _repeated_text()
    for utils, scored in ((_kgw_utils(False), len(input_ids) - 1), (_unigram_utils(False), len(input_ids))):
        z_score, flags = utils.score_sequence(input_ids)
        assert sum(flag != -1 for flag in flags) == scored
        assert z_score == utils._compute_z_score(sum(flag == 1 for flag in flags), scored)
