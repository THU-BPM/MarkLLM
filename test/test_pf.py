# Copyright 2026 THU-BPM MarkLLM.
# Licensed under the Apache License, Version 2.0.

import random
import types

from scipy.stats import gamma

from watermark.pf.pf import PF, PFUtils


class _Tokenizer:
    pad_token_id, eos_token_id = None, 0

    def encode(self, text, add_special_tokens=False):
        return [int(t) for t in text.split()]


def _pf(ngram=8, vocab_size=2000):
    config = types.SimpleNamespace(generation_tokenizer=_Tokenizer(), device="cpu", seed=0, ngram=ngram, seeding="hash",
                                   salt_key=35317, payload=0, max_seq_len=1024, vocab_size=vocab_size, gen_kwargs={"alpha": 0.01})
    watermark = PF.__new__(PF)
    watermark.config, watermark.utils = config, PFUtils(config)
    return watermark


def test_threshold_uses_number_of_scored_tokens():
    # The summed score of n scored tokens is Gamma(n, 1) under H0 (Three Bricks), so the threshold must use n itself.
    watermark = _pf()
    n = len(watermark.utils.get_scores_by_t(" ".join(str(1 + i % 50) for i in range(100))))
    assert n == 100 - 8 - 1
    assert watermark.utils.get_threshold(n, 0.01) == gamma.ppf(0.99, a=n)


def test_false_positive_rate_matches_alpha_and_score_is_scalar():
    watermark, rng, trials = _pf(), random.Random(1), 400
    results = [watermark.detect_watermark(" ".join(str(rng.randrange(1, 2000)) for _ in range(100))) for _ in range(trials)]
    assert all(isinstance(r["score"], float) for r in results)
    # alpha = 0.01 -> about 4 expected false positives out of 400 (pre-fix: ~7%, i.e. ~28).
    assert sum(r["is_watermarked"] for r in results) <= 12
