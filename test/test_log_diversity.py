import math
import sys
from unittest import mock

import pytest

# The analyzer module imports heavy optional deps at import time; stub them.
for _m in ["sacrebleu", "bert_score", "rouge_score", "rouge_score.rouge_scorer",
           "utils.openai_utils"]:
    sys.modules.setdefault(_m, mock.MagicMock())

from evaluation.tools.text_quality_analyzer import LogDiversityAnalyzer


def _expected(text):
    """Log diversity of Su et al. 2022 (SimCTG): rep-n are percentages."""
    toks = text.split()
    prod = 1.0
    for n in (2, 3, 4):
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        rep = 100 * (1 - len(set(grams)) / len(grams))
        prod *= 1 - rep / 100
    return -math.log(max(1 - prod, math.exp(-20)))


@pytest.mark.parametrize("text", [
    "a b c d e f g h i j k l",      # no repetition
    "a b a b a b a b a b a b",      # periodic
    "the cat sat on the mat the cat sat on a hat",
])
def test_log_diversity_matches_reference(text):
    assert LogDiversityAnalyzer().analyze(text) == pytest.approx(_expected(text))


def test_repetitive_text_is_less_diverse():
    a = LogDiversityAnalyzer()
    assert a.analyze("a b c d e f g h i j k l") > a.analyze("a b a b a b a b a b a b")
