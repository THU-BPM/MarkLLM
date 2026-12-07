# Copyright 2026 THU-BPM MarkLLM.
# Licensed under the Apache License, Version 2.0.

from evaluation.tools.success_rate_calculator import DynamicThresholdSuccessRateCalculator as Dyn


def _brute_force(wm, nw, reverse):
    """Metrics for every threshold in {below all, between scores, above all}."""
    scores = sorted(set(wm + nw))
    cands = [scores[0] - 1] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1]
    out = []
    for t in cands:
        pos = (lambda x: x <= t) if reverse else (lambda x: x >= t)
        tp, fp = sum(map(pos, wm)), sum(map(pos, nw))
        out.append({'F1': 2 * tp / (2 * tp + fp + len(wm) - tp), 'FPR': fp / len(nw), 'TPR': tp / len(wm)})
    return out


def test_target_fpr_zero_reachable_when_top_score_is_negative():
    wm, nw = [5.0, 4.0, 3.0, 2.0], [6.0, 1.0, 0.5, 0.2]
    assert Dyn(rule='target_fpr', target_fpr=0.0).calculate(wm, nw)['FPR'] == 0.0


def test_target_fpr_zero_reachable_reverse():
    wm, nw = [1.0, 2.0], [0.5, 3.0]
    assert Dyn(rule='target_fpr', target_fpr=0.0, reverse=True).calculate(wm, nw)['FPR'] == 0.0


def test_best_f1_matches_brute_force_when_extreme_threshold_wins():
    wm, nw = [1.0, 2.0, 3.0, 4.0], [1.5, 2.5, 3.5, 4.5]
    for reverse in (False, True):
        best = max(c['F1'] for c in _brute_force(wm, nw, reverse))
        got = Dyn(reverse=reverse).calculate(wm, nw)['F1']
        assert abs(got - best) < 1e-12, (reverse, got, best)


def test_target_fpr_keeps_max_tpr_when_reachable():
    wm, nw = [3.0, 4.0], [1.0, 2.0, 3.5]
    got = Dyn(rule='target_fpr', target_fpr=0.4).calculate(wm, nw)
    assert got['FPR'] <= 0.4 and got['TPR'] == 1.0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
