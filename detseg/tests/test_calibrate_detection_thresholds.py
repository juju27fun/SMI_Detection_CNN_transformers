from detseg.calibrate_detection_thresholds import _choose_threshold, _metrics_at


def test_choose_threshold_prefers_best_recall_under_fpr_cap():
    rows = [
        {"threshold": 0.1, "background_fpr": 0.20, "event_recall@0.5": 0.95, "event_AP@0.5": 0.9, "known_mAP@0.5": 0.9},
        {"threshold": 0.4, "background_fpr": 0.04, "event_recall@0.5": 0.70, "event_AP@0.5": 0.5, "known_mAP@0.5": 0.4},
        {"threshold": 0.6, "background_fpr": 0.01, "event_recall@0.5": 0.60, "event_AP@0.5": 0.6, "known_mAP@0.5": 0.5},
    ]

    chosen, status = _choose_threshold(rows, 0.05)

    assert status == "fpr_constrained"
    assert chosen["threshold"] == 0.4


def test_metrics_treat_unclear_as_event_not_known_class():
    collected = {
        "preds": [[(3, 0.9, 10.0, 20.0)], [(0, 0.7, 1.0, 5.0)], [(1, 0.8, 2.0, 6.0)]],
        "known_gts": [[], [(0, 1.0, 5.0)], []],
        "event_gts": [[(0, 10.0, 20.0)], [(0, 1.0, 5.0)], []],
        "background_scores": [0.8],
        "background_prediction_scores": [[0.8, 0.6]],
    }

    row = _metrics_at(collected, 0.5)

    assert row["known_mAP@0.5"] == 1.0
    assert row["event_recall@0.5"] == 1.0
    assert row["background_fpr"] == 1.0
    assert row["background_fp_predictions"] == 2
