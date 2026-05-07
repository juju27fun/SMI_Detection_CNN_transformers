"""Sanity tests for the 1D mAP implementation."""

from detseg.metrics.map1d import compute_map1d


def test_perfect_predictions_give_map_one():
    gts = [
        [(0, 100.0, 200.0), (1, 500.0, 700.0)],
        [(2, 50.0, 150.0)],
        [],  # noise
    ]
    preds = [
        [(0, 0.99, 100.0, 200.0), (1, 0.95, 500.0, 700.0)],
        [(2, 0.90, 50.0, 150.0)],
        [],
    ]
    result = compute_map1d(preds, gts, num_classes=3)
    assert abs(result["mAP@0.5"] - 1.0) < 1e-6, result
    assert abs(result["mAP@0.7"] - 1.0) < 1e-6, result
    assert abs(result["mAP@0.3"] - 1.0) < 1e-6, result
    print("OK perfect:", result)


def test_completely_wrong_predictions_give_map_zero():
    gts = [
        [(0, 100.0, 200.0)],
    ]
    preds = [
        [(0, 0.99, 800.0, 900.0)],   # totally disjoint
    ]
    result = compute_map1d(preds, gts, num_classes=3)
    assert result["mAP@0.5"] == 0.0, result
    print("OK disjoint:", result)


def test_one_sample_off_keeps_high_iou():
    gts = [[(0, 100.0, 200.0)]]
    preds = [[(0, 0.99, 101.0, 200.0)]]    # IoU = 99/100 = 0.99
    result = compute_map1d(preds, gts, num_classes=3)
    assert result["mAP@0.5"] == 1.0, result
    print("OK off-by-one:", result)


def test_missing_class_no_pred():
    gts = [[(0, 100.0, 200.0)], [(1, 100.0, 200.0)]]
    preds = [[(0, 0.99, 100.0, 200.0)], []]   # class 1 missed
    result = compute_map1d(preds, gts, num_classes=3)
    # Only classes with GT count: class 0 AP=1, class 1 AP=0 -> mAP = 0.5
    # Class 2 has no GT and is excluded.
    assert abs(result["mAP@0.5"] - 0.5) < 1e-6, result
    print("OK partial recall:", result)


def test_empty_dataset_safe():
    result = compute_map1d([], [], num_classes=3)
    assert result["mAP@0.5"] == 0.0
    print("OK empty:", result)


if __name__ == "__main__":
    test_perfect_predictions_give_map_one()
    test_completely_wrong_predictions_give_map_zero()
    test_one_sample_off_keeps_high_iou()
    test_missing_class_no_pred()
    test_empty_dataset_safe()
    print("\nAll mAP tests passed.")
