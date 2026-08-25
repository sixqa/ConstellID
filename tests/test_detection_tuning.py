import numpy as np

from tools.detection.tune_pipeline import ImageRecord, evaluate


def test_detection_tuning_metrics_match_simple_case(tmp_path) -> None:
    records = [
        ImageRecord(
            1,
            tmp_path / "unused.jpg",
            np.asarray([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
        )
    ]
    predictions = [
        np.asarray(
            [[0, 0, 10, 10, 0.9], [40, 40, 50, 50, 0.8]],
            dtype=np.float32,
        )
    ]

    metrics = evaluate(predictions, records)

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["count_mae"] == 0.0
