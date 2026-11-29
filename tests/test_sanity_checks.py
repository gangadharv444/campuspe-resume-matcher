import numpy as np

from sklearn.ensemble import RandomForestClassifier

from src.sanity_checks import _random_forest_estimator, _top_confused_pair


def test_top_confused_pair_combines_both_directions():
    matrix = np.asarray(
        [
            [8, 3, 1],
            [4, 5, 10],
            [0, 2, 7],
        ]
    )

    assert _top_confused_pair(matrix) == (
        "Partially Suitable",
        "Suitable",
        10,
        2,
        12,
    )


def test_label_shuffle_estimator_remains_random_forest():
    estimator = _random_forest_estimator()

    assert isinstance(estimator.named_steps["classifier"], RandomForestClassifier)
