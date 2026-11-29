import numpy as np

from src.sanity_checks import _top_confused_pair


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
