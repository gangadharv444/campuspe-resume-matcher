import warnings

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ConstantInputWarning

from src.eda import _feature_correlation_plot


def test_feature_correlation_plot_omits_constant_features(tmp_path):
    frame = pd.DataFrame(
        {
            "label_ordinal": [0, 1, 2, 1],
            "constant_feature": [1, 1, 1, 1],
            "varying_feature": [0.1, 0.4, 0.9, 0.5],
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        correlations = _feature_correlation_plot(frame, tmp_path / "correlations.png")

    try:
        assert "constant_feature" not in correlations.index
        assert "varying_feature" in correlations.index
        assert not any(issubclass(warning.category, ConstantInputWarning) for warning in caught)
    finally:
        plt.close("all")
