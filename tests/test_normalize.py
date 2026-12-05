import numpy as np

from src.normalize import normalize_state, safe_mean_std


def test_normalization():
    values = np.asarray([[[1.0, 3.0], [3.0, 5.0]]], dtype=np.float32)
    mean, std = safe_mean_std(values)
    normalized = normalize_state(values, mean.squeeze(0).squeeze(0), std.squeeze(0).squeeze(0))
    assert normalized.shape == values.shape
    assert np.isfinite(normalized).all()
