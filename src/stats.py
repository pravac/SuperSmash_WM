"""Bootstrap confidence intervals for the paper's error bars.

Every world model is scored on the same test replays (and every long-horizon run on the same clips),
so comparisons are paired: a bootstrap sample picks one set of replays and applies it to every model.
With several training seeds, seeds are resampled too (a two-level bootstrap, as in Agarwal et al.,
2021), so the interval covers both test-set and training-seed variation.

Inputs are arrays shaped [seeds, items] (items = replays or clips); a single run is [1, items].
"""

from __future__ import annotations

import numpy as np

SAMPLES = 10_000
LEVEL = 95.0


def _indices(rng, size: int, samples: int) -> np.ndarray:
    return rng.integers(0, size, size=(samples, size))


def _resampled_means(values: np.ndarray, seed_index: np.ndarray, item_index: np.ndarray) -> np.ndarray:
    """Mean over resampled seeds and items for each bootstrap sample: [samples]."""
    per_seed = values.mean(axis=0) if values.shape[0] == 1 else None
    if per_seed is not None:  # one seed: only items vary
        return per_seed[item_index].mean(axis=1)
    picked = values[seed_index]  # [samples, seeds, items]
    return np.take_along_axis(picked, item_index[:, None, :].repeat(picked.shape[1], axis=1), axis=2).mean(axis=(1, 2))


def bootstrap(values, samples: int = SAMPLES, level: float = LEVEL, seed: int = 0, statistic=None) -> dict:
    """Mean and percentile interval. `values` is [seeds, items] (or [items] for one run)."""
    values = np.atleast_2d(np.asarray(values, dtype=float))
    rng = np.random.default_rng(seed)
    seed_index = _indices(rng, values.shape[0], samples)
    item_index = _indices(rng, values.shape[1], samples)
    draws = _resampled_means(values, seed_index, item_index)
    point = values.mean()
    if statistic is not None:
        draws, point = statistic(draws), statistic(np.array([point]))[0]
    low, high = np.percentile(draws, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"mean": float(point), "low": float(low), "high": float(high), "seeds": values.shape[0],
            "items": values.shape[1]}


def paired(a, b, samples: int = SAMPLES, level: float = LEVEL, seed: int = 0) -> dict:
    """Compare two models on the same items: mean(a) - mean(b), its interval, the uplift of b over a
    (100 * (a - b) / a, positive when b has lower error) with its interval, and a two-sided bootstrap
    p-value for "no difference". Seeds of a and b are resampled independently; items jointly."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if a.shape[1] != b.shape[1]:
        raise ValueError("paired comparison needs the same items for both models")
    rng = np.random.default_rng(seed)
    items = _indices(rng, a.shape[1], samples)
    draws_a = _resampled_means(a, _indices(rng, a.shape[0], samples), items)
    draws_b = _resampled_means(b, _indices(rng, b.shape[0], samples), items)
    difference = draws_a - draws_b
    uplift = 100.0 * difference / draws_a
    tail = (100 - level) / 2
    mean_a, mean_b = a.mean(), b.mean()
    p_value = 2 * min((difference <= 0).mean(), (difference >= 0).mean())
    return {
        "difference": float(mean_a - mean_b),
        "difference_low": float(np.percentile(difference, tail)),
        "difference_high": float(np.percentile(difference, 100 - tail)),
        "uplift": float(100.0 * (mean_a - mean_b) / mean_a),
        "uplift_low": float(np.percentile(uplift, tail)),
        "uplift_high": float(np.percentile(uplift, 100 - tail)),
        "p_value": float(min(1.0, max(p_value, 1.0 / samples))),
    }


def best_of(*arrays) -> np.ndarray:
    """Element-wise best (lowest error) baseline per item, e.g. min(copy-last, constant-velocity)."""
    return np.minimum.reduce([np.atleast_2d(np.asarray(a, dtype=float)) for a in arrays])


def format_ci(result: dict, digits: int = 2) -> str:
    """'15.07 [14.62, 15.53]'"""
    return f"{result['mean']:.{digits}f} [{result['low']:.{digits}f}, {result['high']:.{digits}f}]"
