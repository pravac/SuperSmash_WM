import numpy as np

from src.stats import best_of, bootstrap, paired


def test_bootstrap_interval_contains_mean_and_shrinks_with_more_items():
    rng = np.random.default_rng(1)
    small = bootstrap(rng.normal(10, 2, size=50), samples=2000)
    large = bootstrap(rng.normal(10, 2, size=5000), samples=2000)
    assert small["low"] < small["mean"] < small["high"]
    assert (large["high"] - large["low"]) < (small["high"] - small["low"])
    assert abs(large["mean"] - 10) < 0.2


def test_seed_variation_widens_the_interval():
    rng = np.random.default_rng(2)
    items = rng.normal(5, 1, size=400)
    same = bootstrap(np.stack([items, items, items]), samples=2000)
    spread = bootstrap(np.stack([items - 1, items, items + 1]), samples=2000)
    assert (spread["high"] - spread["low"]) > (same["high"] - same["low"])
    assert same["seeds"] == 3 and same["items"] == 400


def test_paired_comparison_detects_a_consistent_small_gain():
    rng = np.random.default_rng(3)
    a = rng.normal(20, 8, size=300)  # big per-item variation...
    b = a * 0.95  # ...but b is always 5% better
    result = paired(a, b, samples=2000)
    assert 4.9 < result["uplift"] < 5.1
    assert result["uplift_low"] > 0 and result["p_value"] < 0.01
    same = paired(a, a.copy(), samples=2000)
    assert same["difference"] == 0 and same["p_value"] == 1.0


def test_best_of_picks_lowest_error_per_item():
    assert best_of([1.0, 5.0], [2.0, 3.0]).tolist() == [[1.0, 3.0]]
