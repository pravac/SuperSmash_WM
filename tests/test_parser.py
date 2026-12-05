from pathlib import Path

import numpy as np

from src.parser import enum_value, parse_replay


RAW_REPLAY = Path("data/raw/BOWSER/10_23_35 Bowser + Peach (BF).slp")


def test_replay_parser_smoke():
    parsed = parse_replay(RAW_REPLAY)
    assert parsed is not None

    assert parsed["state"].ndim == 3
    assert parsed["state"].shape[1:] == (2, 12)
    assert parsed["action"].shape == (parsed["state"].shape[0], 2)
    assert parsed["input"].shape == (parsed["state"].shape[0], 2, 12)
    assert parsed["character"].shape == (2,)
    assert parsed["stage"].item() == 31
    assert np.all(np.isfinite(parsed["state"][:, :, :12]))


def test_enum_value_handles_integer_flags():
    assert enum_value(2) == 2
