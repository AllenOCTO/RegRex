"""Tests for human-readable generation bound artifacts."""

import pytest

from regrex.generating.bounds import load_track_bounds


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        (".yaml", "track_A: 1.5\ntrack_B: 2.5\n"),
        (".json", '{"track_A": 1.5, "track_B": 2.5}'),
        (".tsv", "track_name\tupper_bound\ntrack_A\t1.5\ntrack_B\t2.5\n"),
    ],
)
def test_load_track_bounds_supports_human_readable_formats(tmp_path, suffix: str, content: str) -> None:
    path = tmp_path / f"bounds{suffix}"
    path.write_text(content)

    bounds = load_track_bounds(path)

    assert bounds == {"track_A": 1.5, "track_B": 2.5}


def test_load_track_bounds_rejects_duplicate_tsv_names(tmp_path) -> None:
    path = tmp_path / "bounds.tsv"
    path.write_text("track_name\tupper_bound\ntrack_A\t1.0\ntrack_A\t2.0\n")

    with pytest.raises(ValueError, match="duplicate track"):
        load_track_bounds(path)
