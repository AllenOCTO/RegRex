"""Rex margin helpers: the character and note stay beside the data, never over it."""

import matplotlib.pyplot as plt
import pytest

from regrex.plotting import add_margin_note, add_rex, illustrated_style
from regrex.plotting.illustrated import REX_IMAGE

plt.switch_backend("Agg")


def test_rex_image_is_packaged():
    assert REX_IMAGE.is_file()


def test_add_rex_keeps_the_character_and_note_outside_the_data_axes():
    with illustrated_style():
        fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([0, 1], [0, 1], label="trend")
    ax.set_xlabel("x")
    added = add_rex(fig, note="Read the slope, not the wobble.")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    data_box = ax.get_tightbbox(renderer)
    assert len(added) == 2
    for extra in added:
        assert extra.get_tightbbox(renderer).x0 >= data_box.x1
    assert added[1].texts[0].get_text().replace("\n", " ") == "Read the slope, not the wobble."
    assert added[0].images, "Rex is drawn as an image"
    plt.close(fig)


def test_left_strip_and_note_only():
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([0, 1], [1, 0])
    note_ax = add_margin_note(fig, "Left-hand note", side="left", width=0.2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert note_ax.get_tightbbox(renderer).x1 <= ax.get_tightbbox(renderer).x0
    plt.close(fig)


@pytest.mark.parametrize("kwargs", [{"side": "top"}, {"width": 0.9}, {"width": 0.01}])
def test_add_rex_validates_side_and_width(kwargs):
    fig, _ = plt.subplots()
    with pytest.raises(ValueError):
        add_rex(fig, **kwargs)
    plt.close(fig)
