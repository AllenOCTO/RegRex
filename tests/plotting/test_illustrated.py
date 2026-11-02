"""Rex margin helpers: the character and note stay beside the data, never over it."""

import matplotlib.pyplot as plt
import pytest

from regrex.plotting import REX_POSES, add_margin_note, add_rex, illustrated_style, pixel_font, rex_image
from regrex.plotting.illustrated import PIXEL_FONT

plt.switch_backend("Agg")


@pytest.mark.parametrize("pose", list(REX_POSES))
def test_every_pose_is_packaged(pose):
    assert rex_image(pose).is_file()


def test_unknown_pose_names_the_choices():
    with pytest.raises(ValueError, match="guide, guitar"):
        rex_image("dancing")


def test_pixel_font_is_packaged_with_its_licence():
    assert PIXEL_FONT.is_file()
    assert (PIXEL_FONT.parent / "OFL-PressStart2P.txt").is_file()
    font = pixel_font(8)
    assert font.get_file().endswith("PressStart2P-Regular.ttf")
    assert font.get_size() == 8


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
    assert added[0].texts[0].get_text() == "RegRex"
    assert added[0].texts[0].get_fontproperties().get_file().endswith("PressStart2P-Regular.ttf")
    plt.close(fig)


@pytest.mark.parametrize("pose", ["guitar", "samples"])
def test_other_poses_keep_their_aspect_and_can_drop_the_label(pose):
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.plot([0, 1], [0, 1])
    (image_ax,) = add_rex(fig, pose=pose, label=None)
    fig.canvas.draw()
    assert not image_ax.texts
    pixels = image_ax.images[0].get_array()
    box = image_ax.get_position()
    fig_width, fig_height = fig.get_size_inches()
    drawn_aspect = (box.width * fig_width) / (box.height * fig_height)
    assert drawn_aspect == pytest.approx(pixels.shape[1] / pixels.shape[0], rel=0.02)
    assert image_ax.get_tightbbox(fig.canvas.get_renderer()).x0 >= ax.get_tightbbox(fig.canvas.get_renderer()).x1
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
