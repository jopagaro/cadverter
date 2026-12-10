"""The picture of a part that the model is shown (picture.py)."""
import io

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from cadvert.build import build_part  # noqa: E402
from cadvert.picture import part_png  # noqa: E402
from cadvert.viewmesh import build_view_mesh  # noqa: E402

TOWER = {"name": "Tower", "steps": [
    {"op": "box", "size": [40, 40, 10]},
    {"op": "cylinder", "diameter": 10, "height": 60, "base": [12, 0, 0]}]}


def picture(recipe, width=1000):
    png = part_png(build_view_mesh(build_part(recipe).shape), width)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)


def covered(image):
    """Where something is drawn: darker than paper."""
    return image.sum(axis=2) < 3 * 240


def test_every_view_shows_the_part():
    image = picture(TOWER)
    assert image.shape[1] == 1000
    views = [image[40:320, 10:490], image[40:320, 510:990]]
    views += [image[400:570, 250 * k + 10:250 * k + 240] for k in range(4)]
    for view in views:
        assert covered(view).mean() > 0.05


def test_views_are_the_right_way_up_and_round():
    front = covered(picture(TOWER)[385:575, 10:240])
    upper = front[: len(front) // 2]                        # only the cylinder reaches the upper half
    columns = np.flatnonzero(upper[60:].any(axis=0))
    middle = np.flatnonzero(front.any(axis=0)).mean()
    assert columns.mean() > middle                          # and it stands right of centre, at +X


def test_a_hidden_shape_stays_hidden():
    """A ball inside a box can't be seen: the picture is the box's own, but for the view cut open."""
    box = {"name": "b", "steps": [{"op": "box", "size": [30, 30, 30]}]}
    hollow = {"name": "b", "steps": [*box["steps"], {"op": "sphere", "diameter": 20, "center": [0, 0, 15], "mode": "cut"}]}
    change = np.abs(picture(box) - picture(hollow))
    change = change[:, :, 0]
    assert change[:360].mean() < 0.1 and change[360:, :750].mean() < 0.1
    assert change[360:, 750:].mean() > 5


def test_a_cut_goes_where_it_is_asked_and_shows_large():
    """A pocket at one end is seen only by a cut through it."""
    solid = {"op": "box", "size": [60, 20, 20]}
    pocket = {"op": "box", "size": [10, 10, 10], "center": [20, 0, 10], "mode": "cut"}

    def change(cut):
        def large(steps):
            mesh = build_view_mesh(build_part({"name": "b", "steps": steps}).shape)
            image = np.asarray(Image.open(io.BytesIO(part_png(mesh, 1000, cut))).convert("RGB")).astype(int)
            return image[30:350, 510:990]
        return np.abs(large([solid]) - large([solid, pocket])).mean()

    assert change(("x", 20.0)) > 5
    assert change(("x", -20.0)) < 0.1
