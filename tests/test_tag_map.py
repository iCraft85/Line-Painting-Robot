"""Tests for robot/vision/tag_map.py against the placeholder layout."""

from pathlib import Path

import numpy as np
import pytest

from robot.vision.tag_map import TagMap

LAYOUT = Path(__file__).parents[1] / "config" / "sim" / "tags_placeholder.yaml"
FIELD_CENTER = np.array([2.0, 2.0, 0.15])


@pytest.fixture(scope="module")
def tag_map():
    return TagMap.from_yaml(LAYOUT)


def test_sixteen_tags(tag_map):
    assert tag_map.ids == list(range(16))


def test_tags_face_into_field(tag_map):
    for i in tag_map.ids:
        to_center = FIELD_CENTER - tag_map.center(i)
        assert tag_map.normal(i) @ to_center > 0, f"tag {i} faces away from the field"


def test_corners_shape_and_size(tag_map):
    c = tag_map.corners(0)
    assert c.shape == (4, 3)
    edges = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    assert np.allclose(edges, tag_map.tag_size)


def test_corners_lie_in_tag_plane(tag_map):
    for i in tag_map.ids:
        offsets = tag_map.corners(i) - tag_map.center(i)
        assert np.allclose(offsets @ tag_map.normal(i), 0)


def test_corner_order_seen_from_front(tag_map):
    # From in front: 0 bottom-left, 1 bottom-right, 2 top-right, 3 top-left.
    for i in tag_map.ids:
        c = tag_map.corners(i)
        right = tag_map.right(i)
        assert c[0, 2] < c[3, 2] and c[1, 2] < c[2, 2]    # 0, 1 below 3, 2
        assert (c[1] - c[0]) @ right > 0                    # 1 right of 0
        assert (c[2] - c[3]) @ right > 0                    # 2 right of 3


def test_right_is_perpendicular_to_normal(tag_map):
    for i in tag_map.ids:
        assert abs(tag_map.right(i) @ tag_map.normal(i)) < 1e-12


def test_duplicate_ids_rejected(tag_map):
    t = tag_map.tags[0]
    with pytest.raises(ValueError):
        TagMap([t, t], 0.16)
