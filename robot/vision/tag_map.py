"""Tag map: loads tag poses from YAML and gives each tag's world corner coordinates.

Each tag is a vertical square. Its pose is the center of the black square
(x, y, z) and yaw, the direction its face points in the world xy plane.

Corner order matches pupil-apriltags: counter-clockwise as seen in the image,
starting at the tag's bottom-left. Seen from in front of the tag:
    3 ---- 2
    |      |
    0 ---- 1
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Tag:
    """One tag's world pose.

    Attributes:
        id: Tag ID.
        x, y, z: Center of the black square in world frame (m).
        yaw: Direction the tag face points, CCW from world +x (rad).
    """

    id: int
    x: float
    y: float
    z: float
    yaw: float


class TagMap:
    """World poses of every tag, plus corner and normal lookups."""

    def __init__(self, tags, tag_size, family="tag36h11"):
        self.tags = {t.id: t for t in tags}
        self.tag_size = tag_size
        self.family = family
        if len(self.tags) != len(tags):
            raise ValueError("duplicate tag IDs")

    @classmethod
    def from_yaml(cls, path):
        data = yaml.safe_load(Path(path).read_text())
        tags = [Tag(int(t["id"]), float(t["x"]), float(t["y"]), float(t["z"]), float(t["yaw"]))
                for t in data["tags"]]
        return cls(tags, float(data["tag_size"]), data.get("family", "tag36h11"))

    @property
    def ids(self):
        return sorted(self.tags)

    def center(self, tag_id):
        """Center of the black square in world frame, shape (3,)."""
        t = self.tags[tag_id]
        return np.array([t.x, t.y, t.z])

    def normal(self, tag_id):
        """Unit vector the tag face points along, shape (3,)."""
        yaw = self.tags[tag_id].yaw
        return np.array([math.cos(yaw), math.sin(yaw), 0.0])

    def right(self, tag_id):
        """Unit vector pointing to the right for someone facing the tag, shape (3,)."""
        yaw = self.tags[tag_id].yaw
        return np.array([-math.sin(yaw), math.cos(yaw), 0.0])

    def corners(self, tag_id):
        """Black-square corners in world frame, shape (4, 3), in pupil-apriltags order."""
        c = self.center(tag_id)
        r = self.right(tag_id) * self.tag_size / 2
        u = np.array([0.0, 0.0, self.tag_size / 2])
        return np.array([c - r - u, c + r - u, c + r + u, c - r + u])
