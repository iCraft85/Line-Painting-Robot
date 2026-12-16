"""Tag map: world pose of every known tag, built at runtime from what the robot sees.

The world frame is the chassis pose at startup. Tags are added by fitting one pose
to many observations (observe), so tag positions never need to be measured.

A small or far tag seen by one camera has two poses that fit its corners almost
equally well (mirror-image tilts). Fitting every observation of a tag at once, from
both cameras and several frames, picks the right one.

Each tag is a vertical square. Its pose is the center of the black square
(x, y, z) and yaw, the direction its face points in the world xy plane.
Tag frame: x right (seen from the front), y up, z out of the face.

Corner order matches pupil-apriltags: counter-clockwise as seen in the image,
starting at the tag's bottom-left. Seen from in front of the tag:
    3 ---- 2
    |      |
    0 ---- 1
"""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from robot.geometry import invert, least_squares, make_transform, transform_points, wrap_angle

REFINE_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-12)
LEAN_PRIOR = math.radians(15)   # a tag's lean is kept near upright unless sightings show this much


@dataclass(frozen=True)
class Tag:
    """One tag's world pose: center of the black square (m), facing direction (rad), and lean
    (rad, positive = top tipped back, face pointing up; 0 = upright)."""

    id: int
    x: float
    y: float
    z: float
    yaw: float
    lean: float = 0.0


def local_corners(tag_size):
    """Black-square corners in the tag frame, shape (4, 3), pupil-apriltags order."""
    s = tag_size / 2
    return np.array([[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]])


def tag_candidates(corners, model, tag_size):
    """Possible T_cam_tag (4x4) for one tag's pixel corners, best fit first (1 or 2 of them).

    IPPE solves a flat square in closed form and returns both mirror solutions.
    It works on undistorted points, which OpenCV only approximates, so each is
    polished with an LM step on raw pixels.
    """
    obj, img = local_corners(tag_size), np.asarray(corners, dtype=np.float64)
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, model.K, model.dist, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    out = []
    for r, t in zip(rvecs, tvecs):
        r, t = cv2.solvePnPRefineLM(obj, img, model.K, model.dist, r, t, REFINE_CRITERIA)
        proj, _ = cv2.projectPoints(obj, r, t, model.K, model.dist)
        T = make_transform(cv2.Rodrigues(r)[0], t.ravel())
        if np.isfinite(T).all():   # degenerate corners can give NaN poses
            out.append((float(np.sum((proj.reshape(-1, 2) - img) ** 2)), T))
    return [T for _, T in sorted(out, key=lambda c: c[0])]


def solve_tag(det, model, tag_size):
    """Best-fitting T_cam_tag for one detection, or None."""
    c = tag_candidates(det.corners, model, tag_size)
    return c[0] if c else None


def reproj_limit(corners, min_px, tag_frac):
    """Allowed RMS reprojection error for tag corners (N, 4, 2) or (4, 2): min_px, or tag_frac of
    the median tag width in pixels if larger. A fixed pixel limit would reject close tags for
    errors that are small in centimeters (1 cm at 40 cm is ~11 px, at 3 m ~1.5 px)."""
    c = np.asarray(corners, dtype=float).reshape(-1, 4, 2)
    width = np.median(np.linalg.norm(c - np.roll(c, -1, axis=1), axis=2))
    return max(min_px, tag_frac * width)


def tag_transform(x, y, z, yaw, lean=0.0):
    """T_world_tag: x right, y up, z out of the face. Upright when lean = 0; lean tips the top
    back (rotation about the tag's own horizontal x axis), so the face points up by lean."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[-s, 0.0, c], [c, 0.0, s], [0.0, 1.0, 0.0]])
    if lean:
        cl, sl = math.cos(lean), math.sin(lean)
        R = R @ np.array([[1.0, 0.0, 0.0], [0.0, cl, sl], [0.0, -sl, cl]])
    return make_transform(R, [x, y, z])


def tag_params(T_world_tag):
    """(x, y, z, yaw) of a tag pose, yaw from the face normal."""
    n = T_world_tag[:3, 2]
    return (*T_world_tag[:3, 3], math.atan2(n[1], n[0]))


def tag_lean(T_world_tag):
    """How far the face points up from horizontal (rad): the tag's lean."""
    return math.asin(max(-1.0, min(1.0, float(T_world_tag[2, 2]))))


@dataclass
class FitStatus:
    """Latest fit of an unmapped tag, so you can see why it isn't mapped yet."""

    sightings: int
    pos_std: float   # m, from the fit; shrinks with more and better-spread sightings
    yaw_std: float   # rad
    rms_px: float
    rms_limit_px: float   # how much disagreement is allowed for this tag's size in the image


class TagMap:
    """Known tags plus sightings of tags not yet added.

    An unmapped tag is refitted every refit_every sightings and added once its
    position std is under max_pos_std and its yaw std under max_yaw_std. Far tags
    simply need more sightings, or sightings from more than one place. Sightings
    should only be recorded while the robot's own pose is well known (the caller's job).
    """

    def __init__(self, tag_size, tags=(), family="tag36h11", max_pos_std=0.02,
                 max_yaw_std=math.radians(5), refit_every=10, max_rms_px=3.0, rms_tag_frac=0.06):
        self.tag_size = tag_size
        self.family = family
        self.max_pos_std = max_pos_std
        self.max_yaw_std = max_yaw_std
        self.refit_every = refit_every
        self.max_rms_px = max_rms_px
        self.rms_tag_frac = rms_tag_frac   # close tags magnify small calibration errors, so allow this
                                           # fraction of the tag's width in pixels when that is larger
        self.tags = {}
        self.pending = {}   # tag_id -> FitStatus of its latest fit
        self.last_added = None   # details of the newest tag added, for logging
        self._sightings = {}   # tag_id -> list of (T_world_cam, model, corners (4, 2))
        for t in tags:
            self.add(t)

    @classmethod
    def from_yaml(cls, path):
        """Fixed map from a YAML file. Used by the simulator for ground truth."""
        data = yaml.safe_load(Path(path).read_text())
        tags = [Tag(int(t["id"]), float(t["x"]), float(t["y"]), float(t["z"]), float(t["yaw"]),
                    float(t.get("lean", 0.0))) for t in data.get("tags") or []]
        return cls(float(data["tag_size"]), tags, data.get("family", "tag36h11"))

    def add(self, tag):
        if tag.id in self.tags:
            raise ValueError(f"tag {tag.id} already in map")
        self.tags[tag.id] = tag

    def __contains__(self, tag_id):
        return tag_id in self.tags

    def __len__(self):
        return len(self.tags)

    @property
    def ids(self):
        return sorted(self.tags)

    # Mapping

    def observe(self, tag_id, corners, model, T_world_chassis, fit=True):
        """Record one sighting of an unmapped tag: pixel corners in camera `model` with the
        chassis at T_world_chassis.

        With fit=True the tag is refitted every refit_every sightings and added if good enough.
        Returns True if the tag was added.
        """
        if tag_id in self.tags:
            return False
        obs = self._sightings.setdefault(tag_id, [])
        obs.append((T_world_chassis @ model.T_chassis_cam, model, np.asarray(corners, dtype=float)))
        if len(obs) > 400:
            del obs[::2]   # thin out, keeping the spread over time
        if fit and len(obs) % self.refit_every == 0:
            return self.try_add(tag_id)
        return False

    def try_add(self, tag_id):
        """Fit a pending tag from all its sightings; add it if precise enough. Returns True if added."""
        obs = self._sightings.get(tag_id)
        if not obs or len(obs) < 3:
            return False
        result = self._fit(obs)
        if result is None:
            return False
        params, status = result
        self.pending[tag_id] = status
        if status.rms_px > status.rms_limit_px:
            self._sightings[tag_id] = obs[-20:]   # sightings disagree; keep only the newest
            return False
        if status.pos_std > self.max_pos_std or status.yaw_std > self.max_yaw_std:
            return False
        self.add(Tag(tag_id, *(float(v) for v in params[:3]), wrap_angle(float(params[3])), float(params[4])))
        # For the map log: how the fit went, and where the sightings came from.
        cams = np.array([o[0][:3, 3] for o in obs])
        fwd = np.array([math.atan2(o[0][1, 2], o[0][0, 2]) for o in obs])   # camera viewing direction
        self.last_added = dict(status=status, cam_spread=float(np.ptp(cams[:, :2], axis=0).max()),
                               view_spread=float(np.ptp(np.unwrap(fwd))),
                               cameras=sorted({o[1].camera_id for o in obs}))
        del self._sightings[tag_id], self.pending[tag_id]
        return True

    def try_add_all(self):
        """try_add on every pending tag. Returns the IDs added."""
        return [i for i in list(self._sightings) if self.try_add(i)]

    def _fit(self, obs, max_obs=60, independent=15):
        """Least-squares tag pose (x, y, z, yaw, lean) over sightings, with its uncertainty.

        Lean has a weak prior toward upright (LEAN_PRIOR), so far tags, whose lean barely shows,
        stay upright, while near tags propped against something get their real lean.

        Sightings from the same spot share most of their error (lighting, blur, the
        robot's pose), so the covariance treats them as at most `independent` samples.
        """
        total = len(obs)
        obs = [obs[k] for k in np.linspace(0, len(obs) - 1, min(len(obs), max_obs)).astype(int)]
        T_cw = np.array([invert(o[0]) for o in obs])
        R, t = T_cw[:, :3, :3], T_cw[:, :3, 3]
        px = np.array([o[2] for o in obs])
        by_model = {}
        for k, o in enumerate(obs):
            by_model.setdefault(id(o[1]), (o[1], []))[1].append(k)
        local = local_corners(self.tag_size)

        def residuals(p):
            world = transform_points(tag_transform(*p), local)
            pts = np.einsum("nij,kj->nki", R, world) + t[:, None, :]   # (n, 4, 3) in each camera
            if (pts[:, :, 2] < 0.05).any():
                return None
            res = np.empty_like(px)
            for model, idx in by_model.values():
                res[idx] = model.project(pts[idx].reshape(-1, 3)).reshape(-1, 4, 2)
            return np.append((res - px).ravel(), p[4] / LEAN_PRIOR)   # prior: about 1 px per LEAN_PRIOR

        # Start from each mirror solution: median position, median yaw of that solution.
        cands = [c for c in ([tag_params(o[0] @ T) for T in tag_candidates(o[2], o[1], self.tag_size)]
                             for o in obs) if c]
        if not cands:
            return None
        xyz = np.median([c[0][:3] for c in cands], axis=0)
        lean0 = float(np.median([tag_lean(o[0] @ T) for o in obs
                                 for T in tag_candidates(o[2], o[1], self.tag_size)[:1]]))
        lean0 = max(-0.6, min(0.6, lean0))
        best = None
        for k in (0, 1):
            yaws = [c[k][3] for c in cands if len(c) > k]
            if not yaws:
                continue
            yaw = yaws[0] + float(np.median([wrap_angle(v - yaws[0]) for v in yaws]))
            p, r, J = least_squares(residuals, [*xyz, yaw, lean0])
            if J is not None and (best is None or r @ r < best[1] @ best[1]):
                best = (p, r, J)
        if best is None:
            return None
        p, r, J = best

        r = r[:-1]   # corner residuals only, without the lean prior
        sigma2 = max(r @ r / max(r.size - 5, 1), 0.3 ** 2)   # px^2, from the fit itself
        cov = sigma2 * np.linalg.pinv(J.T @ J) * max(1.0, len(obs) / independent)
        pos_std = math.sqrt(cov[0, 0] + cov[1, 1])
        yaw_std = math.sqrt(cov[3, 3])
        rms = float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1))))
        limit = reproj_limit(px, self.max_rms_px, self.rms_tag_frac)
        return p, FitStatus(total, pos_std, yaw_std, rms, limit)

    # Lookups

    def transform(self, tag_id):
        """T_world_tag, 4x4."""
        t = self.tags[tag_id]
        return tag_transform(t.x, t.y, t.z, t.yaw, t.lean)

    def center(self, tag_id):
        t = self.tags[tag_id]
        return np.array([t.x, t.y, t.z])

    def normal(self, tag_id):
        """Unit vector the tag face points along."""
        yaw = self.tags[tag_id].yaw
        return np.array([math.cos(yaw), math.sin(yaw), 0.0])

    def right(self, tag_id):
        """Unit vector pointing right for someone facing the tag."""
        yaw = self.tags[tag_id].yaw
        return np.array([-math.sin(yaw), math.cos(yaw), 0.0])

    def corners(self, tag_id):
        """Black-square corners in world frame, shape (4, 3), pupil-apriltags order."""
        return transform_points(self.transform(tag_id), local_corners(self.tag_size))
