"""AprilTags: transforms, the tag map, and the robot pose from the tags in view.

Frames: T_a_b maps points from frame b into frame a, so T_a_c = T_a_b @ T_b_c.
    world    where the chassis was at startup: x forward, y left, z up
    chassis  middle of the drive axle, same axes
    camera   OpenCV: x right, y down, z out of the lens
    tag      x right seen from the front, y up, z out of the face
Units: m, rad. Headings are CCW positive in (-pi, pi].

Tag positions are never measured. Each tag is fitted to many sightings (TagMap.observe), because
a small or far tag in one image fits two mirror-image poses almost equally well.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

REFINE_PIXEL_SIGMA = 2.0         # px: refine() trusts tag corners this much. Calibration errors repeat, so more than the noise
REFINE_TILT_SIGMA = math.radians(1)   # ... and assumes the cameras are mounted within about this of the config
LEAN_PRIOR = math.radians(15)   # tags are taken as upright unless sightings show about this much lean
AMBIGUITY = 2.0                 # a second fit within this factor of the best one's cost is a mirror pose


# Transforms

def wrap_angle(a):
    """Wrap to (-pi, pi]."""
    w = (a + math.pi) % (2 * math.pi) - math.pi
    return math.pi if w == -math.pi else w


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def pose_to_transform(x, y, z=0.0, roll=0.0, pitch=0.0, yaw=0.0):
    """4x4 from a position and R = Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a), math.sin(a)) for a in (roll, pitch, yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return make_transform(Rz @ Ry @ Rx, [x, y, z])


def camera_mount_transform(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    """T_chassis_cam. Positive yaw looks left, positive pitch looks down, roll is about the lens axis."""
    optical = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # lens axes in chassis axes
    return pose_to_transform(x, y, z, roll, pitch, yaw) @ make_transform(optical, [0, 0, 0])


def invert(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def transform_points(T, pts):
    """Apply T to points (N, 3)."""
    return np.asarray(pts, dtype=float) @ T[:3, :3].T + T[:3, 3]


def to_planar(T):
    """(x, y, heading) of a 4x4."""
    return float(T[0, 3]), float(T[1, 3]), wrap_angle(math.atan2(T[1, 0], T[0, 0]))


# Least squares

def _jacobian(fun, x, r0, eps=1e-6):
    J = np.empty((r0.size, x.size))
    for k in range(x.size):
        step = np.zeros(x.size)
        step[k] = eps
        r = fun(x + step)
        if r is None:
            return None
        J[:, k] = (r - r0) / eps
    return J


def least_squares(fun, x0, max_iters=30, jacobian=_jacobian):
    """Levenberg-Marquardt on |fun(x)|^2. fun returns residuals, or None where x is invalid.
    Returns (x, residuals, jacobian); jacobian is None if it can't be evaluated."""
    x = np.asarray(x0, dtype=float)
    r = fun(x)
    if r is None:
        return x, None, None
    cost, lam = r @ r, 1e-3
    for _ in range(max_iters):
        J = jacobian(fun, x, r)
        if J is None:
            return x, r, None
        A, g = J.T @ J, J.T @ r
        improved = False
        while lam < 1e8 and not improved:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            rc = fun(x + step)
            if rc is not None and rc @ rc < cost:
                x, r, cost = x + step, rc, rc @ rc
                lam, improved = max(lam / 10, 1e-12), True
            else:
                lam *= 10
        if not improved or np.abs(step).max() < 1e-7:
            break
    return x, r, jacobian(fun, x, r)


# One tag

@dataclass(frozen=True, eq=False)
class TagDetection:
    """One tag in one image. corners: raw pixels (4, 2), from the tag's bottom-left, counter-clockwise."""
    t: float          # capture time, time.monotonic()
    camera_id: str
    tag_id: int
    corners: np.ndarray


@dataclass(frozen=True)
class Tag:
    """World pose: centre (m), facing direction (rad), lean (rad, positive = top tipped back)."""
    id: int
    x: float
    y: float
    z: float
    yaw: float
    lean: float = 0.0


def local_corners(tag_size):
    """Black-square corners in the tag frame (4, 3), in detector order."""
    s = tag_size / 2
    return np.array([[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]])


def tag_transform(x, y, z, yaw, lean=0.0):
    """T_world_tag."""
    c, s, cl, sl = math.cos(yaw), math.sin(yaw), math.cos(lean), math.sin(lean)
    upright = np.array([[-s, 0.0, c], [c, 0.0, s], [0.0, 1.0, 0.0]])
    return make_transform(upright @ np.array([[1.0, 0.0, 0.0], [0.0, cl, sl], [0.0, -sl, cl]]), [x, y, z])


def tag_params(T_world_tag):
    """(x, y, z, yaw, lean) of a tag pose."""
    n = T_world_tag[:3, 2]
    return (*T_world_tag[:3, 3], math.atan2(n[1], n[0]), math.asin(max(-1.0, min(1.0, float(n[2])))))


def tag_candidates(corners, model, tag_size):
    """Possible T_cam_tag for one detection, best fit first: up to two, a mirror pair."""
    obj, img = local_corners(tag_size), np.asarray(corners, dtype=np.float64)
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, model.K, model.dist, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-12)
    out = []
    for r, t in zip(rvecs, tvecs):   # IPPE only approximates the lens, so polish on raw pixels
        r, t = cv2.solvePnPRefineLM(obj, img, model.K, model.dist, r, t, criteria)
        proj, _ = cv2.projectPoints(obj, r, t, model.K, model.dist)
        T = make_transform(cv2.Rodrigues(r)[0], t.ravel())
        if np.isfinite(T).all():
            out.append((float(np.sum((proj.reshape(-1, 2) - img) ** 2)), T))
    return [T for _, T in sorted(out, key=lambda c: c[0])]


def edge_lengths(corners):
    """Side lengths in pixels, of corners (..., 4, 2)."""
    return np.linalg.norm(corners - np.roll(corners, -1, axis=-2), axis=-1)


def reproj_limit(corners, min_px, tag_frac):
    """Allowed RMS corner error (px): min_px, or tag_frac of the tag's width if larger. The same
    centimetre error is far more pixels on a close tag."""
    return max(min_px, tag_frac * np.median(edge_lengths(np.asarray(corners, dtype=float).reshape(-1, 4, 2))))


# The map

@dataclass
class FitStatus:
    """Latest fit of an unmapped tag: why it isn't on the map yet."""
    pos_std: float
    yaw_std: float
    rms_px: float
    rms_limit_px: float


class TagMap:
    """Known tags, plus sightings of tags that aren't precise enough to add yet."""

    REFIT_EVERY = 10   # sightings

    def __init__(self, tag_size, tags=(), max_pos_std=0.02, max_yaw_std=math.radians(5), max_rms_px=3.0,
                 rms_tag_frac=0.06):
        self.tag_size = tag_size
        self.max_pos_std, self.max_yaw_std = max_pos_std, max_yaw_std
        self.max_rms_px, self.rms_tag_frac = max_rms_px, rms_tag_frac
        self.tags = {t.id: t for t in tags}
        self.pending = {}     # tag id -> FitStatus
        self.sightings = {}   # tag id -> [(T_world_cam, camera model, corners)]

    def __contains__(self, tag_id):
        return tag_id in self.tags

    def __len__(self):
        return len(self.tags)

    @property
    def ids(self):
        return sorted(self.tags)

    def transform(self, tag_id):
        t = self.tags[tag_id]
        return tag_transform(t.x, t.y, t.z, t.yaw, t.lean)

    def corners(self, tag_id):
        """World corners (4, 3)."""
        return transform_points(self.transform(tag_id), local_corners(self.tag_size))

    def observe(self, tag_id, corners, model, T_world_chassis, fit=True):
        """Record a sighting of an unmapped tag. The robot's pose must be well known (caller's job).
        Returns True if that made the tag precise enough to join the map."""
        if tag_id in self.tags:
            return False
        obs = self.sightings.setdefault(tag_id, [])
        obs.append((T_world_chassis @ model.T_chassis_cam, model, np.asarray(corners, dtype=float)))
        if len(obs) > 400:
            del obs[::2]   # thin out, keeping the spread over time
        return fit and len(obs) % self.REFIT_EVERY == 0 and self.try_add(tag_id)

    def try_add(self, tag_id):
        obs = self.sightings.get(tag_id, [])
        result = self._fit(obs) if len(obs) >= 3 else None
        if result is None:
            return False
        p, status = result
        self.pending[tag_id] = status
        if status.rms_px > status.rms_limit_px:
            self.sightings[tag_id] = obs[-20:]   # they disagree: start again from the newest
            return False
        if status.pos_std > self.max_pos_std or status.yaw_std > self.max_yaw_std:
            return False
        x, y, z, yaw, lean = map(float, p)
        self.tags[tag_id] = Tag(tag_id, x, y, z, wrap_angle(yaw), lean)
        del self.sightings[tag_id], self.pending[tag_id]
        return True

    def try_add_all(self):
        return [i for i in list(self.sightings) if self.try_add(i)]

    def _fit(self, obs, max_obs=60, independent=15):
        """One tag pose (x, y, z, yaw, lean) that explains all sightings, and how certain it is.
        Sightings from one spot share most of their error, so they count as at most `independent`."""
        total = len(obs)
        obs = [obs[k] for k in np.linspace(0, total - 1, min(total, max_obs)).astype(int)]
        T_cw = np.array([invert(T) for T, _, _ in obs])
        R, t = T_cw[:, :3, :3], T_cw[:, :3, 3]
        px = np.array([c for _, _, c in obs])
        by_model = {}
        for k, (_, model, _) in enumerate(obs):
            by_model.setdefault(id(model), (model, []))[1].append(k)
        local = local_corners(self.tag_size)

        def residuals(p):
            pts = np.einsum("nij,kj->nki", R, transform_points(tag_transform(*p), local)) + t[:, None, :]
            if (pts[:, :, 2] < 0.05).any():
                return None
            res = np.empty_like(px)
            for model, idx in by_model.values():
                res[idx] = model.project(pts[idx].reshape(-1, 3)).reshape(-1, 4, 2)
            return np.append((res - px).ravel(), p[4] / LEAN_PRIOR)

        # Start from each mirror solution: median position, and the median yaw of that solution.
        cands = [[tag_params(T_wc @ T) for T in tag_candidates(c, model, self.tag_size)] for T_wc, model, c in obs]
        cands = [c for c in cands if c]
        if not cands:
            return None
        xyz = np.median([c[0][:3] for c in cands], axis=0)
        lean = max(-0.6, min(0.6, float(np.median([c[0][4] for c in cands]))))
        best = None
        for k in (0, 1):
            yaws = [c[k][3] for c in cands if len(c) > k]
            if not yaws:
                continue
            yaw = yaws[0] + float(np.median([wrap_angle(v - yaws[0]) for v in yaws]))
            p, r, J = least_squares(residuals, [*xyz, yaw, lean])
            if J is not None and (best is None or r @ r < best[1] @ best[1]):
                best = (p, r, J)
        if best is None:
            return None
        p, r, J = best
        r = r[:-1]   # without the lean prior
        sigma2 = max(r @ r / max(r.size - 5, 1), 0.3 ** 2)
        cov = sigma2 * np.linalg.pinv(J.T @ J) * max(1.0, len(obs) / independent)
        rms = float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1))))
        return p, FitStatus(math.sqrt(cov[0, 0] + cov[1, 1]), math.sqrt(cov[3, 3]), rms,
                            reproj_limit(px, self.max_rms_px, self.rms_tag_frac))


def rough_tag(tag_id, stops, cameras, tag_size):
    """A first guess of a tag that isn't on the map, from where each stop saw it. None if it can't be worked out."""
    guesses = []
    for (x, y, th), _, seen in stops:
        for (c, i), px in seen.items():
            if i == tag_id:
                guesses += [tag_params(pose_to_transform(x, y, yaw=th) @ cameras[c].T_chassis_cam @ T)
                            for T in tag_candidates(px, cameras[c], tag_size)[:1]]
    if not guesses:
        return None
    x, y, z, _, lean = map(float, np.median(guesses, axis=0))
    yaw = guesses[0][3] + float(np.median([wrap_angle(g[3] - guesses[0][3]) for g in guesses]))
    return Tag(tag_id, x, y, z, wrap_angle(yaw), max(-0.6, min(0.6, lean)))


def refine(tag_map, cameras, stops):
    """Fit all tags and all places the robot stood still at together, so errors don't build up from tag to tag.
    Tags that aren't on the map yet are fitted too, starting from rough_tag().
    stops: [(pose, odometry pose, {(camera, tag id): corners})], in order. The first pose stays where it is.
    It also finds how far each camera is tilted from its configured mount, so that doesn't bend the map.
    Returns ({tag id: Tag}, RMS px before, after, {camera: (corrected T_chassis_cam, tilt in deg)},
    {tag id: FitStatus}), or None."""
    ids = {i for _, _, seen in stops for _, i in seen}
    known = {i: tag_map.tags.get(i) or rough_tag(i, stops, cameras, tag_map.tag_size) for i in ids}
    ids = sorted(i for i in ids if known[i] is not None)
    stops = [(pose, odometry, {key: px for key, px in seen.items() if key[1] in ids}) for pose, odometry, seen in stops]
    start, odometry = (np.array([s[k] for s in stops], dtype=float) for k in (0, 1))
    rows = {c: [(k, ids.index(i), px) for k, (_, _, seen) in enumerate(stops) for (cam, i), px in seen.items() if cam == c]
            for c in cameras}
    rows = {c: r for c, r in rows.items() if r}
    if not rows:
        return None
    names = list(rows)
    pixels = np.vstack([px for r in rows.values() for _, _, px in r])
    local, n = local_corners(tag_map.tag_size), 3 * (len(stops) - 1)
    m = n + 5 * len(ids)   # parameters: n for the stops, 5 per tag up to m, then 3 per camera

    def moves(poses):   # from each stop to the next: forward, left, turn
        d, c, s = np.diff(poses, axis=0), np.cos(poses[:-1, 2]), np.sin(poses[:-1, 2])
        return np.column_stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], d[:, 2]])

    driven = moves(odometry)
    sigma = np.column_stack([0.01 + 0.03 * np.hypot(driven[:, 0], driven[:, 1])] * 2 + [np.full(len(driven), 0.005)])

    def pixel_errors(p):
        poses, corners = np.vstack([start[:1], p[:n].reshape(-1, 3)]), [
            transform_points(tag_transform(*t), local) for t in p[n:m].reshape(-1, 5)]
        out = []
        for c, r, tilt in zip(names, rows.values(), p[m:].reshape(-1, 3)):
            R = make_transform(cv2.Rodrigues(tilt)[0], np.zeros(3))
            T = [R @ invert(pose_to_transform(x, y, yaw=th) @ cameras[c].T_chassis_cam) for x, y, th in poses]
            pts = np.vstack([transform_points(T[k], corners[i]) for k, i, _ in r])
            if (pts[:, 2] < 0.05).any():
                return None   # behind the camera
            out.append(cameras[c].project(pts))
        return np.vstack(out) - pixels

    def residuals(p):
        e = pixel_errors(p)
        if e is None:
            return None
        off = moves(np.vstack([start[:1], p[:n].reshape(-1, 3)])) - driven
        off[:, 2] = (off[:, 2] + math.pi) % (2 * math.pi) - math.pi
        return np.concatenate([e.ravel() / REFINE_PIXEL_SIGMA, (off / sigma).ravel(), p[n:m].reshape(-1, 5)[:, 4] / LEAN_PRIOR, p[m:] / REFINE_TILT_SIGMA])

    # Each residual depends on few parameters, so shift many at once. Per shift: which parameter moves each residual
    stop, tag = np.repeat([(k, i) for r in rows.values() for k, i, _ in r], 8, axis=0).T
    camera = np.repeat(np.arange(len(rows)), [8 * len(r) for r in rows.values()])
    edge, lean, tilt = np.repeat(np.arange(len(driven)), 3), np.arange(len(ids)), np.arange(3 * len(rows))
    shifts = []
    for odd in (0, 1):   # neighbouring stops share a residual, so every other one
        k = np.concatenate([np.where(stop % 2 == odd, stop, 0), edge + (edge % 2 != odd), 0 * lean, 0 * tilt])
        shifts += [np.where(k > 0, 3 * (k - 1) + j, -1) for j in range(3)]   # the first stop doesn't move
    for j in range(5):
        shifts.append(np.concatenate([n + 5 * tag + j, 0 * edge - 1, n + 5 * lean + j, 0 * tilt - 1]))
    for j in range(3):
        shifts.append(np.concatenate([m + 3 * camera + j, 0 * edge - 1, 0 * lean - 1, np.where(tilt % 3 == j, m + tilt, -1)]))

    def jacobian(fun, p, r0, eps=1e-6):
        J = np.zeros((r0.size, p.size))
        for column in shifts:
            row, step = np.flatnonzero(column >= 0), np.zeros(p.size)
            step[column[row]] = eps
            r = fun(p + step)
            if r is None:
                return None
            J[row, column[row]] = (r - r0)[row] / eps
        return J

    p0 = np.concatenate([start[1:].ravel(), *[(t.x, t.y, t.z, t.yaw, t.lean) for t in (known[i] for i in ids)],
                         np.zeros(3 * len(rows))])
    if pixel_errors(p0) is None:
        return None
    p, _, J = least_squares(residuals, p0, jacobian=jacobian)
    if J is None:
        return None
    rms = lambda p: float(np.sqrt(np.mean(np.sum(pixel_errors(p) ** 2, axis=1))))
    tags = {i: Tag(i, *map(float, t[:3]), wrap_angle(float(t[3])), float(t[4])) for i, t in zip(ids, p[n:m].reshape(-1, 5))}
    mounts = {c: (cameras[c].T_chassis_cam @ invert(make_transform(cv2.Rodrigues(tilt)[0], np.zeros(3))),
                  math.degrees(np.linalg.norm(tilt))) for c, tilt in zip(names, p[m:].reshape(-1, 3))}
    cov, errors, seen_tag = np.linalg.pinv(J.T @ J), np.sum(pixel_errors(p) ** 2, axis=1), tag[::2]
    # REFINE_PIXEL_SIGMA is cautious, for weighing the corners against the odometry. How certain the tags are follows from
    # how well everything fits, but never better than 0.8 px: calibration errors that fit well are still there
    scale, fits = max(0.8, math.sqrt(np.mean(errors) / 2)) / REFINE_PIXEL_SIGMA, {}
    for k, i in enumerate(ids):
        a, mine = n + 5 * k, seen_tag == k
        fits[i] = FitStatus(scale * math.sqrt(cov[a, a] + cov[a + 1, a + 1]), scale * math.sqrt(cov[a + 3, a + 3]),
                            float(np.sqrt(np.mean(errors[mine]))),
                            reproj_limit(pixels[mine], tag_map.max_rms_px, tag_map.rms_tag_frac))
    return tags, rms(p0), rms(p), mounts, fits


# Robot pose from tags

@dataclass(frozen=True, eq=False)
class TagPose:
    """Chassis pose from the tags in view, with its covariance over (x, y, heading)."""
    x: float
    y: float
    heading: float
    covariance: np.ndarray
    tag_ids: tuple
    reprojection_error: float   # RMS px


class TagLocalizer:
    """Fits (x, y, heading) to every corner of every mapped tag in both cameras at once."""

    def __init__(self, cameras, tag_map, pixel_sigma=0.5):
        self.cameras, self.tag_map, self.pixel_sigma = cameras, tag_map, pixel_sigma
        self._T_cam_chassis = {c: invert(m.T_chassis_cam) for c, m in cameras.items()}

    def localize(self, detections, prior=None):
        """TagPose, or None. prior: expected pose, used as a start and to choose between mirror fits."""
        dets = [d for d in detections if d.tag_id in self.tag_map]
        if not dets:
            return None
        groups = {}
        for cam in self.cameras:
            seen = [d for d in dets if d.camera_id == cam]
            if seen:
                groups[cam] = (np.vstack([self.tag_map.corners(d.tag_id) for d in seen]),
                               np.vstack([d.corners for d in seen]))
        fun = lambda pose: self._residuals(pose, groups)

        # Starts: the prior and each tag's own solutions, ranked by how well they explain all corners.
        guesses = [] if prior is None else [np.asarray(prior, dtype=float)]
        for d in dets:
            for T in tag_candidates(d.corners, self.cameras[d.camera_id], self.tag_map.tag_size):
                guesses.append(np.array(to_planar(
                    self.tag_map.transform(d.tag_id) @ invert(T) @ self._T_cam_chassis[d.camera_id])))
        starts = [(r @ r, g) for g in guesses if (r := fun(g)) is not None]
        starts.sort(key=lambda s: s[0])

        # Only one flat tag in one camera can have a mirror pose; otherwise the best start is enough.
        wanted, fits = (2 if len(dets) == 1 else 1), []
        for _, guess in starts[:6]:
            if len(fits) == wanted:
                break
            if any(_same_pose(guess, f[1]) for f in fits):
                continue
            pose, r, J = least_squares(fun, guess)
            if J is None or not (np.isfinite(r).all() and np.isfinite(J).all()):
                continue
            if not any(_same_pose(pose, f[1]) for f in fits):
                fits.append((r @ r, pose, r, J))
        if not fits:
            return None
        fits.sort(key=lambda f: f[0])
        best = fits[0]
        if prior is not None and len(fits) == 2 and fits[1][0] < AMBIGUITY * fits[0][0]:
            best = min(fits, key=lambda f: _pose_distance(f[1], prior))
        _, pose, r, J = best
        cov = self.pixel_sigma ** 2 * np.linalg.pinv(J.T @ J)
        return TagPose(float(pose[0]), float(pose[1]), wrap_angle(float(pose[2])), (cov + cov.T) / 2,
                       tuple(sorted({d.tag_id for d in dets})),
                       float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1)))))

    def _residuals(self, pose, groups):
        T_chassis_world = invert(pose_to_transform(pose[0], pose[1], yaw=pose[2]))
        res = []
        for cam, (world, px) in groups.items():
            pts = transform_points(self._T_cam_chassis[cam] @ T_chassis_world, world)
            if (pts[:, 2] < 1e-3).any():
                return None   # behind the camera
            res.append((self.cameras[cam].project(pts) - px).ravel())
        return np.concatenate(res)


def _pose_distance(a, b):
    """Counts 1 rad of heading as 1 m."""
    return math.hypot(a[0] - b[0], a[1] - b[1]) + abs(wrap_angle(a[2] - b[2]))


def _same_pose(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05 and abs(wrap_angle(a[2] - b[2])) < math.radians(2)
