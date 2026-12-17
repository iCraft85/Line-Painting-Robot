"""Where was the robot over the last ~2 s? A least-squares fit to every tag corner seen in that time.

Each camera frame is a pose node. Tag corners should land on the detected pixels (Huber: bad corners
count less), and neighbouring nodes should differ by what the odometry measured. Old nodes are folded into
a prior, so nothing is lost. This beats fusing one pose per frame: a far or half-hidden tag still helps,
and late frames go where they belong in time.
"""

import math

import cv2
import numpy as np

from .tags import invert, wrap_angle


def to_chassis(poses, world):
    """World points (N, 4, 3) in the chassis frame of each pose (N, 3)."""
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    dx, dy = world[..., 0] - poses[:, 0, None], world[..., 1] - poses[:, 1, None]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, world[..., 2]], axis=-1)


def to_camera(pts, T_cam_chassis):
    pts = pts @ T_cam_chassis[:3, :3].T + T_cam_chassis[:3, 3]
    pts[..., 2] = np.maximum(pts[..., 2], 0.05)   # keep points in front of the lens
    return pts


def predict(x, odo_a, odo_b):
    """Pose x moved by the odometry between two readings of (distance, heading, ...)."""
    d, turn = odo_b[0] - odo_a[0], odo_b[1] - odo_a[1]
    mid = x[2] + turn / 2
    return np.array([x[0] + d * math.cos(mid), x[1] + d * math.sin(mid), x[2] + turn])


class WindowSmoother:
    def __init__(self, cameras, tag_map, pixel_sigma, huber_k, span_s, max_nodes, xy_rw, heading_rw):
        self.cameras, self.tag_map = cameras, tag_map
        self.pixel_sigma, self.huber_k = pixel_sigma, huber_k   # px, sigmas
        self.span_s, self.max_nodes = span_s, max_nodes
        # Random walk per sqrt(s) on top of odometry noise (gyro drift, slip, calibration errors that
        # repeat). Without it the prior grows overconfident and stops listening to the tags.
        self.xy_rw, self.heading_rw = xy_rw, heading_rw
        self._T_cam_chassis = {c: invert(m.T_chassis_cam) for c, m in cameras.items()}
        self.clear()

    def clear(self):
        self.nodes = []      # dicts: t, x (3,), odo (distance, heading, var_xy, var_heading), obs
        self.prior = None    # on the oldest node: (pose, information matrix, gradient)
        self._H = None

    def add(self, t, odo, dets, guess, guess_cov):
        """Add a frame's detections of mapped tags. guess is used only if the window is empty.
        Returns the new observations (dicts), or [] if the frame is older than the window."""
        obs = [{"cam": d.camera_id, "tag": d.tag_id, "px": np.asarray(d.corners, float),
                "world": self.tag_map.corners(d.tag_id), "out": False} for d in dets]
        if self.nodes and t < self.nodes[0]["t"]:
            return []
        for n in self.nodes:
            if abs(n["t"] - t) < 0.003:   # the other camera's frame
                n["obs"] += obs
                return obs
        node = {"t": t, "odo": odo, "obs": obs}
        k = sum(n["t"] < t for n in self.nodes)
        if not self.nodes:
            node["x"] = np.array(guess, float)
            self.prior = (node["x"].copy(), np.linalg.inv(guess_cov + np.eye(3) * 1e-12), np.zeros(3))
        else:
            node["x"] = predict(self.nodes[k - 1]["x"], self.nodes[k - 1]["odo"], odo)
        self.nodes.insert(k, node)
        while len(self.nodes) > 1 and (len(self.nodes) > self.max_nodes
                                       or self.nodes[-1]["t"] - self.nodes[0]["t"] > self.span_s):
            self._drop_oldest()
        return obs if any(n is node for n in self.nodes) else []

    def solve(self, iters=3):
        """Damped Gauss-Newton on all node poses."""
        if not self.nodes:
            return
        X, batch, lam = np.array([n["x"] for n in self.nodes]), _batch(self.nodes), 1e-4
        cost = self._cost(X, batch)
        for _ in range(iters):
            self._H, g = self._normal_equations(self.nodes, X, batch)
            improved = False
            while lam < 1e4 and not improved:
                step = -np.linalg.solve(self._H + lam * np.diag(np.diag(self._H) + 1e-9), g)
                X1 = X + step.reshape(-1, 3)
                cost1 = self._cost(X1, batch)
                if cost1 < cost:
                    X, cost, lam, improved = X1, cost1, max(lam / 10, 1e-7), True
                else:
                    lam *= 10
            if not improved or np.abs(step).max() < 1e-6:
                break
        for n, x in zip(self.nodes, X):
            n["x"] = x

    def newest(self):
        """(pose, covariance) of the newest node."""
        cov = np.linalg.inv(self._H + np.eye(len(self._H)) * 1e-12)[-3:, -3:]
        return self.nodes[-1]["x"].copy(), (cov + cov.T) / 2

    def obs_rms(self):
        """[(observation, RMS px)] for every observation in use."""
        batch = _batch(self.nodes)
        if batch is None:
            return []
        e, _ = self._corner_errors(np.array([n["x"] for n in self.nodes]), batch)
        return list(zip(batch["obs"], np.sqrt(np.mean(np.sum(e ** 2, axis=2), axis=1)) * self.pixel_sigma))

    def _drop_oldest(self):
        """Fold the oldest node into a prior on the next one (Schur complement)."""
        pair = self.nodes[:2]
        H, g = self._normal_equations(pair, np.array([n["x"] for n in pair]), _batch(pair[:1]))
        A, B, C = H[:3, :3], H[:3, 3:], H[3:, 3:]
        BtAinv = B.T @ np.linalg.inv(A + np.eye(3) * 1e-9)
        info = C - BtAinv @ B
        self.prior = (pair[1]["x"].copy(), (info + info.T) / 2, g[3:] - BtAinv @ g[:3])
        self.nodes.pop(0)

    def _normal_equations(self, nodes, X, batch):
        K = len(nodes)
        H, g = np.zeros((3 * K, 3 * K)), np.zeros(3 * K)
        pose, info, grad = self.prior
        H[:3, :3] += info
        g[:3] += grad + info @ _pose_diff(X[0], pose)
        for k in range(1, K):
            r, J = self._odometry_error(nodes[k - 1], nodes[k], X[k - 1], X[k])
            i = slice(3 * k - 3, 3 * k + 3)
            H[i, i] += J.T @ J
            g[i] += J.T @ r
        if batch is not None:
            e, J = self._corner_errors(X, batch, jacobian=True)
            Jw = J * self._huber(e)[0][..., None, None]
            for k, Hk, gk in zip(batch["k"], np.einsum("mpiq,mpir->mqr", Jw, J), np.einsum("mpiq,mpi->mq", Jw, e)):
                H[3 * k:3 * k + 3, 3 * k:3 * k + 3] += Hk
                g[3 * k:3 * k + 3] += gk
        return H, g

    def _cost(self, X, batch):
        pose, info, grad = self.prior
        dx = _pose_diff(X[0], pose)
        cost = 2 * grad @ dx + dx @ info @ dx
        for k in range(1, len(X)):
            r, _ = self._odometry_error(self.nodes[k - 1], self.nodes[k], X[k - 1], X[k])
            cost += r @ r
        if batch is not None:
            cost += self._huber(self._corner_errors(X, batch)[0])[1]
        return float(cost)

    def _odometry_error(self, na, nb, xa, xb):
        """(residual (3,) in sigmas, Jacobian (3, 6) wrt both poses): b should be where odometry from a says."""
        (da, ha, vxa, vha), (db, hb, vxb, vhb) = na["odo"], nb["odo"]
        d, turn, dt = db - da, hb - ha, abs(nb["t"] - na["t"])
        sxy = math.sqrt(max(vxb - vxa, 0.0) + self.xy_rw ** 2 * dt + 1e-3 ** 2)
        sth = math.sqrt(max(vhb - vha, 0.0) + self.heading_rw ** 2 * dt + 2e-4 ** 2)
        mid = xa[2] + turn / 2
        c, s = math.cos(mid), math.sin(mid)
        r = np.array([(xb[0] - xa[0] - d * c) / sxy, (xb[1] - xa[1] - d * s) / sxy,
                      wrap_angle(xb[2] - xa[2] - turn) / sth])
        J = np.array([[-1 / sxy, 0, d * s / sxy, 1 / sxy, 0, 0],
                      [0, -1 / sxy, -d * c / sxy, 0, 1 / sxy, 0],
                      [0, 0, -1 / sth, 0, 0, 1 / sth]])
        return r, J

    def _corner_errors(self, X, batch, jacobian=False):
        """Errors (M, 4, 2) in sigmas, and their Jacobian (M, 4, 2, 3) wrt each one's node pose."""
        e = np.empty((len(batch["k"]), 4, 2))
        J = np.empty((*e.shape, 3)) if jacobian else None
        for cam, idx in batch["by_cam"].items():
            model, T = self.cameras[cam], self._T_cam_chassis[cam]
            ch = to_chassis(X[batch["k"][idx]], batch["world"][idx])
            px, d_px = cv2.projectPoints(to_camera(ch, T).reshape(-1, 3), np.zeros(3), np.zeros(3), model.K, model.dist)
            e[idx] = (px.reshape(-1, 4, 2) - batch["px"][idx]) / self.pixel_sigma
            if jacobian:   # d pixel / d camera point (from OpenCV), times d camera point / d pose
                h = X[batch["k"][idx], 2, None] * np.ones((1, 4))
                c, s, o = np.cos(h), np.sin(h), np.zeros_like(h)
                d_ch = np.stack([np.stack([-c, s, o], -1), np.stack([-s, -c, o], -1),
                                 np.stack([ch[..., 1], -ch[..., 0], o], -1)], axis=-1)
                d_cam = (T[:3, :3] @ d_ch).reshape(-1, 3, 3)
                J[idx] = (d_px[:, 3:6].reshape(-1, 2, 3) @ d_cam).reshape(-1, 4, 2, 3) / self.pixel_sigma
        return e, J

    def _huber(self, e):
        """(weight per corner, total cost)."""
        a, k = np.linalg.norm(e, axis=2), self.huber_k
        return (np.where(a <= k, 1.0, k / np.maximum(a, 1e-9)),
                np.sum(np.where(a <= k, a ** 2, 2 * k * a - k ** 2)))


def _pose_diff(a, b):
    return np.array([a[0] - b[0], a[1] - b[1], wrap_angle(a[2] - b[2])])


def _batch(nodes):
    """The observations in use, stacked: node index k, world corners, pixels, and rows per camera."""
    rows = [(k, o) for k, n in enumerate(nodes) for o in n["obs"] if not o["out"]]
    if not rows:
        return None
    cams = np.array([o["cam"] for _, o in rows])
    return {"k": np.array([k for k, _ in rows]), "obs": [o for _, o in rows],
            "world": np.array([o["world"] for _, o in rows]), "px": np.array([o["px"] for _, o in rows]),
            "by_cam": {c: np.flatnonzero(cams == c) for c in set(cams.tolist())}}
