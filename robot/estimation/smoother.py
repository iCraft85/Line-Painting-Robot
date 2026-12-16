"""Sliding-window smoother: the robot's poses over the last ~2 s, fitted to raw tag corners.

Why not just the EKF: the EKF turns each camera frame into one (x, y, heading) "fix", fuses it,
and never looks at that frame again. That loses information three ways:
  - a far tag, a tag half out of view, or one tag seen by one camera gives a weak or two-way
    ambiguous fix, which is then either thrown away or trusted too much;
  - frames arrive late (detection runs behind), and the EKF has already moved on;
  - a wrong linearization (a bad heading at the time) is baked in forever.

Here every camera frame with tags becomes a pose node at its capture time. The window is solved
as one least-squares problem:
  - every tag corner, projected through the lens model from that node's pose, should land on the
    detected pixel (robust: Huber, so a bad corner counts less and less);
  - consecutive nodes should differ by what the gyro and encoders measured between them, with
    the same noise the EKF would have used (odometry noise, gyro lost, still detection...);
  - the oldest node carries a prior summarizing everything that has left the window
    (marginalization: the information is folded in, not thrown away).
Tags come from the map and are held fixed: freeze the map (see Localization) and the window
only ever answers "where was I, given known tags".

After each solve, detections whose corners still miss by more than the reprojection limit are
dropped as outliers and the window is solved again. The newest node's pose and covariance are
handed back to the caller, which moves it forward to "now" with odometry.

numpy + OpenCV: one node's pose drives each detection; the Jacobian is analytic (OpenCV's lens
model derivative times the rigid transform), every camera's corners are projected in one batched
call, and the normal equations (3 per node, ~30 nodes) are solved densely.
"""

import math

import cv2
import numpy as np

from robot.geometry import invert, wrap_angle

class WindowSmoother:
    def __init__(self, cameras, tag_map, pixel_sigma=1.0, huber_k=2.0, span_s=2.0, max_nodes=30,
                 xy_rw=0.005, heading_rw=math.radians(0.3)):
        self.cameras = cameras
        self.tag_map = tag_map
        self.pixel_sigma = pixel_sigma
        self.huber_k = huber_k            # in sigmas
        self.span_s = span_s
        self.max_nodes = max_nodes
        # Random walk per sqrt(s) on top of odometry noise: gyro bias drift, slip, and calibration
        # errors that repeat frame to frame. Without it the window's memory (the prior) grows
        # overconfident and stops listening to the tags.
        self.rw = (xy_rw, heading_rw)
        self._T_cam_chassis = {c: invert(m.T_chassis_cam) for c, m in cameras.items()}
        self.nodes = []                   # dicts: t, x (3,), odo (dist, heading, q_xy, q_th), obs [dict]
        self.prior = None                 # on nodes[0]: (x_lin (3,), info (3, 3), grad (3,))
        self.cov = None                   # newest node's covariance after the last solve

    def __len__(self):
        return len(self.nodes)

    def clear(self):
        self.nodes, self.prior, self.cov = [], None, None

    # Building the window

    def add(self, t, odo, dets, guess, guess_cov):
        """New node at capture time t with odometry odo = (cumulative distance, heading, q_xy, q_th)
        and its detections (mapped tags only). Returns the new observation dicts (None if too old). guess: pose to start from if the window is empty
        (with guess_cov as its prior); otherwise the start is predicted from the previous node."""
        obs = [{"cam": d.camera_id, "tag": d.tag_id, "px": np.asarray(d.corners, float),
                "world": self.tag_map.corners(d.tag_id), "out": False} for d in dets]
        if self.nodes and t < self.nodes[0]["t"]:
            return None                   # older than the window: already folded into the prior
        for n in self.nodes:              # same frame time (both cameras' frames, or a repeat)
            if abs(n["t"] - t) < 0.003:
                n["obs"] += obs
                return obs
        node = {"t": t, "odo": odo, "obs": obs}
        k = sum(1 for n in self.nodes if n["t"] < t)
        if k == 0 and not self.nodes:
            node["x"] = np.array(guess, float)
            self.prior = (node["x"].copy(), np.linalg.inv(guess_cov + np.eye(3) * 1e-12), np.zeros(3))
        else:
            ref = self.nodes[k - 1] if k > 0 else self.nodes[0]
            node["x"] = _predict(ref["x"], ref["odo"], odo)
        self.nodes.insert(k, node)
        while len(self.nodes) > 1 and (len(self.nodes) > self.max_nodes
                                       or self.nodes[-1]["t"] - self.nodes[0]["t"] > self.span_s):
            self._marginalize()
        return obs if any(n is node for n in self.nodes) else None

    # Solving

    def _batch(self, nodes):
        """Live detections of `nodes`, stacked: node index (into nodes), world corners, pixels, per camera."""
        k, W, px, cams = [], [], [], []
        for i, n in enumerate(nodes):
            for o in n["obs"]:
                if not o["out"]:
                    k.append(i)
                    W.append(o["world"])
                    px.append(o["px"])
                    cams.append(o["cam"])
        if not k:
            return None
        cams = np.array(cams)
        return {"k": np.array(k), "W": np.array(W), "px": np.array(px),
                "by_cam": {c: np.flatnonzero(cams == c) for c in set(cams.tolist())}}

    def _lin(self, X, b, jac=True):
        """Pixel errors e (M, 4, 2) in sigma units for poses X (K, 3), and if jac the Jacobian
        J (M, 4, 2, 3) of each error wrt its node's pose (analytic: lens model from OpenCV)."""
        M = len(b["k"])
        e = np.empty((M, 4, 2))
        J = np.empty((M, 4, 2, 3)) if jac else None
        for cam, idx in b["by_cam"].items():
            P = X[b["k"][idx]]                                         # (m, 3)
            c, s = np.cos(P[:, 2])[:, None], np.sin(P[:, 2])[:, None]
            d = b["W"][idx] - np.stack([P[:, 0], P[:, 1], np.zeros(len(idx))], axis=1)[:, None, :]
            ch = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)
            T = self._T_cam_chassis[cam]
            R, t = T[:3, :3], T[:3, 3]
            pc = ch @ R.T + t                                          # (m, 4, 3)
            model = self.cameras[cam]
            pts = pc.reshape(-1, 3)
            pts[:, 2] = np.maximum(pts[:, 2], 0.05)
            proj, dp = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), model.K, model.dist)
            e[idx] = (proj.reshape(-1, 4, 2) - b["px"][idx]) / self.pixel_sigma
            if jac:
                dpc = dp[:, 3:6].reshape(-1, 2, 3)                     # d pixel / d camera point (2 rows per point)
                one, zero = np.ones_like(c), np.zeros_like(c)
                # d(chassis point)/d(x, y, heading), each (m, 4, 3)
                dch = np.stack([np.stack([-c * one, s * one, zero], -1).repeat(4, 1),
                                np.stack([-s * one, -c * one, zero], -1).repeat(4, 1),
                                np.stack([ch[..., 1], -ch[..., 0], np.zeros_like(ch[..., 0])], -1)], axis=-1)
                dpc_dq = np.einsum("ij,mpjq->mpiq", R, dch).reshape(-1, 3, 3)
                J[idx] = (dpc @ dpc_dq).reshape(-1, 4, 2, 3) / self.pixel_sigma
        return e, J

    def _robust(self, e):
        """Huber: per-corner weights (M, 4) and cost from errors e (M, 4, 2) in sigmas."""
        a = np.linalg.norm(e, axis=2)
        k = self.huber_k
        w = np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))
        cost = np.sum(np.where(a <= k, a ** 2, 2 * k * a - k ** 2))
        return w, cost

    def _corner_normal(self, X, b, K):
        """Gauss-Newton blocks (K, 3, 3) and (K, 3) from the corner factors."""
        e, J = self._lin(X, b)
        w, _ = self._robust(e)
        Jw = J * w[..., None, None]
        Hb = np.einsum("mpiq,mpir->mqr", Jw, J)
        gb = np.einsum("mpiq,mpi->mq", Jw, e)
        H, g = np.zeros((K, 3, 3)), np.zeros((K, 3))
        np.add.at(H, b["k"], Hb)
        np.add.at(g, b["k"], gb)
        return H, g

    def _marginalize(self):
        """Fold the oldest node into a prior on the next one (Schur complement)."""
        n0, n1 = self.nodes[0], self.nodes[1]
        H = np.zeros((6, 6))
        g = np.zeros(6)
        self._prior_terms(H, g, 0)
        r, J0, J1 = _odo_factor(n0, n1, self.rw)
        for Ja, ia in ((J0, 0), (J1, 3)):
            g[ia:ia + 3] += Ja.T @ r
            for Jb, ib in ((J0, 0), (J1, 3)):
                H[ia:ia + 3, ib:ib + 3] += Ja.T @ Jb
        b = self._batch([n0])
        if b is not None:
            Hc, gc = self._corner_normal(n0["x"][None], b, 1)
            H[:3, :3] += Hc[0]
            g[:3] += gc[0]
        A, B, C = H[:3, :3], H[:3, 3:], H[3:, 3:]
        Ainv = np.linalg.inv(A + np.eye(3) * 1e-9)
        info = C - B.T @ Ainv @ B
        grad = g[3:] - B.T @ Ainv @ g[:3]
        self.prior = (n1["x"].copy(), (info + info.T) / 2, grad)
        self.nodes.pop(0)

    def solve(self, iters=3):
        """Gauss-Newton (with a little damping) on all node poses. Returns the final cost."""
        K = len(self.nodes)
        if K == 0:
            return None
        b = self._batch(self.nodes)
        X = np.array([n["x"] for n in self.nodes])
        lam = 1e-4
        c0 = self._cost(X, b)
        H = None
        for _ in range(iters):
            H = np.zeros((3 * K, 3 * K))
            g = np.zeros(3 * K)
            self._prior_terms(H, g, 0, X[0])
            for k in range(1, K):
                r, Ja, Jb = _odo_factor(self.nodes[k - 1], self.nodes[k], self.rw, X[k - 1], X[k])
                a, bb = 3 * (k - 1), 3 * k
                g[a:a + 3] += Ja.T @ r
                g[bb:bb + 3] += Jb.T @ r
                H[a:a + 3, a:a + 3] += Ja.T @ Ja
                H[a:a + 3, bb:bb + 3] += Ja.T @ Jb
                H[bb:bb + 3, a:a + 3] += Jb.T @ Ja
                H[bb:bb + 3, bb:bb + 3] += Jb.T @ Jb
            if b is not None:
                Hc, gc = self._corner_normal(X, b, K)
                for k in range(K):
                    H[3 * k:3 * k + 3, 3 * k:3 * k + 3] += Hc[k]
                    g[3 * k:3 * k + 3] += gc[k]
            improved = False
            while lam < 1e4:
                try:
                    step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                X1 = X + step.reshape(K, 3)
                c1 = self._cost(X1, b)
                if c1 < c0:
                    X, c0, lam, improved = X1, c1, max(lam / 10, 1e-7), True
                    break
                lam *= 10
            if not improved or np.abs(step).max() < 1e-6:
                break
        for n, x in zip(self.nodes, X):
            n["x"] = x
        self._H = H
        return c0

    def newest(self):
        """(pose (3,), covariance (3, 3)) of the newest node."""
        n = self.nodes[-1]
        cov = np.linalg.inv(self._H + np.eye(len(self._H)) * 1e-12)[-3:, -3:]
        return n["x"].copy(), (cov + cov.T) / 2

    def obs_rms(self):
        """[(obs, rms px)] for every live detection at the current poses."""
        live = [o for n in self.nodes for o in n["obs"] if not o["out"]]
        b = self._batch(self.nodes)
        if b is None:
            return []
        e, _ = self._lin(np.array([n["x"] for n in self.nodes]), b, jac=False)
        rms = np.sqrt(np.mean(np.sum(e ** 2, axis=2), axis=1)) * self.pixel_sigma
        return list(zip(live, rms.tolist()))

    # Pieces

    def _prior_terms(self, H, g, a, x0=None):
        if self.prior is None:
            return
        x_lin, info, grad = self.prior
        dx = (self.nodes[0]["x"] if x0 is None else x0) - x_lin
        dx[2] = wrap_angle(dx[2])
        H[a:a + 3, a:a + 3] += info
        g[a:a + 3] += grad + info @ dx

    def _cost(self, X, b):
        c = 0.0
        if self.prior is not None:
            x_lin, info, grad = self.prior
            dx = X[0] - x_lin
            dx[2] = wrap_angle(dx[2])
            c += 2 * grad @ dx + dx @ info @ dx
        for k in range(1, len(X)):
            r, _, _ = _odo_factor(self.nodes[k - 1], self.nodes[k], self.rw, X[k - 1], X[k])
            c += r @ r
        if b is not None:
            e, _ = self._lin(X, b, jac=False)
            c += self._robust(e)[1]
        return float(c)


def _predict(x, odo_a, odo_b):
    dd, dth = odo_b[0] - odo_a[0], odo_b[1] - odo_a[1]
    mid = x[2] + dth / 2
    return np.array([x[0] + dd * math.cos(mid), x[1] + dd * math.sin(mid), x[2] + dth])


def _odo_factor(na, nb, rw=(0.0, 0.0), xa=None, xb=None):
    """Residual (3,) in sigma units and Jacobians wrt both poses: node b should be where
    odometry says, starting from node a."""
    (da, ha, qxa, qta), (db, hb, qxb, qtb) = na["odo"], nb["odo"]
    dd, dth = db - da, hb - ha
    dt = abs(nb["t"] - na["t"])
    sxy = math.sqrt(max(qxb - qxa, 0.0) + rw[0] ** 2 * dt + 1e-3 ** 2)     # 1 mm floor
    sth = math.sqrt(max(qtb - qta, 0.0) + rw[1] ** 2 * dt + 2e-4 ** 2)      # ~0.01 deg floor
    xa = na["x"] if xa is None else xa
    xb = nb["x"] if xb is None else xb
    mid = xa[2] + dth / 2
    c, s = math.cos(mid), math.sin(mid)
    r = np.array([(xb[0] - xa[0] - dd * c) / sxy, (xb[1] - xa[1] - dd * s) / sxy,
                  wrap_angle(xb[2] - xa[2] - dth) / sth])
    Ja = np.array([[-1 / sxy, 0, dd * s / sxy], [0, -1 / sxy, -dd * c / sxy], [0, 0, -1 / sth]])
    Jb = np.diag([1 / sxy, 1 / sxy, 1 / sth])
    return r, Ja, Jb
