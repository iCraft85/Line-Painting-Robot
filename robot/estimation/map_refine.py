"""Make the tag map consistent after a localize spin (bundle adjustment).

During localize the robot stops about every 25 deg. At each stop ("dwell") it records every tag
sighting (median corners per camera and tag), its odometry (gyro heading, encoder distance) and
its pose estimate. refine() then solves for ALL tag poses and the robot's pose at every dwell
together, so that:
  - every recorded tag corner lines up in its camera image (pixel error, robust to outliers),
  - consecutive dwells differ by what the gyro and encoders measured,
  - tags stay near upright unless the sightings show a lean.
The first dwell's pose is held fixed: it keeps the map in the same frame as before.

A tag placed wrong during mapping (the estimate was off at that moment) is pulled to where all
the sightings agree. A tag that fits no consistent picture (it was moved, a duplicate ID, bad
detections) keeps a large error and is reported as bad so it can be dropped and mapped again.

numpy only: each sighting depends on one dwell pose and one tag, so the Jacobian is built from
a few batched finite differences and the normal equations are small enough to solve densely.
"""

import math

import numpy as np

from robot.geometry import wrap_angle
from robot.vision.tag_map import LEAN_PRIOR, local_corners, tag_candidates, tag_lean, tag_params, tag_transform

PIXEL_SIGMA = 0.5                 # px, corner noise
HUBER_K = 3.0                     # in sigmas: sightings worse than 1.5 px count less and less
GYRO_SIGMA = math.radians(0.3)    # rad per step, plus GYRO_SCALE of the turn
GYRO_SCALE = 0.005
ENC_SIGMA = 0.01                  # m per step, plus ENC_SCALE of the distance
ENC_SCALE = 0.03
BAD_TAG_PX = 2.5                  # a tag whose sightings still miss by more than this (median RMS) is bad
MAX_BAD_TAGS = 4                  # at most this many tags are taken out as not fitting
MOUNT_SIGMA = (0.01, 0.01, math.radians(1.0))   # prior on each camera's mount correction (x, y, yaw)
COMMON_YAW_SIGMA = math.radians(0.2)  # both cameras turned the same way looks almost like the whole map
                                      # turned: a spin barely tells them apart, so keep that near zero
MAX_MOUNT_FIX = (0.02, math.radians(2.0))   # larger corrections are not applied: recalibrate instead


def mount_corrected(T_chassis_cam, m):
    """Camera mount moved by m = (dx, dy, dyaw): shifted in the chassis plane, turned about vertical."""
    c, s = math.cos(m[2]), math.sin(m[2])
    T = np.array(T_chassis_cam, dtype=float)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ T[:3, :3]
    T[:2, 3] += m[:2]
    return T


def _corners_world(tags):
    """(J, 4, 3) corner positions for tag parameter rows (x, y, z, yaw, lean)."""
    return np.array([tag_transform(*t)[:3, :3] @ LOCAL.T + tag_transform(*t)[:3, 3:4] for t in tags]).transpose(0, 2, 1)


LOCAL = None   # set by refine(): local corners for the tag size


def _residuals(P, T, obs, cameras, cam_chassis):
    """Pixel residuals (N, 8) in sigma units for poses P (K, 3) and tags T (J, 5)."""
    W = _corners_world(T)                                     # (J, 4, 3)
    out = np.empty((len(obs["k"]), 8))
    for cam_id, idx in obs["by_cam"].items():
        k, j = obs["k"][idx], obs["j"][idx]
        c, s = np.cos(P[k, 2]), np.sin(P[k, 2])
        d = W[j] - np.stack([P[k, 0], P[k, 1], np.zeros(len(k))], axis=1)[:, None, :]
        ch = np.stack([c[:, None] * d[..., 0] + s[:, None] * d[..., 1],      # world -> chassis
                       -s[:, None] * d[..., 0] + c[:, None] * d[..., 1], d[..., 2]], axis=-1)
        R, t = cam_chassis[cam_id]
        pc = ch @ R.T + t                                     # chassis -> camera
        pc[..., 2] = np.maximum(pc[..., 2], 0.05)
        px = cameras[cam_id].project(pc.reshape(-1, 3)).reshape(-1, 4, 2)
        out[idx] = ((px - obs["px"][idx]) / PIXEL_SIGMA).reshape(-1, 8)
    return out


def refine(dwells, cameras, tag_map, iters=15, calibrate_mounts=True):
    """dwells: [{"pose": (x, y, heading) estimate, "heading": gyro heading (unwrapped, rad),
    "dist": encoder centre distance (m), "obs": {(camera_id, tag_id): corners (4, 2)}}].

    Returns {"tags": {id: (x, y, z, yaw, lean)}, "poses": [(x, y, heading)], "tag_px": {id: px},
    "bad": [ids], "moved": {id: m}, "rms_px": px, "sightings": n, "mounts": {camera: (dx, dy, dyaw)}}
    or None if too little data.

    calibrate_mounts: also solve a small correction to each camera's mount (x, y, yaw). Spinning in
    place with the gyro and encoders measuring the turn makes them observable: a camera that sits
    1 cm off or points 0.5 deg off sees the tags move differently from what the turn predicts.
    """
    global LOCAL
    LOCAL = local_corners(tag_map.tag_size)
    last_used = bool(dwells) and bool(dwells[-1]["obs"])   # poses[-1] is the robot's current stop
    dwells = [d for d in dwells if d["obs"]]
    if len(dwells) < 2:
        return None
    cam_ids = sorted(cameras)
    base = {cid: cameras[cid].T_chassis_cam for cid in cam_ids}

    def cam_chassis(Mc):
        out = {}
        for i, cid in enumerate(cam_ids):
            T = np.linalg.inv(mount_corrected(base[cid], Mc[i]))
            out[cid] = (T[:3, :3], T[:3, 3])
        return out

    # Unknowns: dwell poses (first fixed) and every tag seen.
    P = np.array([d["pose"] for d in dwells], dtype=float)
    ids = sorted({tid for d in dwells for (_, tid) in d["obs"]})
    jx = {tid: n for n, tid in enumerate(ids)}
    T = np.zeros((len(ids), 5))
    nostart = set()
    for tid in ids:
        if tid in tag_map:
            t = tag_map.tags[tid]
            T[jx[tid]] = (t.x, t.y, t.z, t.yaw, t.lean)
        else:   # not mapped yet: from its first sighting, with that dwell's pose
            for k, d in enumerate(dwells):
                hit = [(cid, c) for (cid, t2), c in d["obs"].items() if t2 == tid]
                if hit:
                    cid, c = hit[0]
                    cands = tag_candidates(c, cameras[cid], tag_map.tag_size)
                    if cands:
                        x, y, th = P[k]
                        cs, sn = math.cos(th), math.sin(th)
                        Twc = np.array([[cs, -sn, 0, x], [sn, cs, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])
                        Tw = Twc @ cameras[cid].T_chassis_cam @ cands[0]
                        T[jx[tid]] = (*tag_params(Tw), max(-0.5, min(0.5, tag_lean(Tw))))
                    break
        if tid not in tag_map and not T[jx[tid]].any():
            nostart.add(tid)   # no pose guess from any sighting: leave it out
    before = {tid: tuple(T[jx[tid], :3]) for tid in ids if tid in tag_map}

    def build(keep):
        rows = [(k, jx[tid], cid, c) for k, d in enumerate(dwells) for (cid, tid), c in d["obs"].items()
                if (k, tid, cid) in keep]
        obs = {"k": np.array([r[0] for r in rows]), "j": np.array([r[1] for r in rows]),
               "px": np.array([r[3] for r in rows], dtype=float), "cam": [r[2] for r in rows]}
        obs["by_cam"] = {cid: np.array([n for n, r in enumerate(rows) if r[2] == cid]) for cid in cameras}
        obs["by_cam"] = {c: v for c, v in obs["by_cam"].items() if len(v)}
        return obs

    keep = {(k, tid, cid) for k, d in enumerate(dwells) for (cid, tid) in d["obs"] if tid not in nostart}
    bad = []
    P0, T0 = P.copy(), T.copy()
    # Solve; if the worst tag still doesn't fit, take ALL its sightings out and solve again from the
    # starting values (a tag that moved mid-spin would otherwise drag its neighbours with it).
    for rnd in range(MAX_BAD_TAGS + 1):
        obs = build(keep)
        if not len(obs["k"]):
            return None
        P, T, Mc = _solve(P0.copy(), T0.copy(), obs, dwells, cameras, cam_chassis, iters, cam_ids, calibrate_mounts)
        r = _residuals(P, T, obs, cameras, cam_chassis(Mc))
        per = np.sqrt(np.mean(r.reshape(-1, 4, 2) ** 2, axis=(1, 2)) * 2) * PIXEL_SIGMA   # px RMS per sighting
        tag_px = {}
        for tid in ids:
            m = obs["j"] == jx[tid]
            if m.any():
                tag_px[tid] = float(np.median(per[m]))
        worst = max(tag_px, key=tag_px.get)
        if tag_px[worst] <= BAD_TAG_PX or rnd == MAX_BAD_TAGS:
            break
        bad.append(worst)
        keep = {o for o in keep if o[1] != worst}
    for tid in bad:
        tag_px[tid] = float("inf")
    bad = sorted(bad + [tid for tid, v in tag_px.items() if v > BAD_TAG_PX and tid not in bad])
    moved = {tid: float(np.linalg.norm(T[jx[tid], :3] - np.array(before[tid]))) for tid in before}
    mounts = {cid: tuple(float(v) for v in Mc[i]) for i, cid in enumerate(cam_ids)}
    rejected = any(math.hypot(m[0], m[1]) > MAX_MOUNT_FIX[0] or abs(m[2]) > MAX_MOUNT_FIX[1] for m in mounts.values())
    if rejected:
        rejected, mounts = mounts, {}   # report, don't apply
    return {"tags": {tid: tuple(float(v) for v in T[jx[tid]]) for tid in ids if tid not in nostart},  # bad ones: not used
            "poses": [tuple(float(v) for v in p) for p in P], "tag_px": tag_px, "bad": bad, "moved": moved,
            "rms_px": float(np.sqrt(np.mean(per ** 2))), "sightings": int(len(per)),
            "last_used": last_used, "mounts": mounts, "mounts_rejected": rejected}


ODO_COL = (2, 0, 1)   # _odo_residuals order (heading, x, y) -> pose column (x, y, heading)


def _odo_residuals(P, dwells):
    """Between consecutive dwells: heading change vs the gyro, movement vs the encoders (sigma units)."""
    out = []
    for k in range(1, len(P)):
        dth_g = dwells[k]["heading"] - dwells[k - 1]["heading"]
        dd = dwells[k]["dist"] - dwells[k - 1]["dist"]
        s_th = GYRO_SIGMA + GYRO_SCALE * abs(dth_g)
        s_xy = ENC_SIGMA + ENC_SCALE * abs(dd)
        mid = P[k - 1, 2] + dth_g / 2
        out += [wrap_angle(P[k, 2] - P[k - 1, 2] - dth_g) / s_th,
                (P[k, 0] - P[k - 1, 0] - dd * math.cos(mid)) / s_xy,
                (P[k, 1] - P[k - 1, 1] - dd * math.sin(mid)) / s_xy]
    return np.array(out)


def _solve(P, T, obs, dwells, cameras, cam_chassis_of, iters, cam_ids, calibrate):
    K, J, C = len(P), len(T), len(cam_ids) if calibrate else 0
    n = 3 * (K - 1) + 5 * J + 3 * C  # dwell 0 is fixed; then tags, then mount corrections
    Mc = np.zeros((len(cam_ids), 3))
    ci = lambda c: 3 * (K - 1) + 5 * J + 3 * c
    cam_index = np.array([cam_ids.index(c) for c in obs["cam"]])
    msig = np.array(MOUNT_SIGMA)
    pi = lambda k: 3 * (k - 1)        # first index of dwell k's pose (k >= 1)
    ti = lambda j: 3 * (K - 1) + 5 * j

    def cost(P, T, Mc):
        r = _residuals(P, T, obs, cameras, cam_chassis_of(Mc))
        e = np.linalg.norm(r, axis=1)
        hub = np.where(e <= HUBER_K, e ** 2, 2 * HUBER_K * e - HUBER_K ** 2)
        return (hub.sum() + np.sum(_odo_residuals(P, dwells) ** 2) + np.sum((T[:, 4] / LEAN_PRIOR) ** 2)
                + (np.sum((Mc / msig) ** 2) + (np.mean(Mc[:, 2]) / COMMON_YAW_SIGMA) ** 2 if C else 0.0))

    lam, c0 = 1e-3, cost(P, T, Mc)
    for _ in range(iters):
        cam_chassis = cam_chassis_of(Mc)
        r = _residuals(P, T, obs, cameras, cam_chassis)            # (N, 8)
        e = np.linalg.norm(r, axis=1)
        w = np.where(e <= HUBER_K, 1.0, HUBER_K / np.maximum(e, 1e-9))   # robust weights
        # Batched finite differences: each sighting depends on one pose and one tag only.
        Jp, Jt = np.zeros((len(r), 8, 3)), np.zeros((len(r), 8, 5))
        for d, eps in enumerate((1e-4, 1e-4, 1e-5)):
            P2 = P.copy()
            P2[:, d] += eps
            Jp[:, :, d] = (_residuals(P2, T, obs, cameras, cam_chassis) - r) / eps
        for d, eps in enumerate((1e-4, 1e-4, 1e-4, 1e-5, 1e-5)):
            T2 = T.copy()
            T2[:, d] += eps
            Jt[:, :, d] = (_residuals(P, T2, obs, cameras, cam_chassis) - r) / eps
        Jm = np.zeros((len(r), 8, 3))
        for d, eps in enumerate((1e-4, 1e-4, 1e-5) if C else ()):   # every camera at once: a sighting sees one
            M2 = Mc.copy()
            M2[:, d] += eps
            Jm[:, :, d] = (_residuals(P, T, obs, cameras, cam_chassis_of(M2)) - r) / eps
        H, g = np.zeros((n, n)), np.zeros(n)
        for i in range(len(r)):
            k, j, wi = obs["k"][i], obs["j"][i], w[i]
            a, b = Jp[i], Jt[i]
            tj = slice(ti(j), ti(j) + 5)
            H[tj, tj] += wi * b.T @ b
            g[tj] += wi * b.T @ r[i]
            if k >= 1:
                pk = slice(pi(k), pi(k) + 3)
                H[pk, pk] += wi * a.T @ a
                H[pk, tj] += wi * a.T @ b
                H[tj, pk] += wi * b.T @ a
                g[pk] += wi * a.T @ r[i]
            if C:
                mc = Jm[i]
                cm = slice(ci(cam_index[i]), ci(cam_index[i]) + 3)
                H[cm, cm] += wi * mc.T @ mc
                H[cm, tj] += wi * mc.T @ b
                H[tj, cm] += wi * b.T @ mc
                g[cm] += wi * mc.T @ r[i]
                if k >= 1:
                    H[cm, pk] += wi * mc.T @ a
                    H[pk, cm] += wi * a.T @ mc
        ro = _odo_residuals(P, dwells)                              # analytic: unit +/- per pose
        for k in range(1, K):
            dth_g = dwells[k]["heading"] - dwells[k - 1]["heading"]
            dd = dwells[k]["dist"] - dwells[k - 1]["dist"]
            sig = (GYRO_SIGMA + GYRO_SCALE * abs(dth_g), ENC_SIGMA + ENC_SCALE * abs(dd), ENC_SIGMA + ENC_SCALE * abs(dd))
            for d in range(3):
                res = ro[3 * (k - 1) + d]
                for kk, sgn in ((k, 1.0), (k - 1, -1.0)):
                    if kk < 1:
                        continue
                    a = pi(kk) + ODO_COL[d]
                    g[a] += sgn / sig[d] * res
                    for kk2, sgn2 in ((k, 1.0), (k - 1, -1.0)):
                        if kk2 >= 1:
                            H[a, pi(kk2) + ODO_COL[d]] += sgn * sgn2 / sig[d] ** 2
        for j in range(J):                                         # lean prior
            a = ti(j) + 4
            H[a, a] += 1 / LEAN_PRIOR ** 2
            g[a] += T[j, 4] / LEAN_PRIOR ** 2
        for c in range(C):                                         # mount correction prior
            for d in range(3):
                H[ci(c) + d, ci(c) + d] += 1 / msig[d] ** 2
                g[ci(c) + d] += Mc[c, d] / msig[d] ** 2
        if C:                                                      # common yaw prior
            ya = [ci(c) + 2 for c in range(C)]
            H[np.ix_(ya, ya)] += 1 / (C ** 2 * COMMON_YAW_SIGMA ** 2)
            for a in ya:
                g[a] += np.mean(Mc[:, 2]) / (C * COMMON_YAW_SIGMA ** 2)
        improved = False
        while lam < 1e6:
            try:
                step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9) + 1e-6 * np.eye(len(g)), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            P2, T2, M2 = P.copy(), T.copy(), Mc.copy()
            if K > 1:
                P2[1:] += step[:3 * (K - 1)].reshape(-1, 3)
            T2 += step[3 * (K - 1):3 * (K - 1) + 5 * J].reshape(-1, 5)
            if C:
                M2 += step[3 * (K - 1) + 5 * J:].reshape(-1, 3)
            c1 = cost(P2, T2, M2)
            if c1 < c0:
                P, T, Mc, c0, lam, improved = P2, T2, M2, c1, max(lam / 10, 1e-7), True
                break
            lam *= 10
        if not improved or np.abs(step).max() < 1e-6:
            break
    return P, T, Mc
