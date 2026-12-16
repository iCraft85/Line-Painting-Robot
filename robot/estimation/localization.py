"""Localization: wheel odometry + gyro fused with AprilTag fixes in an EKF.

Standalone for now: main.py still uses estimation/pose_estimator.py (odometry only).

World frame = chassis pose at startup. Nothing about the tag layout is configured:

    SURVEYING  Robot sits still for survey_loops cycles collecting sightings of every
               tag relative to itself (T_world_chassis = identity), then adds each tag
               whose fit is precise enough. Keeps going until at least one qualifies.
    TRACKING   Each loop: predict with encoder/gyro deltas, update with the tag fix
               from mapped tags, and keep collecting sightings of unmapped tags until
               they qualify (see TagMap).

Gyro: used for heading while its readings are fresh. If they stop (cable out, Arduino
reset), heading falls back to the encoders plus extra uncertainty so tags take over.

get_pose() returns (0, 0, 0) until tracking starts; check is_ready() before driving.

Inputs: an IO object with get_encoder_positions() -> (left_m, right_m), and optionally
yaw (rad, CCW) and last_gyro_t (time.monotonic() of the last gyro reading), e.g.
robot/estimation/arduino_io.py.
"""

import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

from robot.estimation.smoother import WindowSmoother, _predict
from robot.geometry import pose_to_transform, wrap_angle
from robot.vision.tag_localizer import TagLocalizer, TagPose
from robot.vision.tag_map import TagMap, reproj_limit

CONFIG = Path(__file__).resolve().parents[2] / "config" / "localization.yaml"


class PlanarEKF:
    """EKF over (x, y, heading). Measurements observe the full state directly (H = I)."""

    def __init__(self, x, P):
        self.x = np.array(x, dtype=float)
        self.P = np.array(P, dtype=float)

    def predict(self, d_center, d_theta, Q):
        """Differential-drive motion: d_center forward along the mid-step heading, then turn d_theta."""
        mid = self.x[2] + d_theta / 2
        self.x += [d_center * math.cos(mid), d_center * math.sin(mid), d_theta]
        self.x[2] = wrap_angle(self.x[2])
        F = np.array([[1.0, 0.0, -d_center * math.sin(mid)],
                      [0.0, 1.0, d_center * math.cos(mid)],
                      [0.0, 0.0, 1.0]])
        self.P = F @ self.P @ F.T + Q

    def update(self, z, R, gate=math.inf):
        """Fuse measurement z = (x, y, heading). Returns False if gated out."""
        y = np.asarray(z, dtype=float) - self.x
        y[2] = wrap_angle(y[2])
        S = self.P + R
        if y @ np.linalg.solve(S, y) > gate:
            return False
        K = self.P @ np.linalg.inv(S)
        self.x += K @ y
        self.x[2] = wrap_angle(self.x[2])
        I_K = np.eye(3) - K
        self.P = I_K @ self.P @ I_K.T + K @ R @ K.T   # Joseph form stays symmetric
        return True


class Localization:
    SURVEYING, TRACKING = "surveying", "tracking"

    def __init__(self, io, track_width, tag_source, cameras, tag_size, config_path=CONFIG):
        """
        Args:
            io: encoder/gyro source (see module docstring).
            track_width: distance between the drive wheels (m).
            tag_source: TagDetector, or SimTagSource in simulation. Needs poll() -> detections.
            cameras: {"left": CameraModel, "right": CameraModel}.
            tag_size: Black square edge (m).
        """
        self.cfg = yaml.safe_load(Path(config_path).read_text())
        self.io = io
        self.track_width = track_width
        self.tag_source = tag_source
        self.cameras = cameras
        self.calib_cameras = dict(cameras)   # mounts from config: localize's corrections are relative to these
        self._tag_size = tag_size
        self.tag_map = TagMap(tag_size, max_pos_std=self.cfg["map_max_tag_std"],
                              max_yaw_std=self.cfg["map_max_tag_yaw_std"],
                              max_rms_px=self.cfg["map_max_rms_px"], rms_tag_frac=self.cfg["reproj_tag_frac"])
        self.localizer = TagLocalizer(cameras, self.tag_map, pixel_sigma=self.cfg["pixel_sigma"])
        self.ekf = None
        self.state = self.SURVEYING
        self._survey_left = None
        self._rejects = 0
        self._last_enc = io.get_encoder_positions()
        self._last_yaw = None
        self._last_gyro_t = None     # last_gyro_t of the gyro sample last used
        self._last_loop_t = None
        self.map_events = []   # one dict per tag added to the map (see _record_mapping)
        self.capture = None    # list collecting every detection while a caller records (map refinement)
        self.reset_pending = False
        self.map_frozen = False   # after localize: tags are fixed, nothing new is mapped
        self.suspect_tags = set()   # frozen-map tags that keep disagreeing (moved since localize?)
        self._tag_outs = {}         # tag id -> recent outlier flags (smoother)
        self.smoother = None        # WindowSmoother while tracking, if estimator: smoother
        self._odo = np.zeros(4)     # cumulative distance, heading, q_xy, q_th since tracking started
        self._odo_log = deque()     # (time, *self._odo) each loop, last few seconds
        self._requests = []    # changes asked for from other threads, applied at the start of periodic()
        self._history = deque()   # (time, x, y, heading) of the EKF each loop, last ~1 s
        self._gyro_rate = 0.0        # rad/s from the last two gyro samples
        self._enc_since_gyro = 0.0   # encoder heading change since the last gyro sample
        self.turn_rate = 0.0         # rad/s, used to skip mapping while turning
        self.gyro_status = "none"   # "none" (no gyro), "ok", or "lost"
        self.encoder_status = "none"  # "none" (IO doesn't report), "ok", or "lost"
        self.gyro_age = None        # seconds since the last gyro reading
        self.last_fix = None        # latest TagPose, for debugging
        self.fix = None             # this loop's TagPose, and what happened to it (see _track)
        self.fix_result = None
        self.fix_limit = None        # reprojection limit applied to this loop's fix (px)
        self.mapping_paused = None   # why new tags aren't being collected right now, or None
        self.still = False           # IMU says the robot isn't being moved
        self.accel_spread = None     # m/s^2 swing behind that decision
        self.log = print            # status messages; a tool with a live status line can redirect these

    def is_ready(self):
        return self.state == self.TRACKING

    def get_pose(self) -> dict:
        """Current pose estimate: dict with 'x', 'y', 'theta' in the startup frame."""
        if self.ekf is None:
            return {"x": 0.0, "y": 0.0, "theta": 0.0}
        x, y, th = self.ekf.x
        return {"x": float(x), "y": float(y), "theta": float(th)}

    def periodic(self):
        """Call every loop, after the IO has been updated."""
        while self._requests:   # reset / refined map from another thread: applied here, between loops
            self._requests.pop(0)()
        d_center, d_theta = self._odometry_deltas()
        dets = self._central(self.tag_source.poll())
        cap = self.capture   # the io thread may set it to None at any moment
        if cap is not None:
            cap.extend(dets)
        if self.state == self.SURVEYING:
            self._survey(dets)
        else:
            self._track(d_center, d_theta, dets)

    # Map maintenance (call from any thread; takes effect at the next periodic())

    def request_reset(self):
        """Forget the map and survey again from where the robot is now (it becomes the new origin)."""
        self.reset_pending = True
        self._requests.append(self._reset_map)

    def request_refined(self, result):
        """Replace the map with a map_refine.refine() result: refined tags, bad ones removed (they
        are mapped again from scratch), and the robot's pose set to its refined last dwell."""
        result["applied"] = False
        self._requests.append(lambda: self._apply_refined(result))

    def request_freeze(self):
        """Lock the map: tags stay where they are and nothing new is mapped (until reset map)."""
        self._requests.append(self._freeze)

    def request_unfreeze(self):
        """Unlock the map (localize maps again; tags that moved are corrected by its map check)."""
        self._requests.append(self._unfreeze)

    def _unfreeze(self):
        self.map_frozen = False
        self.suspect_tags.clear()
        self._tag_outs.clear()

    def _freeze(self):
        if self.cfg.get("freeze_map_after_localize", True):
            self.map_frozen = True
            self.tag_map.pending.clear()
            self.tag_map._sightings.clear()
            self.log(f"Localization: map locked ({len(self.tag_map)} tags)")

    def _reset_map(self):
        c = self.cfg
        self.tag_map = TagMap(self._tag_size, max_pos_std=c["map_max_tag_std"], max_yaw_std=c["map_max_tag_yaw_std"],
                              max_rms_px=c["map_max_rms_px"], rms_tag_frac=c["reproj_tag_frac"])
        self.localizer = TagLocalizer(self.cameras, self.tag_map, pixel_sigma=c["pixel_sigma"])
        self.ekf, self.state, self._survey_left, self._rejects = None, self.SURVEYING, None, 0
        self.last_fix = self.fix = self.fix_result = None
        self._history.clear()
        self.reset_pending = False
        self.map_frozen, self.smoother = False, None
        self.suspect_tags.clear()
        self._tag_outs.clear()
        self.log("Localization: map cleared, surveying again (hold still)")

    def _apply_refined(self, result):
        import dataclasses

        from robot.estimation.map_refine import mount_corrected
        from robot.vision.tag_map import Tag
        mounts = result.get("mounts") or {}
        mounts_changed = False
        if mounts and self.cfg.get("self_calibrate_mounts", True):   # camera mounts as the spin measured them
            # Corrections are relative to the calibrated mounts (calib_cameras), so they never compound.
            base = self.calib_cameras
            self.cameras = {cid: dataclasses.replace(m, T_chassis_cam=mount_corrected(m.T_chassis_cam, mounts[cid]))
                            if cid in mounts else self.cameras.get(cid, m) for cid, m in base.items()}
            self.localizer = TagLocalizer(self.cameras, self.tag_map, pixel_sigma=self.cfg["pixel_sigma"])
            if self.smoother is not None:
                self._start_smoother_only()
            self.tag_map._sightings.clear()   # sightings taken through the old mounts
            self.tag_map.pending.clear()
            mounts_changed = True
        for tid, (x, y, z, yaw, lean) in result["tags"].items():
            if tid in result["bad"]:
                self.tag_map.tags.pop(tid, None)
            else:
                self.tag_map.tags[tid] = Tag(tid, x, y, z, wrap_angle(yaw), lean)
            self.tag_map._sightings.pop(tid, None)
            self.tag_map.pending.pop(tid, None)
        if self.ekf is not None and result["poses"] and result.get("last_used", True):
            x, y, th = result["poses"][-1]   # the robot is still where the last dwell was
            P = np.diag([0.01 ** 2, 0.01 ** 2, math.radians(0.5) ** 2])
            self.ekf = PlanarEKF([x, y, wrap_angle(th)], P)
            self._history.clear()
            self._rejects = 0
        elif self.ekf is not None and mounts_changed:   # pose not reset: let the next tags pull it
            self.ekf.P = np.diag([0.03 ** 2, 0.03 ** 2, math.radians(2.0) ** 2])
        if self.smoother is not None:
            self.smoother.clear()   # its detections hold the old tag corners
        self.suspect_tags.clear()
        self._tag_outs.clear()
        result["applied"] = True   # bench tests wait for this before moving again
        self.log(f"Localization: map refined ({len(result['tags']) - len(result['bad'])} tags"
                 + (f", dropped {result['bad']}" if result["bad"] else "") + ")")

    # Startup

    def _survey(self, dets):
        if self._survey_left is None:
            if not dets:
                return   # wait until at least one tag is in view
            self._survey_left = self.cfg["survey_loops"]
        self._map(dets, np.eye(4), fit=False)   # robot pose is the origin, exactly
        self._survey_left -= 1
        if self._survey_left > 0:
            return
        for tag_id in self.tag_map.try_add_all():
            self._record_mapping(tag_id)
        if len(self.tag_map) == 0:
            self._survey_left = self.cfg["survey_loops"] // 2   # nothing precise enough yet: keep looking
            status = ", ".join(f"tag {i} \u00b1{st.pos_std * 100:.1f} cm, sightings disagree by {st.rms_px:.1f} px"
                               for i, st in sorted(self.tag_map.pending.items()))
            self.log(f"Localization: no tag precise enough yet ({status or 'none big enough'}); hold still")
            if any(st.rms_px > st.rms_limit_px for st in self.tag_map.pending.values()):
                self.log("Localization: sightings disagree about where tags are: run tools/calibrate_mounts.py")
            return
        self.log(f"Localization: mapped tags {self.tag_map.ids}, tracking")
        self.ekf = PlanarEKF([0.0, 0.0, 0.0], np.diag([1e-6, 1e-6, 1e-6]))
        self.state = self.TRACKING
        self._start_smoother()

    def _start_smoother(self):
        self._start_smoother_only()
        self._odo = np.zeros(4)
        self._odo_log.clear()
        self._odo_log.append((self._last_loop_t or time.monotonic(), *self._odo))

    def _start_smoother_only(self):
        c = self.cfg
        if c.get("estimator", "ekf") == "smoother":
            self.smoother = WindowSmoother(self.cameras, self.tag_map, pixel_sigma=c["smoother_pixel_sigma"],
                                           huber_k=c["smoother_huber_k"], span_s=c["smoother_span_s"],
                                           max_nodes=c["smoother_max_nodes"], xy_rw=c["smoother_xy_rw"],
                                           heading_rw=c["smoother_heading_rw"])

    # Tracking

    def _track(self, d_center, d_theta, dets):
        c = self.cfg
        # Motion nothing measures (no encoders): assume some each loop, unless the IMU says the
        # robot is still. Turning in place gently counts as still: the gyro measures the turn.
        spread = self.io.accel_spread(c["still_window_s"]) if hasattr(self.io, "accel_spread") else None
        self.accel_spread = spread
        self.still = spread is not None and spread < c["still_accel_spread"]
        if self.encoder_status == "ok":
            unsensed_xy = 0.0   # the encoders measure the motion
        else:
            unsensed_xy = c["still_xy_std"] if self.still else c["unsensed_xy_std"]
        q_xy = c["odom_xy_std"] ** 2 * abs(d_center) + unsensed_xy ** 2
        q_th = (c["odom_heading_std_dist"] ** 2 * abs(d_center) + c["odom_heading_std_turn"] ** 2 * abs(d_theta)
                + c["unsensed_heading_std"] ** 2)
        if self.gyro_status == "lost":
            q_th += c["gyro_lost_heading_std"] ** 2
        self.ekf.predict(d_center, d_theta, np.diag([q_xy, q_xy, q_th + 1e-10]))
        self._odo += [d_center, d_theta, q_xy, q_th + 1e-10]
        self._odo_log.append((self._last_loop_t, *self._odo))
        while len(self._odo_log) > 2 and self._odo_log[-1][0] - self._odo_log[0][0] > 5.0:
            self._odo_log.popleft()

        if self.smoother is not None:
            self._smoother_update(dets)
        else:
            self._ekf_update(dets)
        self._after_update(dets)

    def _ekf_update(self, dets):
        c = self.cfg
        fix = self.localizer.localize(dets, prior=self.ekf.x)
        self.fix = fix                  # this loop's tag fix (None if no tags), for logging
        self.fix_result = None          # what happened to it: "used", "rejected", "reset", "bad_reproj"
        if fix is not None:
            used = [d.corners for d in dets if d.tag_id in fix.tag_ids]
            self.fix_limit = reproj_limit(used, c["max_reproj_px"], c["reproj_tag_frac"])
            if fix.reprojection_error > self.fix_limit:
                fix, self.fix_result = None, "bad_reproj"   # corners don't match the map
        if fix is not None:
            self.last_fix = fix
            R = fix.covariance + np.diag([c["tag_floor_xy"] ** 2] * 2 + [c["tag_floor_heading"] ** 2])
            z = [fix.x, fix.y, fix.heading]
            if self.ekf.update(z, R, gate=c["gate"]):
                self._rejects, self.fix_result = 0, "used"
            else:
                self._rejects += 1
                self.fix_result = "rejected"
                if self._rejects >= c["max_rejects"]:   # filter has lost track: trust the tags
                    self.log("Localization: tag fixes disagree with odometry, resetting to tags")
                    self.ekf = PlanarEKF(z, R)
                    self._history.clear()   # poses from before the jump don't match the new frame
                    self._rejects, self.fix_result = 0, "reset"

    def _after_update(self, dets):
        c = self.cfg
        self._history.append((self._last_loop_t, *self.ekf.x))   # after this loop's fix, if any
        while self._history[-1][0] - self._history[0][0] > 1.0:
            self._history.popleft()

        P = self.ekf.P
        pos_std, head_std = math.sqrt(P[0, 0] + P[1, 1]), math.sqrt(P[2, 2])
        steady = abs(self.turn_rate) < c["map_max_turn_rate"]   # heading is least certain mid-turn (and images blur)
        # Why new tags aren't being collected right now (None if they are), for display.
        if self.map_frozen:
            self.mapping_paused = "map locked (reset map to map again)"
        elif pos_std >= c["map_max_pose_std"]:
            self.mapping_paused = (f"position uncertain (\u00b1{pos_std * 100:.0f} cm, need "
                                   f"{c['map_max_pose_std'] * 100:.0f}): keep a green tag in view")
        elif head_std >= c["map_max_heading_std"]:
            self.mapping_paused = (f"heading uncertain (\u00b1{math.degrees(head_std):.1f} deg, need "
                                   f"{math.degrees(c['map_max_heading_std']):.1f})")
        elif not steady:
            self.mapping_paused = "turning"
        else:
            self.mapping_paused = None
        if self.mapping_paused is None:
            # Each sighting goes with where the robot was when its frame was taken: detection
            # runs a frame or two behind, and while driving the robot has moved on since.
            def T_at(t):
                x, y, th = self._pose_at(t)
                return pose_to_transform(x, y, 0.0, yaw=th)
            self._map(dets, T_at)

    def _smoother_update(self, dets):
        """Raw tag corners into the sliding window, then the newest pose back into the EKF state."""
        c, sm = self.cfg, self.smoother
        mapped = [d for d in dets if d.tag_id in self.tag_map]
        # Single-frame fix: shown on the map and logged, and used to restart if the window loses track.
        # It costs about as much as the window itself, so only every few loops unless tags are being rejected.
        self._fix_count = getattr(self, "_fix_count", 0) + 1
        want_fix = mapped and (self._rejects > 0 or self._fix_count % c.get("smoother_fix_every", 4) == 0)
        fix = self.localizer.localize(mapped, prior=self.ekf.x) if want_fix else None
        self.fix, self.fix_result = fix, None
        if fix is not None:
            self.last_fix = fix
        if not mapped:
            return
        groups = {}
        for d in mapped:
            groups.setdefault(d.t, []).append(d)
        new = []   # this loop's observations
        for t in sorted(groups):
            new += sm.add(t, self._odo_at(t), groups[t], self._pose_at(t), self.ekf.P) or []
        for o in new:
            o["limit"] = reproj_limit(o["px"], c["max_reproj_px"], c["reproj_tag_frac"])
        if not sm.nodes:
            return
        saved = [n["x"].copy() for n in sm.nodes]
        saved_out = [(o, o["out"]) for n in sm.nodes for o in n["obs"]]
        sm.solve()
        # Outliers: detections still missing by more than the limit are left out, then solve again.
        limit = lambda o: o["limit"]
        dropped = [o for o, rms in sm.obs_rms() if rms > limit(o)]
        for o in dropped:
            o["out"] = True
        if dropped:
            sm.solve()
        # Gate, like the EKF's: if this loop's tags drag the estimate further than the predicted
        # uncertainty allows (a single far tag fitting a mirror pose, a moved tag), leave them out.
        if new and any(not o["out"] for o in new):
            d = self._now_pose() - self.ekf.x
            d[2] = wrap_angle(d[2])
            fl = c["smoother_gate_floor"]
            S = self.ekf.P + np.diag([fl[0] ** 2, fl[0] ** 2, fl[1] ** 2])
            if d @ np.linalg.solve(S, d) > c["gate"]:
                for o, out in saved_out:   # undo the outlier calls made at the rejected solution
                    o["out"] = out
                for o in new:
                    o["out"] = True
                for n, x in zip(sm.nodes, saved):
                    n["x"] = x
                sm.solve()
        used = [o for o in new if not o["out"]]
        self.fix_limit = max((limit(o) for o in new), default=None)
        if self.map_frozen:
            self._watch_tags(new, bool(used))
        if new and not used:
            self.fix_result = "bad_reproj"
            self._rejects += 1
            if self._rejects >= c["max_rejects"] and fix is not None and fix.reprojection_error <= (self.fix_limit or 0):
                self.log("Localization: tags disagree with the estimate, restarting from the tags")
                R = fix.covariance + np.diag([c["tag_floor_xy"] ** 2] * 2 + [c["tag_floor_heading"] ** 2])
                self.ekf = PlanarEKF([fix.x, fix.y, fix.heading], R)
                self._history.clear()
                sm.clear()
                self._rejects, self.fix_result = 0, "reset"
            return
        if new:
            self._rejects, self.fix_result = 0, "used"
        self.ekf.x = self._now_pose()
        x_new, P = sm.newest()
        if fix is None and used:   # for the status line: which tags the window used, and how well they fit
            rms = [r for o, r in sm.obs_rms() if any(o is u for u in used)]
            self.fix = TagPose(t=sm.nodes[-1]["t"], x=float(x_new[0]), y=float(x_new[1]), heading=wrap_angle(float(x_new[2])),
                               covariance=P, tag_ids=tuple(sorted({o["tag"] for o in used})), num_corners=4 * len(used),
                               reprojection_error=float(np.sqrt(np.mean(np.square(rms)))) if rms else 0.0)
        dq = np.maximum(self._odo[2:] - np.asarray(sm.nodes[-1]["odo"][2:]), 0.0)
        self.ekf.P = P + np.diag([dq[0], dq[0], dq[1]])

    def _now_pose(self):
        """The window's newest pose moved forward to now with odometry."""
        node = self.smoother.nodes[-1]
        x = _predict(node["x"], node["odo"], self._odo)
        return np.array([x[0], x[1], wrap_angle(x[2])])

    def _watch_tags(self, new, any_used):
        """With the map locked, a tag that keeps missing while others fit has probably been moved.
        It is only reported: each of its sightings is already left out as an outlier, and ignoring it
        for good could throw away a good tag while the estimate is briefly off."""
        for o in new:
            q = self._tag_outs.setdefault(o["tag"], deque(maxlen=20))
            q.append(o["out"])
            if o["tag"] not in self.suspect_tags and len(q) >= 10 and sum(q) >= 0.7 * len(q) and any_used:
                self.suspect_tags.add(o["tag"])
                self.log(f"Localization: tag {o['tag']} keeps disagreeing with the map (moved?)."
                         " Run localize (360) to map it again")

    def _odo_at(self, t):
        """Cumulative odometry (distance, heading, q_xy, q_th) at time t, interpolated."""
        log = self._odo_log
        if t >= log[-1][0]:
            return tuple(log[-1][1:])
        if t <= log[0][0]:
            return tuple(log[0][1:])
        k = next(i for i in range(len(log) - 1, 0, -1) if log[i - 1][0] <= t)
        (t0, *a), (t1, *b) = log[k - 1], log[k]
        f = (t - t0) / max(t1 - t0, 1e-9)
        return tuple(ai + f * (bi - ai) for ai, bi in zip(a, b))

    # Helpers

    def _pose_at(self, t):
        """EKF pose (x, y, heading) at time t, interpolated from the last second of loops."""
        h = self._history
        if not h or t >= h[-1][0]:
            return tuple(self.ekf.x)
        if t <= h[0][0]:
            return h[0][1:]
        k = next(i for i in range(len(h) - 1, 0, -1) if h[i - 1][0] <= t)
        (t0, *a), (t1, *b) = h[k - 1], h[k]
        f = (t - t0) / max(t1 - t0, 1e-9)
        return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * wrap_angle(b[2] - a[2]))

    def _map(self, dets, T_world_chassis, fit=True):
        """Feed sightings of unmapped tags to the tag map. T_world_chassis: a 4x4, or a
        function of a detection's time returning one."""
        for d in dets:
            if d.tag_id in self.tag_map:
                continue
            edges = np.linalg.norm(d.corners - np.roll(d.corners, -1, axis=0), axis=1)
            if edges.min() < self.cfg["map_min_edge_px"]:
                continue   # too small for the detector's corners to be trusted
            T = T_world_chassis(d.t) if callable(T_world_chassis) else T_world_chassis
            if self.tag_map.observe(d.tag_id, d.corners, self.cameras[d.camera_id], T, fit):
                self.log(f"Localization: mapped tag {d.tag_id}")
                self._record_mapping(d.tag_id)

    def _central(self, dets):
        """Detections away from the image edges, where lens calibration errors are largest."""
        frac = self.cfg.get("edge_margin_frac", 0.0)
        if not frac:
            return dets
        out = []
        for d in dets:
            cam = self.cameras.get(d.camera_id)
            if cam is None:
                out.append(d)
                continue
            mx, my = frac * cam.width, frac * cam.height
            u, v = d.corners[:, 0], d.corners[:, 1]
            if u.min() >= mx and u.max() <= cam.width - mx and v.min() >= my and v.max() <= cam.height - my:
                out.append(d)
        return out

    def _record_mapping(self, tag_id):
        """Note how a tag joined the map (for the map log: robot pose, fit quality, sightings)."""
        info = self.tag_map.last_added or {}
        st = info.get("status")
        tag = self.tag_map.tags[tag_id]
        x, y, th = self.ekf.x if self.ekf is not None else (0.0, 0.0, 0.0)
        self.map_events.append(dict(
            t=time.monotonic(), state=self.state, id=tag_id, tag_x=tag.x, tag_y=tag.y, tag_z=tag.z,
            tag_yaw_deg=math.degrees(tag.yaw), lean_deg=math.degrees(tag.lean),
            robot_x=float(x), robot_y=float(y), robot_heading_deg=math.degrees(float(th)),
            range=math.hypot(tag.x - x, tag.y - y),
            pos_std_cm=st.pos_std * 100 if st else "", yaw_std_deg=math.degrees(st.yaw_std) if st else "",
            rms_px=st.rms_px if st else "", sightings=st.sightings if st else "",
            cam_spread_cm=info.get("cam_spread", 0) * 100, view_spread_deg=math.degrees(info.get("view_spread", 0)),
            cameras=" ".join(info.get("cameras", [])),
            ekf_pos_std_cm=math.sqrt(self.ekf.P[0, 0] + self.ekf.P[1, 1]) * 100 if self.ekf is not None else 0,
            ekf_heading_std_deg=math.degrees(math.sqrt(self.ekf.P[2, 2])) if self.ekf is not None else 0))

    def _odometry_deltas(self):
        """(distance forward, heading change) since the last call.

        Heading comes from the gyro while it is fresh. The gyro reports at 20 Hz and this
        runs at 50 Hz, so its heading change arrives in steps on the loops with a new sample.
        Encoder heading is kept since the last sample, so a turn made while the gyro goes
        quiet is not lost when it is declared lost.
        """
        io = self.io
        now = time.monotonic()
        loop_dt = max(now - self._last_loop_t, 0.02) if self._last_loop_t is not None else 0.02
        self._last_loop_t = now

        left, right = io.get_encoder_positions()
        if hasattr(io, "last_enc_t"):   # IOs that report when encoder data last arrived
            t_enc = io.last_enc_t
            fresh = t_enc is not None and now - t_enc < self.cfg["encoder_timeout"]
            self.encoder_status = "ok" if fresh else "lost"
        d_left, d_right = left - self._last_enc[0], right - self._last_enc[1]
        self._last_enc = (left, right)
        enc_theta = (d_right - d_left) / self.track_width
        d_theta = enc_theta

        yaw, t = getattr(io, "yaw", None), getattr(io, "last_gyro_t", None)
        self.gyro_age = None if t is None else now - t
        if yaw is None:
            # No gyro, or a gyro-capable IO that hasn't heard from it yet.
            self.gyro_status = "lost" if hasattr(io, "last_gyro_t") else "none"
        elif self.gyro_age is not None and self.gyro_age > self.cfg["gyro_timeout"]:
            if self.gyro_status == "ok":
                d_theta += self._enc_since_gyro   # turning the stale gyro missed
            self._enc_since_gyro = 0.0
            self._last_yaw = None   # re-baseline when it comes back (the Arduino may have reset)
            self.gyro_status = "lost"
        else:
            if t is None or t != self._last_gyro_t:   # new sample (IOs without timestamps: every loop)
                d_theta = 0.0 if self._last_yaw is None else wrap_angle(yaw - self._last_yaw)
                if self._last_yaw is not None:
                    span = loop_dt if t is None or self._last_gyro_t is None else max(t - self._last_gyro_t, 0.02)
                    self._gyro_rate = d_theta / span
                self._last_yaw, self._last_gyro_t = yaw, t
                self._enc_since_gyro = 0.0
            else:
                d_theta = 0.0
                self._enc_since_gyro += enc_theta
            self.gyro_status = "ok"
        self.turn_rate = self._gyro_rate if self.gyro_status == "ok" else enc_theta / loop_dt
        return (d_left + d_right) / 2, d_theta


def create_localization(io, track_width=None, sim_pose=None):
    """Localization on the real cameras, or on simulated ones when sim_pose is given.

    track_width: wheel separation (m); default wheel_base from config/robot.yaml.
    sim_pose: callable returning the true (x, y, heading) in the startup frame (simulation only).
    """
    from robot.vision.camera import CONFIG_DIR, load_models

    if track_width is None:
        track_width = float(yaml.safe_load((CONFIG_DIR / "robot.yaml").read_text())["wheel_base"])

    if sim_pose is None:
        from robot.vision.tag_detector import TagDetector
        cameras = load_models(CONFIG_DIR / "robot.yaml")
        tag_size = float(yaml.safe_load((CONFIG_DIR / "tags.yaml").read_text())["tag_size"])
        tag_source = TagDetector()
    else:
        from robot.sim.synthetic_camera import SimTagSource, SyntheticCamera
        sim_map = TagMap.from_yaml(CONFIG_DIR / "sim" / "tags_placeholder.yaml")
        cameras = load_models(CONFIG_DIR / "sim" / "camera_mounts.yaml")
        tag_size = sim_map.tag_size
        tag_source = SimTagSource([SyntheticCamera(m, sim_map, noise_px=0.3) for m in cameras.values()], sim_pose)
    return Localization(io, track_width, tag_source, cameras, tag_size)
