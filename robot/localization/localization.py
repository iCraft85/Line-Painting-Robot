"""Localization: the odometry you already have, corrected by AprilTags.

    localization = Localization(Drivetrain.WHEEL_RADIUS)   # robot standing still, tags in view
    pose = localization.get_position(drivetrain.get_pose())   # every loop

Creating it opens the cameras and measures the tags in view (a few seconds). That spot is (0, 0, 0).
After that a background thread keeps correcting the position with the tags, and adds new tags to its map
as they come into view, so get_position() returns at once.
"""

import atexit
import math
import threading
import time
import traceback
from collections import deque
from dataclasses import replace

import numpy as np

from .camera import TagDetector, load_config, load_models
from .smoother import WindowSmoother, predict
from .tags import (TagLocalizer, TagMap, edge_lengths, invert, pose_to_transform, refine, reproj_limit,
                   tag_candidates, wrap_angle)


class Localization:
    def __init__(self, wheel_radius, preview=False):
        """wheel_radius: the one your odometry uses (m). If it isn't the real one, distances are corrected.
        preview: show the map and both cameras in a browser, at the address it prints."""
        c = self.cfg = load_config("localization")
        self.scale = load_config("robot")["wheel_radius"] / wheel_radius
        self.cameras = load_models()
        self.tag_map = TagMap(load_config("tags")["tag_size"], max_pos_std=c["map_max_tag_std"],
                              max_yaw_std=c["map_max_tag_yaw_std"], max_rms_px=c["map_max_rms_px"],
                              rms_tag_frac=c["reproj_tag_frac"])
        self.localizer = TagLocalizer(self.cameras, self.tag_map, c["pixel_sigma"])
        self.smoother = WindowSmoother(self.cameras, self.tag_map, c["smoother_pixel_sigma"], c["smoother_huber_k"],
                                       c["smoother_span_s"], c["smoother_max_nodes"], c["smoother_xy_rw"],
                                       c["smoother_heading_rw"])
        self.x, self.P = np.zeros(3), np.diag([1e-6] * 3)   # (x, y, heading) and its covariance
        self._last_odometry = None       # (x, y, theta) of the last get_position()
        self._travel = (0.0, 0.0)        # total distance and turn from the odometry (m, rad)
        self._untagged = np.zeros(3)     # (x, y, heading) from the odometry alone, for the preview
        self._corrected = (self.x, self._travel)   # the latest result, and the travel it belongs to
        self._odo = np.zeros(4)          # the travel used so far, and its variances
        self._odo_log, self._pose_log = deque(), deque()   # (time, values) of the last seconds
        self._rejects = 0
        self._stops = []                 # [pose, odometry pose, {(camera, tag id): corners seen}] where it stood still
        self._refined = None             # corrected (tags, camera mounts), for the background thread to take over

        self.seen = {}                   # (camera, tag id) -> newest detection, for the preview
        self._rough = {}                 # (tag id, camera) -> last rough (x, y)s, while it isn't on the map
        self.trail = []                  # (x, y, x, y): corrected position, then from the odometry alone
        self.restart_trail = False       # set it to start both again from the current position
        self.visualizer = None           # main.py's RobotVisualizer: path and paint, for the preview
        self.sensors, self.body = {}, load_config("robot")["body"]   # for the preview: {name: working?}, and the outline
        self.preview, self.keys = preview, ("", 0.0)   # WASD keys held in the browser, and when

        self.tags = TagDetector()
        atexit.register(self.tags.close)
        if preview:
            from .preview import start_preview
            start_preview(self)
        self._survey()
        threading.Thread(target=self._run, daemon=True).start()

    def get_position(self, odometry):
        """The robot's position: {"x", "y", "theta"} in m and rad, from where it started (x forward, y left,
        counter-clockwise positive). odometry: your own {"x", "y", "theta"}. Call it every loop."""
        x, y, th = odometry["x"], odometry["y"], odometry["theta"]
        x0, y0, th0 = self._last_odometry or (x, y, th)
        self._last_odometry = (x, y, th)
        turn = wrap_angle(th - th0)
        forward = (x - x0) * math.cos(th0 + turn / 2) + (y - y0) * math.sin(th0 + turn / 2)
        self._travel = (self._travel[0] + forward * self.scale, self._travel[1] + turn)
        if self.restart_trail:
            self._untagged, self.trail, self.restart_trail = np.array(self.position()), [], False
        self._untagged = predict(self._untagged, (0.0, 0.0), (forward * self.scale, turn))

        x, y, th = self.position()
        return {"x": x, "y": y, "theta": th}

    def position(self):
        """(x, y, heading): the latest correction, moved on by the odometry since."""
        pose, travel = self._corrected
        x, y, th = predict(pose, travel, self._travel)
        return float(x), float(y), wrap_angle(float(th))

    def rough_tags(self):
        """{(tag id, camera): (x, y)} of the tags not on the map yet, roughly, as each camera saw them."""
        return {key: np.median(list(seen), axis=0) for key, seen in list(self._rough.items())
                if key[0] not in self.tag_map and len(seen) >= 5}   # fewer may be a false detection

    def _run(self):
        while True:
            start = time.monotonic()
            try:
                self._update()
            except Exception:   # keep going on odometry, but say so
                traceback.print_exc()
            time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))

    def _update(self):
        if self._refined:   # the tags moved: find the position again from them
            (tags, mounts), self._refined = self._refined, None
            self.tag_map.tags = {**self.tag_map.tags, **tags}
            self.tag_map.sightings.clear()   # they used the old camera mounts
            self.tag_map.pending.clear()
            for c, (T, _) in mounts.items():   # the same dicts are used by the smoother and the localizer
                self.cameras[c] = replace(self.cameras[c], T_chassis_cam=T)
                self.smoother._T_cam_chassis[c] = self.localizer._T_cam_chassis[c] = invert(T)
            self.smoother.clear()
            self.P = np.diag([0.05 ** 2] * 3)
        now, travel = time.monotonic(), self._travel
        self._move(now, *(np.array(travel) - self._odo[:2]))
        dets = self._detections()
        self._correct(now, [d for d in dets if d.tag_id in self.tag_map])
        self._corrected = (self.x, travel)
        self._pose_log.append((now, *self.x))
        self.trail.append((*self.x[:2], *self._untagged[:2]))
        while now - self._pose_log[0][0] > 1.0:
            self._pose_log.popleft()
        if self._good_enough_to_map(now):
            self._measure_new_tags(dets)
        self._remember_stop(now, dets)

    def _detections(self):
        """New tag detections, without those at the image edges, where the lens calibration is weakest."""
        out = []
        for d in self.tags.poll():
            self.seen[d.camera_id, d.tag_id] = d
            cam = self.cameras[d.camera_id]
            if d.tag_id not in self.tag_map:
                x, y, th = self._pose_at(d.t)
                for T in tag_candidates(d.corners, cam, self.tag_map.tag_size)[:1]:
                    self._rough.setdefault((d.tag_id, d.camera_id), deque(maxlen=30)).append(
                        (pose_to_transform(x, y, yaw=th) @ cam.T_chassis_cam @ T)[:2, 3])
            if self._inside(d):
                out.append(d)
        return out

    def _inside(self, d):
        """Is the whole tag clear of the image edges?"""
        cam, margin = self.cameras[d.camera_id], self.cfg["edge_margin_frac"]
        size = np.array([cam.width, cam.height])
        return bool((d.corners >= margin * size).all() and (d.corners <= (1 - margin) * size).all())

    # The tag map

    def _survey(self):
        """Measure the tags in view while the robot stands still, until at least one is precise enough."""
        print("Localization: hold still, measuring the tags in view")
        loops, started = self.cfg["survey_loops"], time.monotonic()
        while not len(self.tag_map):
            while loops > 0:
                dets = self._detections()
                self._measure_new_tags(dets, fit=False)
                if self.tag_map.sightings:   # counts from the first tag seen
                    loops -= 1
                elif time.monotonic() - started > 5.0:
                    print("Localization: no tags in view, trying other exposures")
                    for _ in self.tags.tune_exposure():
                        time.sleep(0.02)
                    started = time.monotonic()
                time.sleep(0.02)
            if not self.tag_map.try_add_all():
                print("Localization: not precise enough yet, hold still: " + (", ".join(
                    f"tag {i} +-{s.pos_std * 100:.1f} cm" + (" (sightings disagree: run tools/calibrate_mounts.py)"
                                                            if s.rms_px > s.rms_limit_px else "")
                    for i, s in sorted(self.tag_map.pending.items())) or "tags too far away"))
                loops = self.cfg["survey_loops"] // 2
        print(f"Localization: ready, tags {self.tag_map.ids}")
        self._odo_log.append((time.monotonic(), *self._odo))

    def _measure_new_tags(self, dets, fit=True):
        """Feed sightings to the map, each with where the robot was when that frame was taken."""
        for d in dets:
            if d.tag_id not in self.tag_map and edge_lengths(d.corners).min() >= self.cfg["map_min_edge_px"]:
                x, y, th = self._pose_at(d.t)
                if self.tag_map.observe(d.tag_id, d.corners, self.cameras[d.camera_id], pose_to_transform(x, y, yaw=th), fit):
                    print(f"Localization: added tag {d.tag_id}")

    def _remember_stop(self, now, dets):
        """While standing still, keep what the cameras see, for refine_map()."""
        if np.abs(self._odo[:2] - self._odo_at(now - 0.5)[:2]).max() > 0.005:
            return
        odometry = self._untagged
        if not self._stops or np.abs(odometry - self._stops[-1][1]).max() > 0.01:
            self._stops.append([self.x, odometry, {}])
        self._stops[-1][0] = self.x
        for d in dets:
            corners = self._stops[-1][2].setdefault((d.camera_id, d.tag_id), [])
            if len(corners) < 30 and edge_lengths(d.corners).min() >= self.cfg["map_min_edge_px"]:
                corners.append(d.corners)

    def seen_enough(self, sightings):
        """Standing still: has every usable tag in view been seen this often from here? More doesn't help,
        because sightings from one place share most of their error."""
        stop = self._stops[-1] if self._stops else None
        if stop is None or np.abs(self._untagged - stop[1]).max() > 0.01:
            return False   # still settling
        now = time.monotonic()
        return all(len(stop[2].get(key, ())) >= sightings for key, d in list(self.seen.items())
                   if now - d.t < 0.5 and self._inside(d) and edge_lengths(d.corners).min() >= self.cfg["map_min_edge_px"])

    def in_view(self, tag_id):
        return any(i == tag_id and time.monotonic() - d.t < 0.7 for (_, i), d in list(self.seen.items()))

    def refine_map(self):
        """Correct all tag positions and the camera tilts together, from everything seen while standing still.
        Also adds the tags that aren't on the map yet, where that makes them precise enough. Their sightings often
        disagree only because of the camera tilts, so on their own they would never get there."""
        stops = [(pose, odometry, {key: np.median(c, axis=0) for key, c in list(seen.items()) if len(c) >= 5})
                 for pose, odometry, seen in list(self._stops)]
        stops = [s for k, s in enumerate(stops) if s[2] or k == 0]
        mapped = dict(self.tag_map.tags)
        limit, skip = self.cfg["map_max_rms_px"], set()
        while True:   # a new tag that doesn't fit (it was moved, or isn't one) must not bend the map: again without it
            used = [(pose, odometry, {key: px for key, px in seen.items() if key[1] not in skip}) for pose, odometry, seen in stops]
            new = {i for _, _, seen in used for _, i in seen} - set(mapped)
            result = refine(self.tag_map, self.cameras, used) if stops else None
            good = result is not None and result[2] <= limit
            bad = {i for i in new if i in result[4] and result[4][i].rms_px > result[4][i].rms_limit_px} if good else new
            if not bad:
                break
            skip |= bad
        if not good:
            print("Localization: could not correct the map, keeping it as it is" + (f" ({result[2]:.1f} px)" if result else ""))
            return
        tags, before, after, mounts, fits = result
        tags = {i: t for i, t in tags.items() if i in mapped or (
            fits[i].pos_std <= self.tag_map.max_pos_std and fits[i].yaw_std <= self.tag_map.max_yaw_std)}
        moved = {i: math.dist((t.x, t.y), (mapped[i].x, mapped[i].y)) for i, t in tags.items() if i in mapped}
        worst, added = max(moved, key=moved.get, default=None), sorted(set(tags) - set(mapped))
        print(f"Localization: map corrected from {len(stops)} stops, error {before:.1f} -> {after:.1f} px, "
              + (f"tag {worst} moved most, {100 * moved[worst]:.1f} cm, " if moved else "") + "camera tilt "
              + ", ".join(f"{c} {tilt:.1f} deg" for c, (_, tilt) in mounts.items())
              + (f", added tags {added}" if added else ""))
        self._refined = tags, mounts

    def _good_enough_to_map(self, now):
        """A new tag inherits the robot's error, so only add tags while the position is good and it isn't turning."""
        c = self.cfg
        turn_rate = (self._odo[1] - self._odo_at(now - 0.2)[1]) / 0.2
        return (math.sqrt(self.P[0, 0] + self.P[1, 1]) < c["map_max_pose_std"]
                and math.sqrt(self.P[2, 2]) < c["map_max_heading_std"] and abs(turn_rate) < c["map_max_turn_rate"])

    # Tracking

    def _move(self, now, distance, turn):
        """Move the estimate with the odometry and grow its uncertainty."""
        c = self.cfg
        var_xy = c["odom_xy_std"] ** 2 * abs(distance) + c["unsensed_xy_std"] ** 2
        var_th = (c["odom_heading_std_dist"] ** 2 * abs(distance) + c["odom_heading_std_turn"] ** 2 * abs(turn)
                  + c["unsensed_heading_std"] ** 2)
        mid = self.x[2] + turn / 2
        F = np.array([[1.0, 0.0, -distance * math.sin(mid)], [0.0, 1.0, distance * math.cos(mid)], [0.0, 0.0, 1.0]])
        self.P = F @ self.P @ F.T + np.diag([var_xy, var_xy, var_th])
        self._set_pose(predict(self.x, (0.0, 0.0), (distance, turn)))
        self._odo = self._odo + [distance, turn, var_xy, var_th]
        self._odo_log.append((now, *self._odo))
        while now - self._odo_log[0][0] > 5.0:
            self._odo_log.popleft()

    def _set_pose(self, x):
        self.x = np.array([x[0], x[1], wrap_angle(x[2])])   # a new array: get_position() may be using the old one

    def _correct(self, now, dets):
        """Put the new tag corners in the window, solve it, and take over its newest pose."""
        c, sm = self.cfg, self.smoother
        if not dets:
            return
        new = []
        for t in sorted({d.t for d in dets}):
            new += sm.add(t, self._odo_at(t), [d for d in dets if d.t == t], self._pose_at(t), self.P)
        for o in new:
            o["limit"] = reproj_limit(o["px"], c["max_reproj_px"], c["reproj_tag_frac"])
        before = [n["x"] for n in sm.nodes]
        out_before = [(o, o["out"]) for n in sm.nodes for o in n["obs"]]
        sm.solve()
        outliers = [o for o, rms in sm.obs_rms() if rms > o["limit"]]
        for o in outliers:
            o["out"] = True
        if outliers:
            sm.solve()

        # Gate: tags that drag the estimate further than its uncertainty allows are left out.
        if any(not o["out"] for o in new):
            jump = self._window_pose_now() - self.x
            jump[2] = wrap_angle(jump[2])
            floor_xy, floor_th = c["smoother_gate_floor"]
            S = self.P + np.diag([floor_xy ** 2, floor_xy ** 2, floor_th ** 2])
            if jump @ np.linalg.solve(S, jump) > c["gate"]:
                for o, out in out_before:
                    o["out"] = out
                for o in new:
                    o["out"] = True
                for n, x in zip(sm.nodes, before):
                    n["x"] = x
                sm.solve()

        if new and all(o["out"] for o in new):
            self._rejects += 1
            if self._rejects >= c["max_rejects"]:
                self._restart(dets, max(o["limit"] for o in new))
            return
        if new:
            self._rejects = 0
        self._set_pose(self._window_pose_now())
        _, _, var_xy, var_th = np.maximum(self._odo - np.asarray(sm.nodes[-1]["odo"]), 0.0)
        self.P = sm.newest()[1] + np.diag([var_xy, var_xy, var_th])

    def _restart(self, dets, limit):
        """The tags have disagreed for a while (the robot was picked up, or slipped): start again from them."""
        c, fix = self.cfg, self.localizer.localize(dets, prior=self.x)
        if fix is not None and fix.reprojection_error <= limit:
            print("Localization: tags disagree with the odometry, restarting from the tags")
            self._set_pose((fix.x, fix.y, fix.heading))
            self.P = fix.covariance + np.diag([c["tag_floor_xy"] ** 2] * 2 + [c["tag_floor_heading"] ** 2])
            self._pose_log.clear()
            self.smoother.clear()
            self._rejects = 0

    def _window_pose_now(self):
        """The newest node's pose, moved on to now with the odometry since."""
        node = self.smoother.nodes[-1]
        return predict(node["x"], node["odo"], self._odo)

    def _odo_at(self, t):
        return _interpolate(self._odo_log, t)

    def _pose_at(self, t):
        log = self._pose_log
        return _interpolate(log, t, heading=2) if log and t < log[-1][0] else tuple(self.x)


def _interpolate(log, t, heading=None):
    """Values at time t from a log of (time, *values). heading: index of the value that is an angle."""
    if t >= log[-1][0]:
        return log[-1][1:]
    if t <= log[0][0]:
        return log[0][1:]
    k = next(i for i in range(len(log) - 1, 0, -1) if log[i - 1][0] <= t)
    (t0, *a), (t1, *b) = log[k - 1], log[k]
    f = (t - t0) / max(t1 - t0, 1e-9)
    return tuple(u + f * (wrap_angle(v - u) if i == heading else v - u) for i, (u, v) in enumerate(zip(a, b)))
