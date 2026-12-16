"""Images for watching localization in the browser (see robot/debug/web_preview.py).

top_down(est): map view in the startup frame. Forward from the start is up the page.
    Solid robot + trail = EKF estimate. Outline robot = latest raw tag fix.
    Tags: green = seen now, gray = mapped but not seen. Ellipse = 2-sigma position.
    Unmapped tags in view: where each camera alone puts the tag right now (cyan = left,
    magenta = right), from the current pose estimate. If the two don't overlap, the cameras
    disagree; if each one jumps as you drive, sightings from different spots disagree.
camera(frame, dets, tag_map): camera image with tags outlined, green if mapped,
    yellow if still being mapped (labelled with its current position uncertainty).
"""

import math
from collections import deque

import cv2
import numpy as np

from robot.geometry import pose_to_transform
from robot.vision.tag_map import solve_tag, tag_candidates, tag_params

SIZE = 640
BODY = np.array([[0.25, 0.30], [0.25, -0.30], [-0.15, -0.30], [-0.15, 0.30]])  # chassis outline (m)
GREEN, YELLOW, GRAY, BLUE, ORANGE, WHITE = (80, 220, 80), (0, 220, 255), (130, 130, 130), (255, 170, 60), (0, 140, 255), (235, 235, 235)
RED, GHOST = (70, 70, 235), (200, 200, 200)   # BGR
PAINT = (230, 90, 240)                         # painted path (pink)
ODOM = (60, 200, 255)                          # Mason's own odometry (amber)
DISAGREE_M = 0.05                              # mapped tag seen this far from its map spot: show it,
DISAGREE_PER_M = 0.03                          # plus this per metre of distance (far tags are noisier)
CAM_COLORS = {"left": (255, 255, 0), "right": (255, 0, 255)}   # BGR: cyan, magenta


class TopDown:
    def __init__(self, est):
        self.est = est
        self.trail = deque(maxlen=600)

    def draw(self, seen_ids=(), extra_lines=(), dets=(), chips=(), ghost=None, route=None):
        """dets: detections in view now; unmapped ones are drawn as each camera places them.
        extra_lines: text lines, or (text, BGR colour). chips: [(text, colour)] status boxes.
        ghost: (x, y, heading) to draw as a faint robot outline (the marked origin), or None.
        route: {"path": planned [(x, y)] or None, "trail": painted [(x, y)], "goal": (x, y) or None}."""
        est = self.est
        p = est.get_pose()
        guesses = self._single_camera_tags(p, dets)
        checks = self._mapped_tag_checks(p, dets)
        self.trail.append((p["x"], p["y"]))

        # Fit the view around the start, the robot and every tag; at least 3 m across.
        pts = ([(0.0, 0.0), (p["x"], p["y"])] + [(t.x, t.y) for t in est.tag_map.tags.values()]
               + [g[2][:2] for g in guesses] + ([tuple(ghost[:2])] if ghost is not None else [])
               + (list(route["path"] or []) if route else []))
        pts = np.array(pts)
        pts = pts[np.isfinite(pts).all(axis=1)]
        center = (pts.min(axis=0) + pts.max(axis=0)) / 2
        span = max(3.0, *(pts.max(axis=0) - pts.min(axis=0) + 1.0))
        scale = (SIZE - 40) / span

        def px(x, y):  # world (x forward, y left) -> pixel (x forward = up)
            return (int(SIZE / 2 - (y - center[1]) * scale), int(SIZE / 2 - (x - center[0]) * scale))

        img = np.full((SIZE, SIZE, 3), 30, np.uint8)
        step = 0.5
        half = span / 2 + step
        if span / step < 200:   # a diverged pose can make the view huge; skip the grid then
            for g in np.arange(math.floor((center[0] - half) / step) * step, center[0] + half, step):
                cv2.line(img, px(g, center[1] - half), px(g, center[1] + half), (50, 50, 50), 1)
            for g in np.arange(math.floor((center[1] - half) / step) * step, center[1] + half, step):
                cv2.line(img, px(center[0] - half, g), px(center[0] + half, g), (50, 50, 50), 1)
        cv2.drawMarker(img, px(0, 0), GRAY, cv2.MARKER_CROSS, 14, 1)

        for i, t in est.tag_map.tags.items():
            half = est.tag_map.right(i)[:2] * est.tag_map.tag_size / 2
            n = est.tag_map.normal(i)[:2]
            color = GREEN if i in seen_ids else GRAY
            cv2.line(img, px(t.x - half[0], t.y - half[1]), px(t.x + half[0], t.y + half[1]), color, 4)
            cv2.line(img, px(t.x, t.y), px(t.x + 0.12 * n[0], t.y + 0.12 * n[1]), color, 1)
            label = str(i) + (f" lean {math.degrees(t.lean):.0f}" if abs(t.lean) > math.radians(5) else "")
            cv2.putText(img, label, px(t.x - 0.2 * n[0], t.y - 0.2 * n[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        for cam_id, tag_id, (x, y, _z, yaw) in guesses:
            color = CAM_COLORS.get(cam_id, YELLOW)
            r = np.array([-math.sin(yaw), math.cos(yaw)]) * est.tag_map.tag_size / 2
            n = np.array([math.cos(yaw), math.sin(yaw)])
            cv2.line(img, px(x - r[0], y - r[1]), px(x + r[0], y + r[1]), color, 3)
            cv2.line(img, px(x, y), px(x + 0.12 * n[0], y + 0.12 * n[1]), color, 1)
            label = ("L" if cam_id == "left" else "R") + str(tag_id)
            off = 0.22 if cam_id == "left" else 0.34   # keep the two labels apart
            cv2.putText(img, label, px(x - off * n[0], y - off * n[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        worst = {}
        all_shifted = any(t.startswith("all tags") for t in self._disagreement_text(checks))
        for cam_id, tag_id, (x, y), (mx, my), gap, limit in checks:   # mapped tags seen somewhere else
            if gap < limit and not (all_shifted and gap >= DISAGREE_M):
                continue
            cv2.line(img, px(mx, my), px(x, y), RED, 2, cv2.LINE_AA)
            cv2.circle(img, px(x, y), 5, CAM_COLORS.get(cam_id, RED), 2, cv2.LINE_AA)   # cyan L / magenta R
            if gap > worst.get(tag_id, (0,))[0]:
                worst[tag_id] = (gap, x, y)
        for tag_id, (gap, x, y) in worst.items():   # one label per tag: its worst camera
            q = px(x, y)
            cv2.putText(img, f"{gap * 100:.0f} cm", (q[0] + 8, q[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED, 1, cv2.LINE_AA)

        trail = [q for q in self.trail if math.isfinite(q[0] + q[1])]
        if len(trail) > 1:
            cv2.polylines(img, [np.array([px(*q) for q in trail], np.int32)], False, (90, 90, 160), 1)

        if ghost is not None and all(math.isfinite(v) for v in ghost):
            self._ghost(img, px, *ghost)
        if route:
            self._route(img, px, route)
        fix = est.last_fix
        if fix is not None and math.isfinite(fix.x + fix.y + fix.heading):
            self._robot(img, px, fix.x, fix.y, fix.heading, ORANGE, filled=False)
        if est.ekf is not None and np.isfinite(est.ekf.x).all() and np.isfinite(est.ekf.P).all():
            self._robot(img, px, p["x"], p["y"], p["theta"], BLUE, filled=True)
            self._ellipse(img, px, scale, p["x"], p["y"], est.ekf.P[:2, :2])

        return self._panel(img, p, seen_ids, extra_lines, chips, guesses, bool(route and route.get("odom")), checks)

    def _panel(self, img, p, seen_ids, extra_lines, chips, guesses, odom=False, checks=()):
        """Text in its own band above the map (pose, status chips, test lines, warnings) and a
        colour legend below. Returns the stacked image."""
        est = self.est
        rows = []   # (kind, content): "big" text, "chips" [(text, color)], or "line" (text, color)
        rows.append(("big", f"{est.state.upper()}   x {p['x'] * 100:+.1f}   y {p['y'] * 100:+.1f} cm   "
                            f"hdg {math.degrees(p['theta']):+.1f} deg"))
        fix_chip = None
        now_fix, last_fix = getattr(est, "fix", None), est.last_fix
        result = getattr(est, "fix_result", None)
        if now_fix is not None and (not result or result == "used"):
            fix_chip = (f"tags {list(now_fix.tag_ids)}  {now_fix.reprojection_error:.1f} px", GREEN)
        elif now_fix is not None:
            limit = getattr(est, "fix_limit", None)
            why = f"{result}" + (f", limit {limit:.1f} px" if result == "bad_reproj" and limit else "")
            fix_chip = (f"tags {list(now_fix.tag_ids)} REJECTED ({why})", RED)
        elif last_fix is not None:
            fix_chip = ("no tags this frame", GRAY)
        # Tag fix first (it says whether the tags are correcting the estimate), then the rest,
        # wrapped onto more rows if they don't fit.
        row, x = [], 10
        for chip in ([fix_chip] if fix_chip else []) + list(chips):
            w = cv2.getTextSize(chip[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 22
            if row and x + w > SIZE - 10:
                rows.append(("chips", row))
                row, x = [], 10
            row.append(chip)
            x += w
        if row:
            rows.append(("chips", row))
        for item in extra_lines:
            text, color = (item, WHITE) if isinstance(item, str) else item
            rows.append(("line", (text, color)))
        paused = getattr(est, "mapping_paused", None)
        unmapped_seen = [i for i in seen_ids if i not in est.tag_map]
        if paused and unmapped_seen:
            rows.append(("line", (f"new tags {unmapped_seen} on hold: " + paused.replace("±", "+-"), ORANGE)))
        for i, st in sorted(est.tag_map.pending.items()):
            if st.rms_px > st.rms_limit_px:
                why = f"sightings disagree by {st.rms_px:.1f} px (camera tilt? run calibrate_mounts)"
            elif st.pos_std > est.tag_map.max_pos_std:
                why = f"position +-{st.pos_std * 100:.1f} cm (need {est.tag_map.max_pos_std * 100:.0f})"
            else:   # position is fine; the facing angle isn't pinned down yet
                why = (f"angle +-{math.degrees(st.yaw_std):.1f} deg (need {math.degrees(est.tag_map.max_yaw_std):.0f}): "
                       "see it from another angle or closer")
            rows.append(("line", (f"tag {i} not mapped: {why}, {st.sightings} sightings", YELLOW)))
        rows += [("line", (text, RED)) for text in self._disagreement_text(checks)]

        heights = {"big": 34, "chips": 32, "line": 22}
        panel = np.full((10 + sum(heights[k] for k, _ in rows), SIZE, 3), 22, np.uint8)
        y = 8
        for kind, content in rows:
            if kind == "big":
                cv2.putText(panel, content, (10, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
            elif kind == "chips":
                x = 10
                for text, color in content:
                    w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
                    if x + w + 16 > SIZE:
                        break
                    dark = tuple(int(c * 0.25) for c in color)
                    cv2.rectangle(panel, (x, y + 3), (x + w + 14, y + 27), dark, -1)
                    cv2.rectangle(panel, (x, y + 3), (x + w + 14, y + 27), color, 1)
                    cv2.putText(panel, text, (x + 7, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                    x += w + 22
            else:
                text, color = content
                cv2.putText(panel, text, (10, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            y += heights[kind]

        legend = np.full((30, SIZE, 3), 22, np.uint8)
        items = [("estimate", BLUE), ("tag fix", ORANGE), ("origin", GHOST), ("mapped tag", GREEN), ("paint", PAINT)]
        if odom:
            items += [("Mason odometry", ODOM)]
        if guesses:
            items += [("left cam guess", CAM_COLORS["left"]), ("right cam guess", CAM_COLORS["right"])]
        x = 10
        for text, color in items:
            cv2.rectangle(legend, (x, 10), (x + 12, 22), color, -1)
            cv2.putText(legend, text, (x + 17, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
            x += 30 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        cv2.putText(legend, "grid 0.5 m", (SIZE - 85, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)
        sep = np.full((2, SIZE, 3), 70, np.uint8)
        return np.vstack([panel, sep, img, sep, legend])

    def _mapped_tag_checks(self, p, dets):
        """For mapped tags in view: where each camera alone, with the current pose estimate, puts
        the tag now. [(camera_id, tag_id, seen (x, y), map (x, y), gap m, threshold m)]. A flat tag can fit two
        mirror poses; the one nearest its map spot is used."""
        est = self.est
        T_world_chassis = pose_to_transform(p["x"], p["y"], 0.0, yaw=p["theta"])
        out = []
        for d in dets:
            model = est.cameras.get(d.camera_id)
            if d.tag_id not in est.tag_map or model is None:
                continue
            m = est.tag_map.center(d.tag_id)[:2]
            limit = DISAGREE_M + DISAGREE_PER_M * math.hypot(m[0] - p["x"], m[1] - p["y"])
            best = None
            for T in tag_candidates(d.corners, model, est.tag_map.tag_size):
                x, y = tag_params(T_world_chassis @ model.T_chassis_cam @ T)[:2]
                gap = math.hypot(x - m[0], y - m[1])
                if math.isfinite(gap) and (best is None or gap < best[4]):
                    best = (d.camera_id, d.tag_id, (x, y), (float(m[0]), float(m[1])), gap, limit)
            if best is not None:
                out.append(best)
        return out

    @staticmethod
    def _disagreement_text(checks):
        """One line about mapped tags seen away from their map spots, or none."""
        if len({c[1] for c in checks}) >= 2:
            # Several tags all shifted the same way: the robot's estimate is off, not the tags.
            shifts = np.array([[c[2][0] - c[3][0], c[2][1] - c[3][1]] for c in checks])
            mean = shifts.mean(axis=0)
            if np.linalg.norm(mean) >= DISAGREE_M and np.linalg.norm(shifts - mean, axis=1).max() < 0.05:
                return [f"all tags in view {np.linalg.norm(mean) * 100:.0f} cm off, same way: "
                        "the position estimate is off"]
        off = [c for c in checks if c[4] >= c[5]]
        if not off:
            return []
        tags = sorted({c[1] for c in off})
        worst = max(off, key=lambda c: c[4])
        return [f"tag{'s' if len(tags) > 1 else ''} {', '.join(map(str, tags))} seen up to {worst[4] * 100:.0f} cm "
                "from the map: moved or mis-mapped?"]

    def _single_camera_tags(self, p, dets):
        """[(camera_id, tag_id, (x, y, z, yaw))] for unmapped tags in dets, each solved from one
        camera's image alone and placed with the current pose estimate."""
        est = self.est
        T_world_chassis = pose_to_transform(p["x"], p["y"], 0.0, yaw=p["theta"])
        out = []
        for d in dets:
            model = est.cameras.get(d.camera_id)
            if d.tag_id in est.tag_map or model is None:
                continue
            T = solve_tag(d, model, est.tag_map.tag_size)
            if T is None:
                continue
            params = tag_params(T_world_chassis @ model.T_chassis_cam @ T)
            if all(math.isfinite(v) for v in params):
                out.append((d.camera_id, d.tag_id, params))
        return out

    def _route(self, img, px, route):
        """Planned path dashed, the path actually driven while painting solid, and the current goal."""
        path = route.get("path") or []
        for a, b in zip(path, path[1:]):
            pa, pb = px(*a), px(*b)
            n = max(2, int(math.dist(pa, pb) / 6))
            for k in range(0, n, 2):
                p0 = (int(pa[0] + (pb[0] - pa[0]) * k / n), int(pa[1] + (pb[1] - pa[1]) * k / n))
                p1 = (int(pa[0] + (pb[0] - pa[0]) * (k + 1) / n), int(pa[1] + (pb[1] - pa[1]) * (k + 1) / n))
                cv2.line(img, p0, p1, WHITE, 1, cv2.LINE_AA)
        for k, q in enumerate(path):
            cv2.circle(img, px(*q), 3, WHITE, -1, cv2.LINE_AA)
            if k == 0:
                cv2.putText(img, "start", (px(*q)[0] + 6, px(*q)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
        odom = route.get("odom") or []
        if len(odom) > 1:
            cv2.polylines(img, [np.array([px(*q) for q in odom], np.int32)], False, ODOM, 1, cv2.LINE_AA)
        trail = route.get("trail") or []
        if len(trail) > 1:
            cv2.polylines(img, [np.array([px(*q) for q in trail], np.int32)], False, PAINT, 3, cv2.LINE_AA)
        goal = route.get("goal")
        if goal is not None:
            cv2.circle(img, px(*goal), 8, YELLOW, 2, cv2.LINE_AA)

    def _ghost(self, img, px, x, y, heading):
        """Dashed outline of the robot at the marked origin, with its facing and a label."""
        c, s = math.cos(heading), math.sin(heading)
        pts = [px(x + c * bx - s * by, y + s * bx + c * by) for bx, by in BODY]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            n = max(2, int(math.dist(a, b) / 8))
            for k in range(0, n, 2):   # every other segment: dashed
                p0 = (int(a[0] + (b[0] - a[0]) * k / n), int(a[1] + (b[1] - a[1]) * k / n))
                p1 = (int(a[0] + (b[0] - a[0]) * (k + 1) / n), int(a[1] + (b[1] - a[1]) * (k + 1) / n))
                cv2.line(img, p0, p1, GHOST, 1, cv2.LINE_AA)
        cv2.arrowedLine(img, px(x, y), px(x + 0.3 * c, y + 0.3 * s), GHOST, 1, cv2.LINE_AA, tipLength=0.25)
        cv2.drawMarker(img, px(x, y), GHOST, cv2.MARKER_CROSS, 10, 1)
        cv2.putText(img, "origin", px(x - 0.25 * c, y - 0.25 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GHOST, 1, cv2.LINE_AA)

    def _robot(self, img, px, x, y, heading, color, filled):

        c, s = math.cos(heading), math.sin(heading)
        body = [px(x + c * bx - s * by, y + s * bx + c * by) for bx, by in BODY]
        poly = np.array(body, np.int32)
        if filled:
            overlay = img.copy()
            cv2.fillPoly(overlay, [poly], color)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        cv2.polylines(img, [poly], True, color, 2)
        cv2.arrowedLine(img, px(x, y), px(x + 0.4 * c, y + 0.4 * s), color, 2, tipLength=0.25)
        for cam in self.est.cameras.values():   # camera field-of-view edges
            T = cam.T_chassis_cam
            for u in (0, cam.width):
                ray = T[:3, :3] @ np.array([(u - cam.K[0, 2]) / cam.K[0, 0], 0.0, 1.0])
                ray = ray[:2] / np.linalg.norm(ray[:2])
                ox, oy = T[0, 3], T[1, 3]
                ex, ey = ox + 1.5 * ray[0], oy + 1.5 * ray[1]
                cv2.line(img, px(x + c * ox - s * oy, y + s * ox + c * oy),
                         px(x + c * ex - s * ey, y + s * ex + c * ey), (70, 70, 70), 1)

    def _ellipse(self, img, px, scale, x, y, P):
        vals, vecs = np.linalg.eigh(P)
        axes = tuple(int(max(1, 2 * math.sqrt(max(v, 0)) * scale)) for v in vals)
        ang = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))   # world angle of the first axis
        cv2.ellipse(img, px(x, y), axes, -90 - ang, 0, 360, BLUE, 1)


def camera(frame, dets, tag_map):
    """Camera image (BGR) with this camera's detections outlined."""
    img = cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
    for d in dets:
        if d.camera_id != frame.camera_id:
            continue
        color = GREEN if d.tag_id in tag_map else YELLOW
        cv2.polylines(img, [d.corners.astype(np.int32)], True, color, 2)
        edge = min(np.linalg.norm(d.corners - np.roll(d.corners, -1, axis=0), axis=1))
        x, y = d.corners[:, 0].min(), d.corners[:, 1].max()
        label = f"{d.tag_id} ({edge:.0f}px)"
        st = tag_map.pending.get(d.tag_id)
        if d.tag_id not in tag_map and st is not None:
            label += f" +-{st.pos_std * 100:.1f}cm"
        cv2.putText(img, label, (int(x), int(y) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return img
