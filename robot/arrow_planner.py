"""Plans how to paint the largest arrow that fits between the tags.

The sprayer is on the robot's right, so each side of the arrow can be painted with the robot on either side of the line:
driving forwards one way, or backwards the other way. Mixing the two, and turning on the spot right after a side, needs
much less room than driving around the arrow. ROUTES are the most compact combinations, from a search over all of them.
plan() picks one: for the largest arrow that works, the one that stays furthest from the tags.
"""

import math
from dataclasses import dataclass

import numpy as np

LENGTHS = np.arange(2.0, 0.49, -0.05)   # m. The first one that fits is drawn
SHIFTS = [(x, y) for x in np.linspace(-0.3, 0.3, 7) for y in np.linspace(-0.3, 0.3, 7)]   # m, of the arrow from the middle of the tags
PAINT_CLEARANCE = 0.065    # m from the middle of a wheel to the middle of a painted line. The routes are made for 0.07
RUN_UP = 0.15              # m driven along each side before painting it, to straighten out
SPEED, TURN_RATE, PAUSE = 0.17, 0.43, 1.0   # m/s, rad/s, and s per stop: to compare how long the moves take

# One route per line, the first made for a 0.5 m arrow and the last for 1.8 m. Each step paints one side of the arrow:
# (from, to) rows of arrow_path.csv, driving backwards?, m driven on after it
ROUTES = [
    [(2, 3, 0, .05), (0, 1, 1, .05), (2, 1, 0, .05), (4, 3, 0, .05), (7, 6, 1, .05), (4, 5, 0, .40), (5, 6, 0, .05)],
    [(0, 1, 1, .05), (3, 2, 1, .40), (2, 1, 0, .05), (7, 6, 1, .20), (6, 5, 0, .20), (4, 3, 0, .05), (5, 4, 1, .05)],
    [(1, 0, 0, .40), (2, 1, 0, .05), (7, 6, 1, .05), (5, 6, 1, .05), (2, 3, 1, .05), (3, 4, 0, .40), (4, 5, 0, .05)],
    [(4, 5, 1, .05), (6, 5, 1, .05), (7, 6, 0, .05), (1, 0, 0, .05), (2, 1, 1, .05), (3, 2, 0, .40), (4, 3, 1, .05)],
    [(0, 1, 1, .40), (7, 6, 1, .40), (2, 1, 0, .05), (5, 6, 1, .05), (2, 3, 1, .05), (3, 4, 0, .40), (4, 5, 0, .05)],
    [(1, 0, 0, .20), (2, 1, 0, .05), (7, 6, 1, .05), (5, 6, 1, .20), (2, 3, 1, .05), (3, 4, 0, .40), (4, 5, 0, .05)],
    [(1, 0, 0, .05), (2, 1, 0, .05), (7, 6, 1, .05), (5, 6, 1, .20), (2, 3, 1, .05), (3, 4, 0, .40), (4, 5, 0, .05)],
]


@dataclass
class Move:
    """Turn on the spot by about turn (rad), then drive the axle midpoint straight from start to end."""
    start: tuple
    end: tuple
    reverse: bool
    turn: float
    run_out: float = None   # m driven on after the painted side. None: not painting


@dataclass
class Plan:
    length: float
    outline: list
    moves: list
    gap: float              # m, the closest the robot's body comes to the middle of a tag
    tag: int


class Planner:
    def __init__(self, shape, sprayer, body, track, casters):
        """shape: the arrow's corners, 1 m long and centered. sprayer: (forward, left) of the axle midpoint (m).
        casters: how far ahead of the axle the caster may touch the floor (m)."""
        self.shape, self.sprayer, self.body = np.array(shape), sprayer, body
        self.contacts = np.array([(0.0, track / 2), (0.0, -track / 2), *((c, 0.0) for c in casters)])

    def plan(self, pose, middle, tags, clearance):
        """pose: the robot's (x, y, heading). middle: of the area between the tags. tags: {id: (x, y)}.
        clearance: to keep from the middle of a tag (m). Returns a Plan, or None if not even the smallest arrow fits."""
        ids, tags = list(tags), np.array(list(tags.values()), dtype=float).reshape(-1, 2)
        here = self._gaps([np.array([pose])], tags[None])[0] if ids else math.inf
        for length in LENGTHS:
            found = []
            for route in ROUTES:
                found += self._fit(route, length, np.array(middle), tags, clearance)
            # The furthest from the tags, to the centimetre, then the closest to the middle
            found.sort(key=lambda f: (-round(min(f[0], 1.0), 2), math.hypot(*f[1])))
            # If it already stands too close to a tag, the drive to the first side may start there, but not get closer
            for limit, (gap, shift, moves) in [(limit, f) for limit in sorted({clearance, min(clearance, here - 0.02)}, reverse=True)
                                               for f in found]:
                center = np.array(middle) + shift
                place = lambda p: (float(p[0] + center[0]), float(p[1] + center[1]))
                moves = [Move(place(m.start), place(m.end), m.reverse, m.turn, m.run_out) for m in moves]
                first = self._between(pose[:2], pose[2], moves[0].start, self._heading(moves[0]), [], tags[None], limit)
                if first is None:
                    continue
                approach, turn, gaps = first[0]
                moves[0].turn = turn
                gap = min(gap, float(gaps[0]))
                outline = [place(p) for p in self.shape * length]
                return Plan(float(length), outline, approach + moves, gap, self._closest(approach + moves, pose, ids, tags))
        return None

    def _fit(self, route, length, middle, tags, clearance):
        """[(gap, shift, moves around (0, 0))] for each shift of the arrow at which this route works."""
        corners = self.shape * length
        shifts = np.array(SHIFTS)
        seen = tags[None] - middle - shifts[:, None]   # the tags from each shifted arrow (shifts, tags, 2)
        sides = [self._side(corners[a], corners[b], bool(reverse), out) for a, b, reverse, out in route]
        lines = [(corners[a], corners[b]) for a, b, _, _ in route]

        paths = [_line(m.start, m.end, self._heading(m)) for m in sides]
        if any(self._near_paint(path, lines[:k]) for k, path in enumerate(paths)):
            return []
        gaps = self._gaps(paths, seen)
        if gaps.max() < clearance:
            return []
        steps = []
        for k in range(len(sides) - 1):
            options = self._between(sides[k].end, self._heading(sides[k]), sides[k + 1].start, self._heading(sides[k + 1]),
                                    lines[:k + 1], seen, clearance)
            if options is None:
                return []
            steps.append(options)
        out = []
        for s in np.flatnonzero(gaps >= clearance):
            moves, gap = [sides[0]], gaps[s]
            for options, side in zip(steps, sides[1:]):
                fastest = next((o for o in options if o[2][s] >= clearance), None)
                if fastest is None:
                    break
                drive, turn, g = fastest
                moves += [*drive, Move(side.start, side.end, side.reverse, turn, side.run_out)]
                gap = min(gap, g[s])
            else:
                moves[0] = Move(sides[0].start, sides[0].end, sides[0].reverse, 0.0, sides[0].run_out)
                out.append((float(gap), shifts[s], moves))
        return out

    def _side(self, a, b, reverse, run_out):
        """The axle midpoint's move that takes the sprayer from corner a to b."""
        u = (b - a) / np.linalg.norm(b - a)
        fx, fy = -u if reverse else u   # the way the robot faces
        forward, left = self.sprayer
        offset = np.array([fx * forward - fy * left, fy * forward + fx * left])   # from the axle to the sprayer
        return Move(tuple(a - offset - RUN_UP * u), tuple(b - offset + run_out * u), reverse, 0.0, run_out)

    @staticmethod
    def _heading(move):
        return math.atan2(move.end[1] - move.start[1], move.end[0] - move.start[0]) + math.pi * move.reverse

    def _between(self, start, heading, end, end_heading, lines, tags, clearance):
        """Ways to get from one pose to another without touching the painted lines, fastest first:
        [([moves], turn at the end, gap to the tags per shift)], or None."""
        ways, distance = [], math.dist(start, end)
        drives = [None] if distance < 0.03 else [False, True]
        for reverse in drives:
            direction = heading if reverse is None else math.atan2(end[1] - start[1], end[0] - start[0]) + math.pi * reverse
            for turn in [0.0] if reverse is None else _turns(direction - heading):
                for last in _turns(end_heading - heading - turn):
                    time = (abs(turn) + abs(last)) / TURN_RATE + PAUSE * (bool(turn) + bool(last)) + distance / SPEED
                    ways.append((time, reverse, turn, last))
        out = []
        for _, reverse, turn, last in sorted(ways, key=lambda w: w[0]):
            path = np.vstack([_turn(start, heading, turn), _line(start, end, heading + turn), _turn(end, heading + turn, last)])
            if self._near_paint(path, lines):
                continue
            gaps = self._gaps([path], tags)
            if gaps.max() >= clearance:
                out.append(([] if reverse is None else [Move(tuple(start), tuple(end), reverse, turn)], last, gaps))
        return out or None

    def _near_paint(self, path, lines):
        """Does a wheel or the caster come too close to a painted line?"""
        points = _place(path, self.contacts)
        for a, b in lines:
            d = b - a
            f = np.clip((points - a) @ d / (d @ d), 0, 1)
            if np.linalg.norm(points - a - f[:, None] * d, axis=1).min() < PAINT_CLEARANCE:
                return True
        return False

    def _distances(self, path, tags):
        """Distance from the robot's outline to each tag (shifts, tags), at the closest pose of the path."""
        b, c, s = self.body, np.cos(path[:, 2]), np.sin(path[:, 2])
        dx, dy = tags[..., 0, None] - path[:, 0], tags[..., 1, None] - path[:, 1]
        forward, left = c * dx + s * dy, c * dy - s * dx
        return np.hypot(np.maximum(np.maximum(forward - b["front"], b["back"] - forward), 0),
                        np.maximum(np.maximum(left - b["left"], b["right"] - left), 0)).min(axis=-1)

    def _gaps(self, paths, tags):
        """The closest any tag comes to the robot's outline, per shift."""
        if not tags.shape[1]:
            return np.full(len(tags), np.inf)
        return self._distances(np.vstack(paths), tags).min(axis=1)

    def _closest(self, moves, pose, ids, tags):
        """The tag that is passed most closely."""
        if not ids:
            return None
        h, paths = pose[2], []
        for m in moves:
            paths += [_turn(m.start, h, m.turn), _line(m.start, m.end, h + m.turn)]
            h += m.turn
        return ids[int(self._distances(np.vstack(paths), tags[None])[0].argmin())]


def _turns(angle):
    """The short way and the long way round to turn by angle (rad)."""
    short = (angle + math.pi) % (2 * math.pi) - math.pi
    return [0.0] if abs(short) < 0.02 else [short, short - math.copysign(2 * math.pi, short)]


def _turn(at, heading, turn):
    """Poses (N, 3) while turning on the spot, every 4 deg."""
    n = int(abs(turn) / 0.07) + 2
    return np.column_stack([np.full(n, at[0]), np.full(n, at[1]), heading + np.linspace(0, turn, n)])


def _line(a, b, heading):
    """Poses (N, 3) along a straight line, every 4 cm."""
    f = np.linspace(0, 1, int(math.dist(a, b) / 0.04) + 2)
    return np.column_stack([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), np.full(len(f), heading)])


def _place(poses, points):
    """Points on the robot (forward, left) at each pose, as (N, 2) world positions."""
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    return np.stack([poses[:, 0, None] + c * points[:, 0] - s * points[:, 1],
                     poses[:, 1, None] + s * points[:, 0] + c * points[:, 1]], axis=-1).reshape(-1, 2)
