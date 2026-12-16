"""Plan how the robot paints a shape without rolling over paint it has already laid down.

Like Mason's mission, the robot drives straight lines and turns in place. The nozzle sits to one
side of the robot (config/robot.yaml nozzle_offset), so for each line of the shape the robot
centre drives a parallel line, shifted so the NOZZLE is on it. Between lines the spray is off.

A wheel must not touch paint that is already down. Wheels touch the floor at two points, half the
track either side of the centre:
    - driving straight, each wheel sweeps a line
    - turning in place, each wheel sweeps an arc around the centre
Paint between the wheels (under the body) is fine. A wheel may not come within `clearance` of a
painted line.

The planner chooses:
    - the order the lines are painted in and the direction of each (which decides which side of
      the line the robot drives on). The hard constraint is at corners: the right wheel runs 7.5 cm
      beside the nozzle, exactly where a perpendicular line lies if that line is already painted
      on the robot's side. For up to EXACT_MAX_LINES lines every order and direction is checked
      for that (the arrow has 7 lines: 280 of 5040 orders work), and the shortest-looking ones
      are planned in full; longer shapes use a beam search;
    - how to get from one line to the start of the next: the shortest clear path through stops
      placed around the shape (A* over a small graph, checked lazily). At a stop the robot turns in
      place, so a stop is only used where a full turn there touches no paint.
The plan with the fewest moves over paint, then the shortest, wins. Lines are only checked against
paint laid down before them; the line being painted runs beside the right wheel, not under it.

Only the two drive wheels are modelled: a caster touching the floor is not.
"""

import heapq
import math

import numpy as np

STEP = 0.02                  # m between checked points along a straight move
TURN_STEP = math.radians(5)  # between checked headings in a turn
BEAM = 8                     # partial plans kept at each step of the order search


# Geometry

def _dists(points, segs):
    """Distance from each point (N, 2) to the nearest segment (M, 2, 2): (N,)."""
    if len(segs) == 0:
        return np.full(len(points), np.inf)
    a, b = segs[:, 0], segs[:, 1]                       # (M, 2)
    d = b - a
    L2 = np.maximum((d ** 2).sum(1), 1e-12)
    rel = points[:, None, :] - a[None]                  # (N, M, 2)
    u = np.clip((rel * d[None]).sum(2) / L2[None], 0.0, 1.0)
    near = a[None] + u[..., None] * d[None]
    return np.sqrt(((points[:, None, :] - near) ** 2).sum(2)).min(1)


def _wheels(xy, th, half):
    """Wheel contact points for centres xy (N, 2) and headings th (N,): (2N, 2)."""
    n = np.stack([-np.sin(th), np.cos(th)], 1) * half
    return np.concatenate([xy + n, xy - n])


def _turn_pts(p, th0, th1, half):
    d = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))   # the robot turns the short way
    k = max(1, int(abs(d) / TURN_STEP))
    th = th0 + d * np.arange(k + 1) / k
    return _wheels(np.repeat(np.array([p], float), k + 1, 0), th, half)


def _drive_pts(a, b, half):
    th = math.atan2(b[1] - a[1], b[0] - a[0])
    k = max(1, int(math.dist(a, b) / STEP))
    f = np.arange(k + 1)[:, None] / k
    xy = np.array(a, float) + f * (np.array(b, float) - np.array(a, float))
    return _wheels(xy, np.full(k + 1, th), half)


class _Checker:
    def __init__(self, painted, half, clearance):
        self.segs = np.array(painted, float).reshape(-1, 2, 2)
        self.half, self.clear = half, clearance
        self._spin = {}

    def ok(self, pts):
        return bool(len(self.segs) == 0 or _dists(pts, self.segs).min() >= self.clear)

    def drive(self, a, b):
        return self.ok(_drive_pts(a, b, self.half))

    def turn(self, p, th0, th1):
        return self.ok(_turn_pts(p, th0, th1, self.half))

    def spin_free(self, p):
        """A full turn in place at p touches no paint (so any turn there is fine)."""
        if p not in self._spin:
            self._spin[p] = self.ok(_turn_pts(p, 0.0, math.pi - 1e-6, self.half))   # half turn: both wheels
        return self._spin[p]


# Planning

EXACT_MAX_LINES = 8     # up to this many lines, every order is considered (8! = 40320)
CANDIDATES = 40         # clear orders fully planned (moves between lines), shortest-looking first


def plan(nozzle_pts, start, nozzle=(0.0, -0.38), half_track=0.305, clearance=0.05):
    """nozzle_pts: [(x, y)] the shape as a polyline. start: robot (x, y, heading).
    Returns {"goals": [(x, y, None)], "paint": [bool per goal], "segments": [((x, y), (x, y))]
    in the order and direction painted, "conflicts": moves that touch paint, "length": m}."""
    pts = [tuple(map(float, p)) for p in nozzle_pts]
    segs = [(a, b) for a, b in zip(pts, pts[1:]) if math.dist(a, b) > 1e-3]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 2 * half_track + 0.3
    box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    start = (float(start[0]), float(start[1]), float(start[2]))
    if len(segs) <= EXACT_MAX_LINES:
        best = None
        for order in _clear_orders(segs, start, nozzle, half_track, clearance):
            st = _run(order, start, nozzle, half_track, clearance, box)
            if best is None or (st["conflicts"], st["length"]) < (best["conflicts"], best["length"]):
                best = st
            if best["conflicts"] == 0:
                break   # candidates come shortest-looking first
        if best is not None and best["conflicts"] == 0:
            return {k: best[k] for k in ("goals", "paint", "segments", "conflicts", "length")}
    return _beam(segs, start, nozzle, half_track, clearance, box)


def _clear_orders(segs, start, nozzle, half, clearance):
    """Orders (lists of oriented lines) in which no painting pass touches a line painted before it,
    the CANDIDATES shortest by straight-line travel between lines."""
    n = len(segs)
    lines = [[segs[i], segs[i][::-1]] for i in range(n)]
    passes = [[_drive_pts(*_offset(l, nozzle)[:2], half) for l in two] for two in lines]
    arr = np.array(segs, float)
    blocked = {(L, d, M): _dists(passes[L][d], arr[M:M + 1]).min() < clearance
               for L in range(n) for d in (0, 1) for M in range(n) if M != L}
    ends = {(L, d): _offset(lines[L][d], nozzle)[:2] for L in range(n) for d in (0, 1)}
    found = []

    def dfs(done, order, pos, travel):
        if len(order) == n:
            found.append((travel, list(order)))
            return
        for L in range(n):
            if L in done:
                continue
            for d in (0, 1):
                if any(blocked[L, d, M] for M in done):
                    continue
                s, e = ends[L, d]
                order.append(lines[L][d])
                dfs(done | {L}, order, e, travel + math.dist(pos, s))
                order.pop()
    dfs(frozenset(), [], start[:2], 0.0)
    found.sort(key=lambda f: f[0])
    return [o for _, o in found[:CANDIDATES]]


def _run(order, start, nozzle, half, clearance, box):
    st = dict(goals=[], paint=[], segments=[], conflicts=0, length=0.0, pos=start[:2], heading=start[2], left=[])
    for seg in order:
        st = _extend(st, None, seg, nozzle, _Checker(st["segments"], half, clearance), box)
    return st


def _beam(segs, start, nozzle, half_track, clearance, box):
    """Many lines: build the order line by line, keeping the BEAM best partial plans."""
    beam = [dict(goals=[], paint=[], segments=[], conflicts=0, length=0.0,
                 pos=start[:2], heading=start[2], left=list(range(len(segs))))]
    for _ in segs:
        nxt = []
        for st in beam:
            chk = _Checker(st["segments"], half_track, clearance)
            for i in st["left"]:
                for seg in (segs[i], segs[i][::-1]):
                    nxt.append(_extend(st, i, seg, nozzle, chk, box))
        nxt.sort(key=lambda st: (st["conflicts"], st["length"]))
        beam = nxt[:BEAM]
    best = beam[0]
    return {k: best[k] for k in ("goals", "paint", "segments", "conflicts", "length")}


def _offset(seg, nozzle):
    """Robot-centre start, end and heading for painting seg with the nozzle."""
    (x0, y0), (x1, y1) = seg
    L = math.hypot(x1 - x0, y1 - y0)
    dx, dy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -dy, dx
    a, b = nozzle
    off = lambda x, y: (x - a * dx - b * nx, y - a * dy - b * ny)
    return off(x0, y0), off(x1, y1), math.atan2(dy, dx)


def _extend(st, i, seg, nozzle, chk, box):
    goals, paint = list(st["goals"]), list(st["paint"])
    conflicts, length = st["conflicts"], st["length"]
    pos, heading = st["pos"], st["heading"]
    s, e, th = _offset(seg, nozzle)
    route = _route(pos, heading, s, th, chk, box)
    if route is None:
        conflicts += 1
        route = [s]
    for w in route:
        if math.dist(pos, w) > 0.015:
            goals.append((*w, None))
            paint.append(False)
            length += math.dist(pos, w)
            heading = math.atan2(w[1] - pos[1], w[0] - pos[0])
            pos = w
    if not (chk.turn(pos, heading, th) and chk.drive(pos, e)):
        conflicts += 1
    goals.append((*e, None))
    paint.append(True)
    length += math.dist(pos, e)
    return dict(goals=goals, paint=paint, segments=st["segments"] + [seg], conflicts=conflicts,
                length=length, pos=e, heading=th, left=[j for j in st["left"] if j != i])


def _route(pos, heading, s, th, chk, box):
    """Shortest clear way from pos (facing heading) to s, ending facing th: a list of stops ending
    with s, or None. Intermediate stops must allow a full turn without touching paint."""
    def arrive_ok(prev):
        h_in = math.atan2(s[1] - prev[1], s[0] - prev[0])
        return chk.turn(s, h_in, th)
    def leave_ok(q):
        return chk.turn(pos, heading, math.atan2(q[1] - pos[1], q[0] - pos[0]))
    if math.dist(pos, s) < 0.015:
        return [s] if chk.turn(pos, heading, th) else None
    if leave_ok(s) and chk.drive(pos, s) and arrive_ok(pos):
        return [s]
    # Stops: a grid over the work area, plus rings around the start and the goal.
    x0, y0, x1, y1 = box
    grid = [(x, y) for x in np.linspace(x0, x1, 9) for y in np.linspace(y0, y1, 9)]
    rings = [(c[0] + r * math.cos(a), c[1] + r * math.sin(a))
             for c in (pos, s) for r in (0.35, 0.7) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    nodes = [q for q in map(tuple, grid + rings) if chk.spin_free(q)]
    # A* from pos to s. pos: only the first turn depends on the heading; s: the final turn.
    START, GOAL = -1, -2
    where = lambda n: pos if n == START else s if n == GOAL else nodes[n]
    dist = {START: 0.0}
    prev = {}
    heap = [(math.dist(pos, s), START)]
    done = set()
    while heap:
        _, n = heapq.heappop(heap)
        if n in done:
            continue
        if n == GOAL:
            out, m = [], GOAL
            while m != START:
                out.append(where(m))
                m = prev[m]
            return out[::-1]
        done.add(n)
        p = where(n)
        for m in [GOAL] + list(range(len(nodes))):
            if m in done or m == n:
                continue
            q = where(m)
            g = dist[n] + math.dist(p, q)
            if g >= dist.get(m, math.inf):
                continue
            if n == START and not leave_ok(q):
                continue
            if m == GOAL and not arrive_ok(p):
                continue
            if not chk.drive(p, q):
                continue
            dist[m], prev[m] = g, n
            heapq.heappush(heap, (g + math.dist(q, s), m))
    return None
