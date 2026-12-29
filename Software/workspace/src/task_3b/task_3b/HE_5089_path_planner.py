#!/usr/bin/env python3
#!/usr/bin/env python3
# Copyright (c) 2026 e-Yantra, IIT Bombay. All rights reserved.
# These simulation files and source code are the intellectual property of e-Yantra,
# IIT Bombay, provided solely for eYRC 2026-27 (Theme: Hola The Explorer).
# Sharing or redistribution of this material, in whole or in part, is not permitted.

'''
*****************************************************************************************
*
*        =============================================
*           Hola The Explorer (HE) Theme (eYRC 2026-27)
*        =============================================
*
*  This script is to implement Task 3B of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          [5089]
# Author List:      [Gauri Banka,Haripriya]
# Filename:         path_planner.py
# Functions:        [ read_frame(), crop_arena(), frame_to_occupancy(), _violet_mask(), find_payload(), find_payload_stable(), pillar_mask(), clear_circle(), clear_circle_plan(), remove_drivable(), to_cell(), to_world(), planning_grid(), nearest_free(), astar(), line_clear(), simplify(), _reserved_collision(), plan_one_space_time(), _plans_are_separated(), plan_all(), carry_grid(), _carry_wall_mask(), _timed_polyline(), plan_carry(), slim_carry_occupied(), pillars_only_occupied(), plan_carry_any(), diagnose_carry(), save_debug_overlay(), to_path_msg(), Task3BPlanner.__init__(), Task3BPlanner._odom_cb(), Task3BPlanner.tick(), main() ]
# Global variables: [ ROBOTS, STARTS, DESTINATION, SLOTS, DOCK_YAWS, ARENA_SIZE, ROBOT_RADIUS, SAFETY_MARGIN, PAYLOAD_HALF_X, PAYLOAD_HALF_Y, CAMERA_URL, ARENA_LEFT, ARENA_TOP, ARENA_PIXELS, GRID_CELLS, CELL_SIZE, PLAN_CELL, PLAN_SPEED, CARRY_SPEED, START_DELAY, APPROACH_DT, SPACE_TIME_HORIZON, SPACE_TIME_MAX_EXPANSIONS, MIN_SEPARATION, LATCHED, PILLAR_S_MAX, PILLAR_V_MIN, PILLAR_V_MAX, VIOLET_LOW, VIOLET_HIGH, PARALLAX_SCALE ]
"""Task 3B planner: detect payload_gamma, plan three docking approaches and one carry leg."""
import math
import heapq
import time
import urllib.request
from functools import lru_cache
import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path

ROBOTS = ("r1", "r2", "r3")
STARTS = {"r1": (0.8969, 2.2616), "r2": (1.2192, 2.2616), "r3": (1.5415, 2.2616)}
DESTINATION = (1.2192, 1.2192)
SLOTS = {"r1": (0.0, -0.1827), "r2": (-0.1796, 0.0), "r3": (0.0, 0.1827)}
DOCK_YAWS = {"r1": math.pi / 2.0, "r2": 0.0, "r3": -math.pi / 2.0}
ARENA_SIZE = 2.4384
ROBOT_RADIUS = 0.084
SAFETY_MARGIN = 0.030
PAYLOAD_HALF_X, PAYLOAD_HALF_Y = 0.1066, 0.1097
CAMERA_URL = "http://127.0.0.1:8080/stream"
ARENA_LEFT, ARENA_TOP, ARENA_PIXELS = 304, 24, 671
GRID_CELLS = 244
CELL_SIZE = ARENA_SIZE / GRID_CELLS
PLAN_CELL = 0.02
PLAN_SPEED = 0.20
CARRY_SPEED = 0.17
START_DELAY = 0.0   # the follower starts the common approach clock itself once all 3 robots are calibrated
APPROACH_DT = 0.13  # time per planner cell: 0.02 m / 0.13 s = 0.15 m/s straight, 0.22 m/s diagonal
SPACE_TIME_HORIZON = 900
SPACE_TIME_MAX_EXPANSIONS = 450000
MIN_SEPARATION = 2.0 * ROBOT_RADIUS + 0.022
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

# HSV thresholds are intentionally exposed for tuning against the actual arena camera.
PILLAR_S_MAX, PILLAR_V_MIN, PILLAR_V_MAX = 60, 0, 215
VIOLET_LOW = np.array((112, 85, 65), dtype=np.uint8)
VIOLET_HIGH = np.array((170, 255, 255), dtype=np.uint8)
PARALLAX_SCALE = 1.0  # raised top appears radially displaced; calibrate if camera geometry differs
REUSE_CAPTURE = True  # open the camera stream once for all payload samples (set False for one connection per sample)


def read_frame():
    """Grab one arena frame from the MJPEG overhead stream.

    OpenCV often mis-routes http://.../stream to CAP_IMAGES; force FFMPEG first,
    then fall back to a raw multipart read so planning does not depend on GStreamer.
    """
    # Prefer FFMPEG so the URL is not treated as an image-sequence pattern.
    for backend in (cv2.CAP_FFMPEG, cv2.CAP_ANY):
        cap = cv2.VideoCapture(CAMERA_URL, backend)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return frame
        finally:
            cap.release()

    # Manual MJPEG: read enough bytes for one JPEG and decode.
    try:
        with urllib.request.urlopen(CAMERA_URL, timeout=2.0) as resp:
            buf = b""
            while len(buf) < 2_000_000:
                chunk = resp.read(4096)
                if not chunk:
                    break
                buf += chunk
                start = buf.find(b"\xff\xd8")
                end = buf.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                if start >= 0 and end >= 0:
                    jpg = np.frombuffer(buf[start:end + 2], dtype=np.uint8)
                    frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                    if frame is not None:
                        return frame
                    break
    except Exception as exc:
        raise RuntimeError(
            f"No camera frame from {CAMERA_URL} ({exc}); is the task 3B simulation running?"
        ) from exc
    raise RuntimeError(f"No camera frame from {CAMERA_URL}; is the task 3B simulation running?")



def read_frames(count):
    """Grab `count` consecutive frames over ONE camera connection (None on any failure).

    Opening the MJPEG stream is the slowest step of planning, so find_payload_stable()
    pays for it once instead of once per sample. It falls back to read_frame() when this
    returns None.
    """
    for backend in (cv2.CAP_FFMPEG, cv2.CAP_ANY):
        cap = cv2.VideoCapture(CAMERA_URL, backend)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            frames = []
            while len(frames) < count:
                ok, frame = cap.read()
                if not (ok and frame is not None and frame.size):
                    break
                frames.append(frame)
            if len(frames) == count:
                return frames
        finally:
            cap.release()
    return None


def crop_arena(frame):
    return frame[ARENA_TOP:ARENA_TOP + ARENA_PIXELS, ARENA_LEFT:ARENA_LEFT + ARENA_PIXELS]


_HSV_CACHE = [None, None]  # [frame, hsv]


def _median_hsv(frame):
    """HSV of the median-blurred arena crop, computed once per frame (treat the result as read-only)."""
    if _HSV_CACHE[0] is not frame:
        _HSV_CACHE[1] = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
        _HSV_CACHE[0] = frame
    return _HSV_CACHE[1]


def frame_to_occupancy(frame):
    hsv = _median_hsv(frame)
    # Keep non-sand regions; later filtering removes thin painted markings.
    nonsand = cv2.bitwise_not(cv2.inRange(hsv, (10, 40, 150), (32, 150, 255)))
    nonsand = cv2.morphologyEx(nonsand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(nonsand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(nonsand)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    small = cv2.resize(filled, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)
    return small > 0


def _violet_mask(crop):
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, VIOLET_LOW, VIOLET_HIGH)
    # High S/V separates the glossy violet top from its duller pad.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return mask


def find_payload(frame):
    """Return payload_gamma floor-centre (x,y) in /odom and its top mask in grid coordinates."""
    crop = crop_arena(frame)
    mask = _violet_mask(crop)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= 80.0]
    if not candidates:
        raise RuntimeError("payload_gamma violet top not found; inspect HSV thresholds and camera crop")
    # Largest qualifying violet blob is expected to be the crate top.
    contour = max(candidates, key=cv2.contourArea)
    m = cv2.moments(contour)
    if abs(m["m00"]) < 1e-9:
        raise RuntimeError("payload_gamma contour has zero area")
    px, py = m["m10"] / m["m00"], m["m01"] / m["m00"]
    scale = ARENA_SIZE / float(ARENA_PIXELS)
    observed = np.array([px * scale, py * scale], dtype=float)
    centre = np.array([ARENA_SIZE / 2.0, ARENA_SIZE / 2.0])
    # Raised top appears pushed outward from the camera nadir; pull back to floor.
    floor_xy = centre + PARALLAX_SCALE * (observed - centre)
    top_grid = cv2.resize(mask, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA) > 0
    return (float(floor_xy[0]), float(floor_xy[1])), top_grid



def find_payload_stable(samples=5):
    """Median several camera grabs so a single noisy frame cannot shift the dock slots."""
    xs, ys, masks = [], [], []
    last_err = None
    frames = read_frames(samples + 1) if REUSE_CAPTURE else None
    for k in range(samples):
        try:
            frame = frames[k] if frames else read_frame()
            xy, mask = find_payload(frame)
            xs.append(xy[0]); ys.append(xy[1]); masks.append(mask)
        except Exception as exc:
            last_err = exc
    if not xs:
        raise RuntimeError(f"payload_gamma not found after {samples} frames: {last_err}")
    # Re-read one clean frame for occupancy; use median centre for docking geometry.
    frame = frames[samples] if frames else read_frame()
    _, _ = find_payload(frame)  # validates this frame still sees the crate
    med = (float(np.median(xs)), float(np.median(ys)))
    # Mask from the last successful detection is enough to carve the crate out of obstacles.
    return med, masks[len(masks) // 2], frame


_PILLAR_CACHE = [None, None]  # [frame, mask]


def pillar_mask(frame):
    # Cached per frame; every caller copies before modifying.
    if _PILLAR_CACHE[0] is not frame:
        hsv = _median_hsv(frame)
        grey = cv2.inRange(hsv, (0, 0, PILLAR_V_MIN), (179, PILLAR_S_MAX, PILLAR_V_MAX))
        grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        _PILLAR_CACHE[1] = cv2.resize(grey, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA) > 0
        _PILLAR_CACHE[0] = frame
    return _PILLAR_CACHE[1]



@lru_cache(maxsize=8)
def _cell_centres(shape, cell):
    """Cell-centre world coordinates (from axis-0 index, from axis-1 index), built once per grid shape."""
    a0, a1 = np.indices(shape)
    return (a0 + 0.5) * cell, (a1 + 0.5) * cell


def clear_circle(grid, xy, radius):
    """Clear a disc on the camera occupancy grid (index order [y, x], CELL_SIZE)."""
    wy, wx = _cell_centres(grid.shape, CELL_SIZE)
    grid[(wx - xy[0]) ** 2 + (wy - xy[1]) ** 2 <= radius ** 2] = False



def clear_circle_plan(blocked, xy, radius):
    """Clear a disc on the planner grid (index order [x, y], PLAN_CELL)."""
    wx, wy = _cell_centres(blocked.shape, PLAN_CELL)
    blocked[(wx - xy[0]) ** 2 + (wy - xy[1]) ** 2 <= radius ** 2] = False


def remove_drivable(frame, occupied, robots, goals, payload_mask=None):
    """Retain pillars and sizeable coloured solid objects (stations/other crates)."""
    hsv = _median_hsv(frame)
    grey = pillar_mask(frame)
    coloured = cv2.inRange(hsv, (0, 65, 45), (179, 255, 255))
    coloured = cv2.morphologyEx(coloured, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    coloured = cv2.resize(coloured, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA) > 0
    keep = grey | (occupied & coloured)
    # Exclude the target crate itself from the static obstacle map: it is the moving load.
    if payload_mask is not None:
        # The duller violet pad is not necessarily part of the high-S/V top mask.
        # Remove only the known crate footprint around the detected top, not a broad area.
        yy, xx = np.indices(keep.shape)
        # Recover the top-mask centroid in grid coordinates.
        ys, xs = np.nonzero(payload_mask)
        if len(xs):
            gx, gy = float(xs.mean()), float(ys.mean())
            wx, wy = (xx + 0.5) * CELL_SIZE, (yy + 0.5) * CELL_SIZE
            px, py = (gx + 0.5) * CELL_SIZE, (gy + 0.5) * CELL_SIZE
            crate_pad = ((wx-px) <= PAYLOAD_HALF_X + 0.025) & ((wx-px) >= -PAYLOAD_HALF_X-0.025) & \
                        ((wy-py) <= PAYLOAD_HALF_Y + 0.025) & ((wy-py) >= -PAYLOAD_HALF_Y-0.025)
            keep &= ~(payload_mask | crate_pad)
    # The payload must be able to finish at the centre of the marked hexagon.
    clear_circle(keep, DESTINATION, 0.34)
    # Remove tiny camera/paint artefacts while preserving actual objects.
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    # Modest obstacle growth accounts for camera/top-vs-floor uncertainty.
    pad = max(1, int(math.ceil(0.012 / CELL_SIZE)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    keep = cv2.dilate(keep.astype(np.uint8), kernel) > 0
    for p in STARTS.values():
        clear_circle(keep, p, ROBOT_RADIUS + 0.025)
    for p in robots:
        clear_circle(keep, p, ROBOT_RADIUS + SAFETY_MARGIN + PLAN_CELL)
    # Docking terminal cells are opened later in the planning grid only; do not
    # clear a large circle here because that could erase the crate obstacle.
    return keep


def to_cell(p):
    n = int(round(ARENA_SIZE / PLAN_CELL))
    return (min(max(int(p[0] / PLAN_CELL), 0), n - 1), min(max(int(p[1] / PLAN_CELL), 0), n - 1))


def to_world(c):
    return ((c[0] + 0.5) * PLAN_CELL, (c[1] + 0.5) * PLAN_CELL)


def planning_grid(occupied, docking_goals=None, margin=None):
    pad = ROBOT_RADIUS + (SAFETY_MARGIN if margin is None else margin)
    k = int(math.ceil(pad / CELL_SIZE))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    inflated = cv2.dilate(occupied.astype(np.uint8), disk) > 0
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centres = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centres / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T.copy()
    wall = (centres < pad) | (centres > ARENA_SIZE - pad)
    blocked[wall, :] = True
    blocked[:, wall] = True
    # The final chassis centres are deliberately very close to the crate so the
    # 70 mm solenoid reaches its side. Open only each exact terminal cell.
    for goal in docking_goals or []:
        cell = to_cell(goal)
        if 0 <= cell[0] < blocked.shape[0] and 0 <= cell[1] < blocked.shape[1]:
            blocked[cell] = False
    return blocked



def nearest_free(blocked, p, max_r=0.22):
    c = to_cell(p)
    if not blocked[c]:
        return c
    lim = int(max_r / PLAN_CELL)
    i0, i1 = max(0, c[0]-lim), min(blocked.shape[0], c[0]+lim+1)
    j0, j1 = max(0, c[1]-lim), min(blocked.shape[1], c[1]+lim+1)
    free = np.argwhere(~blocked[i0:i1, j0:j1])  # row-major, same visiting order as before
    if not len(free):
        return None
    options = [(int(i) + i0, int(j) + j0) for i, j in free]
    return min(options, key=lambda q: math.dist(to_world(q), p))



def astar(blocked, start, goal):
    W, H = blocked.shape
    bl = blocked.ravel().tolist()          # plain-list lookups are far faster than numpy scalar indexing
    # Cells are packed as i*H + j, which sorts exactly like the (i, j) tuples (same tie-breaking).
    moves = [(dx, dy, dx * H + dy, math.hypot(dx, dy))
             for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))]
    s, g = start[0] * H + start[1], goal[0] * H + goal[1]
    gx, gy = goal
    q = [(0.0, 0.0, s)]
    best, parent, closed = {s: 0.0}, {s: -1}, set()
    push, pop = heapq.heappush, heapq.heappop
    while q:
        _, cost, cur = pop(q)
        if cur in closed:
            continue
        closed.add(cur)
        if cur == g:
            out = []
            while cur != -1:
                out.append(divmod(cur, H)); cur = parent[cur]
            return out[::-1]
        ci, cj = divmod(cur, H)
        for dx, dy, df, step in moves:
            ni, nj = ci + dx, cj + dy
            if ni < 0 or ni >= W or nj < 0 or nj >= H:
                continue
            nxt = cur + df
            if bl[nxt]:
                continue
            if dx and dy and (bl[cur + dx * H] or bl[cur + dy]):
                continue
            nc = cost + step
            if nc < best.get(nxt, 1e30):
                best[nxt], parent[nxt] = nc, cur
                push(q, (nc + math.hypot(gx - ni, gy - nj), nc, nxt))
    return None


def line_clear(blocked, a, b):
    d = math.dist(a, b)
    steps = max(2, int(d / (PLAN_CELL * 0.25)) + 1)
    for k in range(steps + 1):
        f = k / steps
        if blocked[to_cell((a[0] + f*(b[0]-a[0]), a[1] + f*(b[1]-a[1])) )]:
            return False
    return True



def _line_clear_list(bl, n, a, b):
    """line_clear() on a list-of-lists grid: identical sample points and cell rounding, no numpy scalar access."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    steps = max(2, int(math.dist(a, b) / (PLAN_CELL * 0.25)) + 1)
    hi = n - 1
    for k in range(steps + 1):
        f = k / steps
        ci = min(max(int((ax + f * dx) / PLAN_CELL), 0), hi)
        cj = min(max(int((ay + f * dy) / PLAN_CELL), 0), hi)
        if bl[ci][cj]:
            return False
    return True


def simplify(blocked, pts):
    if len(pts) < 3:
        return pts
    bl = blocked.tolist()
    n = int(round(ARENA_SIZE / PLAN_CELL))
    out, i = [pts[0]], 0
    while i < len(pts)-1:
        j = len(pts)-1
        while j > i+1 and not _line_clear_list(bl, n, pts[i], pts[j]):
            j -= 1
        out.append(pts[j]); i = j
    return out


def _reserved_collision(candidate, tick, reservations, current=None):
    """Check same-time clearance and swept separation against reserved robots.

    Checking only the destination cells can miss two robots crossing between
    adjacent time steps. Sample their simultaneous motion through the interval
    as well, which also rejects head-on swaps.
    """
    threshold = MIN_SEPARATION / PLAN_CELL
    cx, cy = float(candidate[0]), float(candidate[1])
    if current is None:
        current = candidate
    ax, ay = float(current[0]), float(current[1])

    for other in reservations:
        traj = other["cells"]
        prev_idx = min(max(tick - 1, 0), len(traj) - 1)
        curr_idx = min(tick, len(traj) - 1)
        ox0, oy0 = traj[prev_idx]
        ox1, oy1 = traj[curr_idx]

        # Simultaneous swept-path separation, not merely endpoint separation.
        for u in (0.0, 0.25, 0.5, 0.75, 1.0):
            rx = ax + u * (cx - ax)
            ry = ay + u * (cy - ay)
            ox = ox0 + u * (ox1 - ox0)
            oy = oy0 + u * (oy1 - oy0)
            if math.hypot(rx - ox, ry - oy) < threshold:
                return True
    return False



def plan_one_space_time(blocked, start, goal, reservations):
    """Time-expanded A*: permits waits and rejects collisions with already planned robots."""
    s, g = nearest_free(blocked, start), nearest_free(blocked, goal, max_r=0.12)
    if s is None or g is None:
        return None
    W, H = blocked.shape
    bl = blocked.ravel().tolist()
    T = SPACE_TIME_HORIZON + 1
    # Packed state = (i*H + j)*T + t sorts exactly like the (i, j, t) tuples (same tie-breaking).
    moves = [(dx, dy, dx * H + dy, math.hypot(dx, dy) if dx or dy else 1.25)
             for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))]

    # Reserved trajectories as per-tick lookup tables, plus the distance beyond which the
    # swept-separation test below provably cannot trigger (so it is skipped without changing any result).
    threshold = MIN_SEPARATION / PLAN_CELL
    res = []
    for other in reservations:
        traj = other["cells"]
        last = len(traj) - 1
        rx = [float(traj[min(t, last)][0]) for t in range(T)]
        ry = [float(traj[min(t, last)][1]) for t in range(T)]
        step = max((math.hypot(rx[t + 1] - rx[t], ry[t + 1] - ry[t]) for t in range(T - 1)), default=0.0)
        reach = threshold + math.sqrt(2.0) + step + 1e-6
        res.append((rx, ry, reach * reach))
    samples = (0.0, 0.25, 0.5, 0.75, 1.0)

    gi, gj = g
    gcell = gi * H + gj
    hcache = {}
    init = (s[0] * H + s[1]) * T
    push, pop = heapq.heappush, heapq.heappop
    q = [(math.hypot(gi - s[0], gj - s[1]), 0.0, init)]
    best, parent = {init: 0.0}, {init: -1}
    found = -1
    expansions = 0
    while q:
        expansions += 1
        if expansions > SPACE_TIME_MAX_EXPANSIONS:
            break
        _, cost, state = pop(q)
        if cost > best.get(state, 1e30):
            continue
        cell, t = divmod(state, T)
        if cell == gcell:
            found = state; break
        if t >= SPACE_TIME_HORIZON:
            continue
        i, j = divmod(cell, H)
        ax, ay = float(i), float(j)
        nt = t + 1
        for dx, dy, df, step in moves:
            ni, nj = i + dx, j + dy
            if ni < 0 or ni >= W or nj < 0 or nj >= H:
                continue
            ncell = cell + df
            if bl[ncell]:
                continue
            if dx and dy and (bl[cell + dx * H] or bl[cell + dy]):
                continue
            nc = cost + step
            nxt = ncell * T + nt
            if nc >= best.get(nxt, 1e30):     # cheap test first; it does not depend on the collision test
                continue
            # Reserve the goal after arrival, so later robots cannot occupy a docked robot.
            hit = False
            cx, cy = float(ni), float(nj)
            for rx, ry, reach2 in res:
                ox0, oy0 = rx[t], ry[t]       # reserved position at tick nt-1
                if (i - ox0) ** 2 + (j - oy0) ** 2 > reach2:
                    continue
                ox1, oy1 = rx[nt], ry[nt]     # reserved position at tick nt
                for u in samples:
                    if math.hypot((ax + u * (cx - ax)) - (ox0 + u * (ox1 - ox0)),
                                  (ay + u * (cy - ay)) - (oy0 + u * (oy1 - oy0))) < threshold:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                continue
            best[nxt], parent[nxt] = nc, state
            h = hcache.get(ncell)
            if h is None:
                h = hcache[ncell] = math.hypot(gi - ni, gj - nj)
            push(q, (nc + h, nc, nxt))
    if found < 0:
        return None
    states, cur = [], found
    while cur != -1:
        states.append(cur); cur = parent[cur]
    states.reverse()
    cells = [(s[0], s[1])] * (states[0] % T)
    cells += [divmod(st // T, H) for st in states]
    # Pad the reservation to the horizon at the final dock position.
    return cells



def _plans_are_separated(plans):
    """Validate the published trajectories, including motion between samples."""
    limit = MIN_SEPARATION - 1e-4
    for index, a in enumerate(ROBOTS):
        for b in ROBOTS[index + 1:]:
            pa, pb = plans[a], plans[b]
            count = max(len(pa), len(pb))
            if count < 2:
                continue
            # Vectorised screen: |gap(u)| >= |gap(0)| - (|da| + |db|), so segments that stay far apart
            # are skipped; every remaining segment gets the original exact sampled test.
            ks = np.arange(count - 1)
            xya = np.array([p[1:] for p in pa], dtype=float)
            xyb = np.array([p[1:] for p in pb], dtype=float)
            a0, a1 = xya[np.minimum(ks, len(pa) - 1)], xya[np.minimum(ks + 1, len(pa) - 1)]
            b0, b1 = xyb[np.minimum(ks, len(pb) - 1)], xyb[np.minimum(ks + 1, len(pb) - 1)]
            gap = np.hypot(*(a0 - b0).T)
            slack = np.hypot(*(a1 - a0).T) + np.hypot(*(b1 - b0).T)
            for k in np.nonzero(gap - slack <= limit + 1e-6)[0]:
                k = int(k)
                a0k, a1k = pa[min(k, len(pa)-1)][1:], pa[min(k+1, len(pa)-1)][1:]
                b0k, b1k = pb[min(k, len(pb)-1)][1:], pb[min(k+1, len(pb)-1)][1:]
                for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                    ax = a0k[0] + u * (a1k[0] - a0k[0])
                    ay = a0k[1] + u * (a1k[1] - a0k[1])
                    bx = b0k[0] + u * (b1k[0] - b0k[0])
                    by = b0k[1] + u * (b1k[1] - b0k[1])
                    if math.hypot(ax - bx, ay - by) < limit:
                        return False
    return True


def plan_all(blocked, robot_poses, payload_xy):
    """Plan all three timed docking approaches with prioritized space-time A*.

    Try several robot priorities because a random obstacle layout can make one
    priority order unsuitable. Each accepted route reserves its swept path and
    its final dock for every later robot.
    """
    orders = (
        ("r3", "r2", "r1"), ("r3", "r1", "r2"),
        ("r2", "r3", "r1"), ("r2", "r1", "r3"),
        ("r1", "r3", "r2"), ("r1", "r2", "r3"),
    )
    # Start-circle masks for every robot, built once (identical expression and axis use as before).
    yy, xx = np.indices(blocked.shape)
    start_zone = {}
    for other in ROBOTS:
        ox, oy = robot_poses[other]
        start_zone[other] = ((xx * PLAN_CELL + 0.5 * PLAN_CELL - ox) ** 2 +
                             (yy * PLAN_CELL + 0.5 * PLAN_CELL - oy) ** 2 < MIN_SEPARATION ** 2)
    failures = []
    for order in orders:
        reservations, plans = [], {}
        try:
            for robot in order:
                goal = (payload_xy[0] + SLOTS[robot][0],
                        payload_xy[1] + SLOTS[robot][1])
                local_blocked = blocked.copy()
                # Other robots occupy their start circles until their scheduled
                # paths move them away. Keep these areas unavailable to this path.
                for other in ROBOTS:
                    if other == robot:
                        continue
                    local_blocked |= start_zone[other]
                local_blocked[to_cell(robot_poses[robot])] = False
                local_blocked[to_cell(goal)] = False

                cells = plan_one_space_time(local_blocked, robot_poses[robot], goal, reservations)
                if cells is None:
                    raise RuntimeError(f"space-time A* failed for {robot}")
                reservations.append({"cells": cells})
                pts = [(k * APPROACH_DT, *to_world(c)) for k, c in enumerate(cells)]
                pts[0] = (0.0, float(robot_poses[robot][0]), float(robot_poses[robot][1]))
                pts[-1] = (pts[-1][0], float(goal[0]), float(goal[1]))
                plans[robot] = pts

            if _plans_are_separated(plans):
                return plans
            failures.append(f"priority {order}: final swept-path separation check failed")
        except RuntimeError as exc:
            failures.append(f"priority {order}: {exc}")

    raise RuntimeError("no collision-free docking schedule found; " + "; ".join(failures))



@lru_cache(maxsize=8)
def _carry_kernel(margin):
    """Formation footprint kernel and its extents for a given margin (depends on nothing else)."""
    offsets = [SLOTS[r] for r in ROBOTS]
    robot_reach = ROBOT_RADIUS + margin
    payload_x = PAYLOAD_HALF_X + margin
    payload_y = PAYLOAD_HALF_Y + margin

    # True footprint bounds relative to the payload centre.  These are
    # intentionally asymmetric in x because r2 is only on the payload's left.
    min_x = min(-payload_x, *(x - robot_reach for x, _ in offsets))
    max_x = max(payload_x, *(x + robot_reach for x, _ in offsets))
    min_y = min(-payload_y, *(y - robot_reach for _, y in offsets))
    max_y = max(payload_y, *(y + robot_reach for _, y in offsets))

    # A centred odd kernel must contain the whole (possibly asymmetric) shape.
    rx = int(math.ceil(max(abs(min_x), abs(max_x)) / PLAN_CELL))
    ry = int(math.ceil(max(abs(min_y), abs(max_y)) / PLAN_CELL))
    kernel = np.zeros((2 * ry + 1, 2 * rx + 1), dtype=np.uint8)
    for iy, yy in enumerate(range(-ry, ry + 1)):
        for ix, xx in enumerate(range(-rx, rx + 1)):
            x, y = xx * PLAN_CELL, yy * PLAN_CELL
            inside = abs(x) <= payload_x and abs(y) <= payload_y
            if not inside:
                inside = any(
                    math.hypot(x - ox, y - oy) <= robot_reach
                    for ox, oy in offsets
                )
            if inside:
                kernel[iy, ix] = 1
    return kernel, min_x, max_x, min_y, max_y


def carry_grid(occupied, margin=None):
    """Build the C-space grid for the exact, fixed Task 3B carrying formation.

    The three robot centres are the asymmetric offsets in SLOTS.  Do not mirror
    those offsets: OpenCV dilation already reflects the kernel when it grows
    obstacles, which is the required obstacle Minkowski sum for a translating
    fixed-orientation footprint.
    """
    if margin is None:
        margin = SAFETY_MARGIN
    kernel, min_x, max_x, min_y, max_y = _carry_kernel(margin)

    # Convert the camera-resolution occupancy map (GRID_CELLS x GRID_CELLS)
    # to the planner resolution (PLAN_CELL) BEFORE dilation.  The A* cell
    # conversion and to_world() both use PLAN_CELL, so retaining the 244-grid
    # here would make every planned coordinate refer to the wrong half-arena.
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centres = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centres / CELL_SIZE).astype(int), GRID_CELLS - 1)
    base = occupied[np.ix_(fine, fine)].astype(np.uint8)

    # occupied/base is [y,x]; transpose the dilated result to planner [x,y].
    # cv2.dilate reflects the kernel internally, so the one-sided r2 slot
    # remains one-sided in the physical formation rather than being duplicated.
    grown = cv2.dilate(base, kernel) > 0
    blocked = grown.T.copy()

    # Keep the complete footprint inside the arena using directional clearances.
    blocked[centres < -min_x, :] = True
    blocked[centres > ARENA_SIZE - max_x, :] = True
    blocked[:, centres < -min_y] = True
    blocked[:, centres > ARENA_SIZE - max_y] = True
    return blocked


def _carry_wall_mask(blocked, margin):
    """Mark cells where the formation would hang outside the arena."""
    n = blocked.shape[0]
    centres = (np.arange(n) + 0.5) * PLAN_CELL
    offsets = [SLOTS[r] for r in ROBOTS]
    robot_reach = ROBOT_RADIUS + margin
    payload_x = PAYLOAD_HALF_X + margin
    payload_y = PAYLOAD_HALF_Y + margin
    min_x = min(-payload_x, *(x - robot_reach for x, _ in offsets))
    max_x = max(payload_x, *(x + robot_reach for x, _ in offsets))
    min_y = min(-payload_y, *(y - robot_reach for _, y in offsets))
    max_y = max(payload_y, *(y + robot_reach for _, y in offsets))
    blocked[centres < -min_x, :] = True
    blocked[centres > ARENA_SIZE - max_x, :] = True
    blocked[:, centres < -min_y] = True
    blocked[:, centres > ARENA_SIZE - max_y] = True


def _timed_polyline(start, goal, pts, speed=CARRY_SPEED):
    pts = list(pts)
    pts[0], pts[-1] = tuple(start), tuple(goal)
    out, t = [(0.0, float(start[0]), float(start[1]))], 0.0
    for a, b in zip(pts, pts[1:]):
        d = math.dist(a, b)
        if d < 1e-8:
            continue
        t += d / speed
        out.append((t, float(b[0]), float(b[1])))
    if len(out) == 1:
        out.append((0.0, float(goal[0]), float(goal[1])))
    return out


def plan_carry(blocked, start, goal, margin=None, clear_r=(0.32, 0.36)):
    """Single-leg A* for the payload centre; open start/goal after inflation.

    Nearby pillars dilated by the whole formation often bury the detected
    payload cell and the hexagon centre. Those poses are already occupied by
    the formation itself, so they must be free for the search.
    """
    if margin is None:
        margin = SAFETY_MARGIN
    blocked = blocked.copy()
    clear_circle_plan(blocked, start, clear_r[0])
    clear_circle_plan(blocked, goal, clear_r[1])
    _carry_wall_mask(blocked, margin)

    s = nearest_free(blocked, start, max_r=0.40)
    g = nearest_free(blocked, goal, max_r=0.40)
    if s is None or g is None:
        return None
    cells = astar(blocked, s, g)
    if cells is None:
        return None
    pts = [to_world(c) for c in cells]
    pts = simplify(blocked, pts)
    return _timed_polyline(start, goal, pts)


def slim_carry_occupied(frame, payload_xy):
    """Pillars-first obstacle map for a last-resort carry plan (less false solids)."""
    keep = pillar_mask(frame).copy()
    # Keep only large saturated blobs (stations / other crates), drop thin paint.
    hsv = _median_hsv(frame)
    coloured = cv2.inRange(hsv, (0, 80, 50), (179, 255, 255))
    coloured = cv2.morphologyEx(coloured, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    coloured = cv2.resize(coloured, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA) > 0
    keep |= coloured
    clear_circle(keep, payload_xy, 0.38)
    clear_circle(keep, DESTINATION, 0.40)
    for p in STARTS.values():
        clear_circle(keep, p, ROBOT_RADIUS + 0.03)
    return keep


def pillars_only_occupied(frame, payload_xy):
    """Last resort: only grey pillars, with the crate and hexagon areas cleared."""
    keep = pillar_mask(frame).copy()
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    clear_circle(keep, payload_xy, 0.40)
    clear_circle(keep, DESTINATION, 0.42)
    return keep


def plan_carry_any(occupied, frame, payload_xy):
    """Try full formation C-space, then relaxed margins, then a slim obstacle map."""
    attempts = [
        (occupied, SAFETY_MARGIN, (0.32, 0.36)),
        (occupied, 0.012, (0.36, 0.40)),
        (occupied, 0.0, (0.40, 0.42)),
        (slim_carry_occupied(frame, payload_xy), 0.0, (0.42, 0.45)),
        (pillars_only_occupied(frame, payload_xy), 0.0, (0.42, 0.45)),
    ]
    for occ, margin, clear_r in attempts:
        blocked = carry_grid(occ, margin=margin)
        path = plan_carry(blocked, payload_xy, DESTINATION, margin=margin, clear_r=clear_r)
        if path is not None:
            return path, margin
    return None, None


def diagnose_carry(occupied, frame, payload_xy, out_dir="/tmp/task3b_debug"):
    """Explain WHY the carry search failed and save images to look at."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    n = int(round(ARENA_SIZE / PLAN_CELL))
    blocked = carry_grid(occupied, margin=0.0)
    _carry_wall_mask(blocked, 0.0)
    clear_circle_plan(blocked, payload_xy, 0.40)
    clear_circle_plan(blocked, DESTINATION, 0.42)
    lab_n, lab = cv2.connectedComponents((~blocked).astype(np.uint8))
    sc, gc = to_cell(payload_xy), to_cell(DESTINATION)
    same = lab[sc] != 0 and lab[sc] == lab[gc]
    info = (f"occupied={occupied.mean() * 100:.1f}% of arena; carry-blocked(margin 0)="
            f"{blocked.mean() * 100:.1f}%; start cell free={not blocked[sc]}, goal cell free={not blocked[gc]}, "
            f"start/goal connected={same}; images in {out_dir}")
    crop = crop_arena(frame).copy()
    ov = cv2.resize(occupied.astype(np.uint8) * 255, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    crop[ov > 0] = (0.5 * crop[ov > 0] + 0.5 * np.array((0, 0, 255))).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "occupied_overlay.png"), crop)
    img = np.where(blocked.T, 40, 220).astype(np.uint8)  # [y, x] for viewing
    img = cv2.cvtColor(cv2.resize(img, (n * 4, n * 4), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for c, col in ((sc, (0, 200, 0)), (gc, (255, 0, 0))):
        cv2.circle(img, (c[0] * 4 + 2, c[1] * 4 + 2), 8, col, -1)
    cv2.imwrite(os.path.join(out_dir, "carry_blocked.png"), img)
    return info


def save_debug_overlay(frame, occupied, plans, out_dir="/tmp/task3b_debug"):
    """Save the camera crop with the planner's obstacle map (red) and planned paths (green)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    crop = crop_arena(frame).copy()
    ov = cv2.resize(occupied.astype(np.uint8) * 255, (crop.shape[1], crop.shape[0]),
                    interpolation=cv2.INTER_NEAREST)
    crop[ov > 0] = (0.5 * crop[ov > 0] + 0.5 * np.array((0, 0, 255))).astype(np.uint8)
    scale = ARENA_PIXELS / ARENA_SIZE
    for plan in plans:
        pts = np.array([[int(x * scale), int(y * scale)] for _, x, y in plan], dtype=np.int32)
        cv2.polylines(crop, [pts], False, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(out_dir, "plan_overlay.png"), crop)
    return os.path.join(out_dir, "plan_overlay.png")


def to_path_msg(plan, start_time):
    msg = Path()
    msg.header.frame_id = "odom"
    msg.header.stamp = start_time.to_msg()
    for t, x, y in plan:
        ps = PoseStamped()
        ps.header.frame_id = "odom"
        ps.header.stamp = (start_time + Duration(seconds=float(t))).to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.w = 1.0
        msg.poses.append(ps)
    return msg


class Task3BPlanner(Node):
    def __init__(self):
        super().__init__("task_3b_path_planner")
        self.poses = {}
        self.pubs = {r: self.create_publisher(Path, f"/{r}/plan", LATCHED) for r in ROBOTS}
        self.carry_pub = self.create_publisher(Path, "/carry_plan", LATCHED)
        for r in ROBOTS:
            self.create_subscription(Odometry, f"/{r}/odom", self._odom_cb(r), 10)
        self.planned = False
        self._retry_after = 0.0
        self._fail_streak = 0
        self.create_timer(0.5, self.tick)
        self.get_logger().info("Task 3B planner ready: detect payload_gamma, plan 3 docks + carry")

    def _odom_cb(self, robot):
        def cb(msg):
            p = msg.pose.pose.position
            self.poses[robot] = (float(p.x), float(p.y))
        return cb

    def tick(self):
        if self.planned or len(self.poses) != 3:
            return
        now = time.monotonic()
        if now < self._retry_after:
            return
        try:
            payload_xy, payload_mask, frame = find_payload_stable()
            self.get_logger().info(
                f"payload_gamma at ({payload_xy[0]:.3f}, {payload_xy[1]:.3f}) in /odom")
            raw = frame_to_occupancy(frame)
            occupied = remove_drivable(frame, raw, list(self.poses.values()),
                                       [tuple(payload_xy[i] + SLOTS[r][i] for i in (0, 1)) for r in ROBOTS],
                                       payload_mask)
            docking_goals = [(payload_xy[0] + SLOTS[r][0], payload_xy[1] + SLOTS[r][1]) for r in ROBOTS]
            approach_blocked = planning_grid(occupied, docking_goals)
            approach = plan_all(approach_blocked, self.poses, payload_xy)
            carry, margin = plan_carry_any(occupied, frame, payload_xy)
            if carry is None:
                try:
                    self.get_logger().error("carry diagnostics: " + diagnose_carry(occupied, frame, payload_xy))
                except Exception as dexc:
                    self.get_logger().error(f"carry diagnostics failed: {dexc}")
                raise RuntimeError(
                    f"carry A* failed from detected payload "
                    f"({payload_xy[0]:.3f},{payload_xy[1]:.3f}) to destination "
                    f"{DESTINATION}; corridor sealed even with slim obstacles")
            if margin is not None and margin < SAFETY_MARGIN:
                self.get_logger().warn(f"carry planned with reduced margin={margin:.3f} m")
            start = self.get_clock().now() + Duration(seconds=START_DELAY)
            for r in ROBOTS:
                self.pubs[r].publish(to_path_msg(approach[r], start))
                self.get_logger().info(f"published /{r}/plan: {len(approach[r])} time-space samples")
            # Carry path times are relative; follower starts its clock only after all 3 attach.
            carry_msg = to_path_msg(carry, self.get_clock().now())
            self.carry_pub.publish(carry_msg)
            self.get_logger().info(
                "published /carry_plan: %d poses; payload %.3f, %.3f -> destination" %
                (len(carry), payload_xy[0], payload_xy[1]))
            try:
                shown = [carry]
                self.get_logger().info("debug overlay saved: " + save_debug_overlay(frame, occupied, shown))
            except Exception as oexc:
                self.get_logger().warn(f"debug overlay failed: {oexc}")
            self.planned = True
            self._fail_streak = 0
        except Exception as exc:
            self._fail_streak += 1
            # Back off so a dead camera / hard layout is not hammered every 0.5 s.
            delay = min(8.0, 1.0 * (2 ** min(self._fail_streak - 1, 3)))
            self._retry_after = time.monotonic() + delay
            self.get_logger().error(
                f"planning attempt failed (retry in {delay:.1f}s): {exc}")


def main():
    rclpy.init()
    node = Task3BPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()