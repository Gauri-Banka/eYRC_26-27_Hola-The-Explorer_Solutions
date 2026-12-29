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
*  This script is to implement Task 3A of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          [5089]
# Author List:      [Gauri Banka,Haripriya]
# Filename:         path_planner.py
# Functions:        [ read_frame, crop_arena, pixel_to_world, _hex_orientation, find_payload, frame_to_occupancy, clear_circle, pillar_mask, clear_hexagon, add_square, planning_grid, dock_offset, dock_yaw, wrap_angle, add_circle, _yaw_of_off, _crate_polygon, carry_kernel, _to_plan_grid, crate_extent, carry_grid, crate_only_grid, robot_only_grid, base_occupancy, to_cell, to_world, nearest_free, clearance_map, astar, line_clear, simplify, astar_route, blocked_debug, plan_approach_left, plan_approach_diag, plan_approach_one, save_carry_debug, route_length, plan_approach, add_rotated_square, exit_checker, plan_carry, heading_off, disc_grid, _search_carry, plan_carry_multi, plan_carry_any, plan_return, save_route_debug, main ]
# Global variables: [ ROBOT, PAYLOAD_NAME, ARENA_SIZE, CONTROL_HZ, WHEEL_RADIUS_M, CHASSIS_RADIUS_M, WHEEL_ANGLES_RAD, BODY_TO_WHEEL, WHEEL_LIMIT, MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED, POSITION_KP, YAW_KP, MIN_MOVE_SPEED, WAYPOINT_TOLERANCE, SLOW_SPEED, SLOW_WAYPOINT_TOLERANCE, LOOKAHEAD, SLOW_LOOKAHEAD, TURN_TOLERANCE, YAW_SLOWDOWN, STOP_TOLERANCE, END_TOL, SETTLE_TICKS, ATTACH_RETRY_WAIT, MAX_ATTACH_TRIES, NUDGE, WHEEL_COMMAND_SIGN, BODY_YAW_SIGN, HAVE_ROS, Node. ]
import heapq
import math
from collections import OrderedDict
from functools import lru_cache

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String


# ------------------------------- Task geometry -------------------------------

ROBOT = "r2"
PAYLOAD_NAME = "payload_beta"

ARENA_SIZE = 2.4384
ROBOT_RADIUS = 0.084
SAFETY_MARGIN = 0.030

# Camera frame is 1280x720. The arena floor crop is specified in camera pixels.
CAMERA_URL = "http://127.0.0.1:8080/stream"
ARENA_LEFT, ARENA_TOP, ARENA_PIXELS = 304, 24, 671

# /odom frame: origin at arena top-left; +x right; +y down.
START_POSE = (1.2192, 2.2616, -math.pi / 2.0)
DESTINATION = (1.2192, 1.2192)
# The robot docks at one of the four TRIANGLE markers on the pad (the diagonals), never at
# the four rectangles. Angle = direction from the crate centre to the robot centre, in the
# /odom frame (x right, y down): -45 = up-right, 45 = down-right, -135 = up-left, 135 = down-left.
DOCK_DIST = 0.1798             # robot centre to crate centre when docked
# The first attach try said "Too close ... back off" and only worked after a 5 mm nudge away.
# So the left dock's final point is moved 5 mm away from the crate: first try should succeed.
DOCK_BACKOFF = 0.005
# Which side to dock on:
#   "LEFT"     - the task table's slot: robot centre (-0.1798, 0) from the crate, yaw 0
#   "DIAGONAL" - the four diagonal slots (like the example picture); the shortest one that works
#   "AUTO"     - LEFT first (what the task table says); only if that is impossible in this
#                random pillar layout, fall back to the diagonals instead of giving up
DOCK_SIDE = "AUTO"
_DIAGS = (-45.0, 45.0, -135.0, 135.0)
DOCK_TIERS = {"LEFT": [(180.0,)], "DIAGONAL": [_DIAGS], "AUTO": [(180.0,), _DIAGS]}[DOCK_SIDE]
DOCK_ANGLES = tuple(a for tier in DOCK_TIERS for a in tier)
PAYLOAD_RADIUS = 0.115         # the crate is hexagonal; modelled as a circle
STAGE_FAR = 0.20               # staging point this far beyond the dock, on the dock diagonal
STAGE_NEAR = 0.08              # slow pause point this far beyond the dock

PAYLOAD_HALF_X = 0.1088
PAYLOAD_HALF_Y = 0.1089

GRID_CELLS = 244
CELL_SIZE = ARENA_SIZE / GRID_CELLS
PLAN_CELL = 0.02
PLAN_SPEED = 0.45
CARRY_SPEED = 0.35
START_DELAY = 2.0
GOAL_TOLERANCE = 0.04

# Original arena sand calibration from the supplied planner.
SAND_LOW = (10, 40, 170)
SAND_HIGH = (30, 120, 255)

# Bright cyan/teal top face of payload_beta, sampled from the supplied
# beginning/result screenshots after resizing them to the 1280x720 camera size.
TEAL_LOW = (75, 130, 150)
TEAL_HIGH = (100, 255, 255)
# Perspective: the camera looks down from above the arena centre, so the crate's TOP face
# (the thing we detect) appears pushed away from the image centre compared with the crate's
# real centre on the floor. Calibrated from the attach reply: crate detected at x=0.296 but the
# service measured 0.207 m robot-to-crate, i.e. the real centre was ~0.027 m further in.
# Real position = arena centre + (detected - arena centre) * (1 - CAMERA_PARALLAX).
CAMERA_PARALLAX = 0.029

PAYLOAD_MIN_AREA = 650
PAYLOAD_MAX_AREA = 1350
PAYLOAD_MIN_SIDE = 30
PAYLOAD_MAX_SIDE = 48

# The central hexagon is only painted on the floor: the robot may drive over it.
# Vertices point left/right, circumradius measured from the camera picture (0.37 m)
# plus the light-blue glow round it.
HEX_RADIUS = 0.42
# Pillars are GREY: very low colour saturation (HSV). Same numbers as Task 2B.
PILLAR_S_MAX = 60
PILLAR_V_MAX = 215

# Robot body, measured from the picture: the solenoid tip is 0.070 m ahead of the
# centre, the tail about 0.065-0.075 m behind it.
ROBOT_TIP = 0.070
ROBOT_TAIL = 0.075

# Docking lane (the dock can be a narrow channel between the wall and the crate)
LANE_EDGE = 0.012      # m, least gap to the wall / crate face while sliding in
LANE_GAP = 0.030       # m, wanted gap between the tip and the crate face while sliding in
LANE_LEN = 0.40        # m, the lane starts this far above / below the dock
STAGE_DIST = 0.18      # m, staging point this far to the right of the lane entry
STAGE_SPEED = 0.15     # m/s, from the staging point to the lane entry
LANE_SPEED = 0.14      # m/s
HOP_SPEED = 0.06       # m/s, the last sideways hop into the dock
LANE_PAUSE = 0.25      # s, stop to line up at the lane entry and at the lane end

APPROACH_INFLATIONS = (ROBOT_RADIUS + SAFETY_MARGIN, ROBOT_RADIUS + 0.015, ROBOT_RADIUS + 0.005)
LANE_ENTRY_DISTS = (0.50, 0.40, 0.30, 0.22)   # m, tried in turn (the lane is carved for the longest)

RETURN_INFLATIONS = (ROBOT_RADIUS + SAFETY_MARGIN, ROBOT_RADIUS + 0.018, ROBOT_RADIUS + 0.008, ROBOT_RADIUS + 0.004)
RETREAT = 0.10         # m, back away from the crate (to the left) before the return trip
CARRY_MARGINS = (0.030, 0.015, 0.005)   # shape margins tried in turn for the carry
CARRY_WALL_GAP = 0.012

PATH_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


# -------------------------------- Camera --------------------------------------

def read_frame(url=CAMERA_URL):
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(
            f"No camera frame received from {url}. Is the simulator running?"
        )
    return frame


def crop_arena(frame):
    if frame is None or frame.shape[0] < ARENA_TOP + ARENA_PIXELS or \
            frame.shape[1] < ARENA_LEFT + ARENA_PIXELS:
        raise ValueError(
            "Camera frame is smaller than the specified 1280x720 arena crop. "
            f"Received shape={None if frame is None else frame.shape}"
        )
    return frame[
        ARENA_TOP:ARENA_TOP + ARENA_PIXELS,
        ARENA_LEFT:ARENA_LEFT + ARENA_PIXELS
    ]


def pixel_to_world(px, py):
    """Arena-crop pixel coordinate to /odom metres."""
    return (
        float(px) * ARENA_SIZE / ARENA_PIXELS,
        float(py) * ARENA_SIZE / ARENA_PIXELS
    )


def _hex_orientation(approx):
    pts = np.asarray(approx, dtype=np.float64).reshape(-1, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    c = float(np.mean(np.cos(6.0 * angles)))
    s = float(np.mean(np.sin(6.0 * angles)))
    angle = math.atan2(s, c) / 6.0
    return (angle + math.pi / 6.0) % (math.pi / 3.0) - math.pi / 6.0


def find_payload(frame, debug_path="/tmp/task3a_payload_detection.png"):
    """
    Detect payload_beta from a fresh BGR camera frame.

    Returns None when no valid/unique target is found. Otherwise returns:
      {
        "center_px": (u, v),       # pixels relative to arena crop
        "center": (x, y),         # metres in /odom
        "angle": radians,         # visual hexagon orientation modulo 60 deg
        "bbox": (x, y, w, h),
        "area": contour area
      }

    The detector looks for the small, bright teal six-sided top face. It rejects
    the large teal station ring and the central receptacle by size/shape.
    NOTE: measured on the camera picture, the top face sits on the same spot as its
    pad's centre (the camera does not push it sideways noticeably), so no
    "pull back towards the camera" correction is applied.
    """
    arena = crop_arena(frame)
    hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv, np.asarray(TEAL_LOW, dtype=np.uint8),
        np.asarray(TEAL_HIGH, dtype=np.uint8)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if not PAYLOAD_MIN_AREA <= area <= PAYLOAD_MAX_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if not (PAYLOAD_MIN_SIDE <= w <= PAYLOAD_MAX_SIDE and
                PAYLOAD_MIN_SIDE <= h <= PAYLOAD_MAX_SIDE):
            continue
        if not 0.78 <= (w / float(h)) <= 1.28:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
        if len(approx) != 6 or not cv2.isContourConvex(approx):
            continue

        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-9:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        # The supplied screenshots show a roughly 38x39 px target top face.
        size_error = abs(w - 38) + abs(h - 39)
        candidates.append(
            (size_error, contour, approx, (cx, cy), (x, y, w, h), area)
        )

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    # Do not silently choose between two similarly plausible teal hexagons.
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5:
        return None

    _, contour, approx, (cx, cy), bbox, area = candidates[0]
    wx, wy = pixel_to_world(cx, cy)
    mid = ARENA_SIZE / 2.0
    world = (mid + (wx - mid) * (1.0 - CAMERA_PARALLAX),
             mid + (wy - mid) * (1.0 - CAMERA_PARALLAX))
    angle = _hex_orientation(approx)

    debug = arena.copy()
    cv2.drawContours(debug, [contour], -1, (0, 255, 0), 2)
    cv2.polylines(debug, [approx], True, (0, 0, 255), 2)
    cv2.circle(debug, (int(round(cx)), int(round(cy))), 4, (255, 0, 0), -1)
    cv2.putText(
        debug,
        f"{PAYLOAD_NAME}: px=({cx:.1f},{cy:.1f}) "
        f"odom=({world[0]:.3f},{world[1]:.3f})",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2
    )
    cv2.imwrite(debug_path, debug)

    return {
        "center_px": (float(cx), float(cy)),
        "center": world,
        "angle": float(angle),
        "bbox": bbox,
        "area": float(area),
    }


# ----------------------------- Occupancy mapping -----------------------------

class _LRU:
    """Tiny LRU map used to remember results of pure functions (same inputs -> same output)."""
    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()

    def get(self, key):
        if key not in self.d:
            return _MISS
        self.d.move_to_end(key)
        return self.d[key]

    def put(self, key, value):
        self.d[key] = value
        self.d.move_to_end(key)
        while len(self.d) > self.cap:
            self.d.popitem(last=False)


_MISS = object()
_GRID_CACHE = _LRU(160)      # carry / crate / robot grids keyed by occupancy content + shape parameters
_SEARCH_CACHE = _LRU(8)      # finished heading searches (those without an exit check)
_FRAME_MEMO = [None, {}]     # [frame, {name: value}]: everything derived from the current camera frame


def _frame_memo(frame):
    if _FRAME_MEMO[0] is not frame:
        _FRAME_MEMO[0] = frame
        _FRAME_MEMO[1] = {}
    return _FRAME_MEMO[1]


def _occ_key(occupied):
    return (occupied.shape, occupied.tobytes())


def _median_hsv(frame):
    """HSV of the median-blurred arena crop, computed once per frame (read-only)."""
    memo = _frame_memo(frame)
    if "hsv" not in memo:
        memo["hsv"] = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    return memo["hsv"]


def frame_to_occupancy(frame):
    """Return [row=y, col=x] bool map; True means any non-sand obstacle."""
    memo = _frame_memo(frame)
    if "occ" not in memo:
        hsv = _median_hsv(frame)
        free = cv2.inRange(hsv, SAND_LOW, SAND_HIGH)
        obstacles = cv2.bitwise_not(free)
        obstacles = cv2.morphologyEx(
            obstacles, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(
            obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(obstacles, contours, -1, 255, cv2.FILLED)
        small = cv2.resize(
            obstacles, (GRID_CELLS, GRID_CELLS),
            interpolation=cv2.INTER_AREA
        )
        memo["occ"] = small > 0
    return memo["occ"].copy()          # callers modify the map in place


@lru_cache(maxsize=8)
def _cell_grid(shape):
    """World x / y of every cell centre on a camera-resolution grid, built once per shape."""
    rows, cols = np.indices(shape)
    return (cols + 0.5) * CELL_SIZE, (rows + 0.5) * CELL_SIZE


def clear_circle(occupied, xy, radius):
    """Clear a known traversable/intentional region in-place."""
    x, y = _cell_grid(occupied.shape)
    occupied[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2] = False


def pillar_mask(frame):
    """Grey things only (pillars, safes), as a GRID_CELLS x GRID_CELLS bool grid. Used to
    keep real obstacles that happen to sit next to the hexagon. (Cached per frame, read-only.)"""
    memo = _frame_memo(frame)
    if "pillar" not in memo:
        hsv = _median_hsv(frame)
        grey = cv2.inRange(hsv, (0, 0, 0), (179, PILLAR_S_MAX, PILLAR_V_MAX))
        grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        small = cv2.resize(grey, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)
        mask = small > 0
        mask.setflags(write=False)
        memo["pillar"] = mask
    return memo["pillar"]


def clear_hexagon(occupied, protect=None, centre=DESTINATION, radius=HEX_RADIUS):
    """The central hexagon is floor paint: free it (in place). `protect` (grey pillars)
    stays an obstacle even inside the hexagon's outline."""
    pts = [((centre[0] + radius * math.cos(math.radians(a))) / CELL_SIZE,
            (centre[1] + radius * math.sin(math.radians(a))) / CELL_SIZE)
           for a in range(0, 360, 60)]
    mask = np.zeros(occupied.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(pts)).astype(np.int32)], 1)
    free = mask > 0
    if protect is not None:
        free &= ~protect
    occupied[free] = False


def add_square(occupied, xy, half):
    """Mark a square of half-size `half` m centred on xy as an obstacle (in place)."""
    x0 = max(int((xy[0] - half) / CELL_SIZE), 0)
    x1 = min(int(math.ceil((xy[0] + half) / CELL_SIZE)), GRID_CELLS)
    y0 = max(int((xy[1] - half) / CELL_SIZE), 0)
    y1 = min(int(math.ceil((xy[1] + half) / CELL_SIZE)), GRID_CELLS)
    occupied[y0:y1, x0:x1] = True


def planning_grid(occupied, inflation_radius, walls=True):
    """
    Convert image grid [y,x] into planner grid [x,y] and inflate obstacles by
    the requested robot footprint. walls=False leaves the wall margin open (only
    used for the docking lane, which hugs the wall on purpose).
    """
    k = int(math.ceil(inflation_radius / CELL_SIZE))
    disc = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)
    )
    inflated = cv2.dilate(occupied.astype(np.uint8), disc) > 0

    n = int(round(ARENA_SIZE / PLAN_CELL))
    centres = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centres / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T

    if walls:
        near_wall = (
            (centres < inflation_radius) |
            (centres > ARENA_SIZE - inflation_radius)
        )
        blocked[near_wall, :] = True
        blocked[:, near_wall] = True
    return blocked


def dock_offset(angle_deg):
    a = math.radians(angle_deg)
    return (DOCK_DIST * math.cos(a), DOCK_DIST * math.sin(a))


def dock_yaw(angle_deg):
    """Heading that points the red arrow at the crate centre."""
    return wrap_angle(math.radians(angle_deg) + math.pi)


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def add_circle(occupied, xy, radius):
    x, y = _cell_grid(occupied.shape)
    occupied[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2] = True


def _yaw_of_off(off):
    """Heading of the robot when the crate sits at `off` behind it (crate straight ahead)."""
    return math.atan2(-off[1], -off[0])


def _crate_polygon(margin, yaw, centre_cells):
    """Corners (in cells, cv2 order x=col, y=row) of the crate SQUARE (real footprint,
    rotated with the robot's heading) grown by `margin`."""
    hx = (PAYLOAD_HALF_X + margin) / CELL_SIZE
    hy = (PAYLOAD_HALF_Y + margin) / CELL_SIZE
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(centre_cells[0] + dx * c - dy * s, centre_cells[1] + dx * s + dy * c)
           for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
    return np.round(np.array(pts)).astype(np.int32)


@lru_cache(maxsize=512)
def carry_kernel(margin, off, yaw=None):
    """Robot + crate as ONE fixed shape (the robot holds its heading while carrying),
    in grid cells, centred on the CRATE's centre: the crate SQUARE (rotated to the heading)
    plus the robot circle sitting at `off`, both grown by `margin`."""
    if yaw is None:
        yaw = _yaw_of_off(off)
    half = int(math.ceil((math.hypot(*off) + ROBOT_RADIUS + margin) / CELL_SIZE)) + 4
    kern = np.zeros((2 * half + 1, 2 * half + 1), np.uint8)
    cv2.fillPoly(kern, [_crate_polygon(margin, yaw, (half, half))], 1)
    cx = half + int(round(off[0] / CELL_SIZE))      # x -> columns
    cy = half + int(round(off[1] / CELL_SIZE))      # y -> rows
    cv2.circle(kern, (cx, cy), int(math.ceil((ROBOT_RADIUS + margin) / CELL_SIZE)), 1, -1)
    return kern


def _to_plan_grid(inflated):
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centres = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centres / CELL_SIZE).astype(int), GRID_CELLS - 1)
    return inflated[np.ix_(fine, fine)].T.copy(), centres


def crate_extent(margin, yaw):
    """Half-width of the rotated crate square along x / y (for the arena wall)."""
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return ((PAYLOAD_HALF_X + margin) * c + (PAYLOAD_HALF_Y + margin) * s,
            (PAYLOAD_HALF_X + margin) * s + (PAYLOAD_HALF_Y + margin) * c)


def carry_grid(occupied, margin, off, yaw=None, _okey=None):
    """blocked[x, y] for planning the CRATE's centre as a single point: every obstacle
    grows by the whole robot + crate shape. The arena wall is handled separately.
    (Memoised on the occupancy content; the result is read-only.)"""
    if yaw is None:
        yaw = _yaw_of_off(off)
    key = ("carry", _okey or _occ_key(occupied), margin, tuple(off), yaw)
    hit = _GRID_CACHE.get(key)
    if hit is _MISS:
        hit = _carry_grid_uncached(occupied, margin, off, yaw)
        hit.setflags(write=False)
        _GRID_CACHE.put(key, hit)
    return hit


def _carry_grid_uncached(occupied, margin, off, yaw):
    """blocked[x, y] for planning the CRATE's centre as a single point: every obstacle
    grows by the whole robot + crate shape. The arena wall is handled separately."""
    inflated = cv2.dilate(occupied.astype(np.uint8), carry_kernel(margin, off, yaw)) > 0
    blocked, centres = _to_plan_grid(inflated)

    gap = CARRY_WALL_GAP
    ex, ey = crate_extent(margin, yaw)
    def lo(e, o):   # smallest crate-centre coordinate on an axis
        return max(e, ROBOT_RADIUS + gap - o)
    def hi(e, o):   # largest
        return ARENA_SIZE - max(e, ROBOT_RADIUS + gap + o)
    blocked[centres < lo(ex, off[0]), :] = True
    blocked[centres > hi(ex, off[0]), :] = True
    blocked[:, centres < lo(ey, off[1])] = True
    blocked[:, centres > hi(ey, off[1])] = True
    return blocked


def crate_only_grid(occupied, margin, yaw, _okey=None):
    """blocked[x, y] for the crate's centre alone (square rotated by `yaw`), walls included.
    Used to check the crate's swing while the robot turns on the spot."""
    key = ("crate", _okey or _occ_key(occupied), margin, yaw)
    hit = _GRID_CACHE.get(key)
    if hit is _MISS:
        hit = _crate_only_grid_uncached(occupied, margin, yaw)
        hit.setflags(write=False)
        _GRID_CACHE.put(key, hit)
    return hit


def _crate_only_grid_uncached(occupied, margin, yaw):
    """blocked[x, y] for the crate's centre alone (square rotated by `yaw`), walls included.
    Used to check the crate's swing while the robot turns on the spot."""
    half = int(math.ceil((math.hypot(PAYLOAD_HALF_X, PAYLOAD_HALF_Y) + margin) / CELL_SIZE)) + 3
    kern = np.zeros((2 * half + 1, 2 * half + 1), np.uint8)
    cv2.fillPoly(kern, [_crate_polygon(margin, yaw, (half, half))], 1)
    blocked, centres = _to_plan_grid(cv2.dilate(occupied.astype(np.uint8), kern) > 0)
    ex, ey = crate_extent(margin, yaw)
    blocked[centres < ex, :] = True
    blocked[centres > ARENA_SIZE - ex, :] = True
    blocked[:, centres < ey] = True
    blocked[:, centres > ARENA_SIZE - ey] = True
    return blocked


def robot_only_grid(occupied, margin, _okey=None):
    """blocked[x, y] for the robot's centre alone (a disc), walls included."""
    key = ("robot", _okey or _occ_key(occupied), margin)
    hit = _GRID_CACHE.get(key)
    if hit is _MISS:
        hit = _robot_only_grid_uncached(occupied, margin)
        hit.setflags(write=False)
        _GRID_CACHE.put(key, hit)
    return hit


def _robot_only_grid_uncached(occupied, margin):
    """blocked[x, y] for the robot's centre alone (a disc), walls included."""
    r = int(math.ceil((ROBOT_RADIUS + margin) / CELL_SIZE))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    blocked, centres = _to_plan_grid(cv2.dilate(occupied.astype(np.uint8), kern) > 0)
    w = ROBOT_RADIUS + CARRY_WALL_GAP
    blocked[centres < w, :] = True
    blocked[centres > ARENA_SIZE - w, :] = True
    blocked[:, centres < w] = True
    blocked[:, centres > ARENA_SIZE - w] = True
    return blocked


def base_occupancy(frame, robot_xy, payload_xy=None, clear_payload_radius=0.0):
    """Everything non-sand is an obstacle, except what the robot may drive over.
    (Built once per camera frame and argument set; every caller gets its own copy.)"""
    memo = _frame_memo(frame)
    key = ("base", (float(robot_xy[0]), float(robot_xy[1])),
           None if payload_xy is None else (float(payload_xy[0]), float(payload_xy[1])),
           float(clear_payload_radius))
    occ = memo.get(key)
    if occ is None:
        occ = memo[key] = _build_base_occupancy(frame, robot_xy, payload_xy, clear_payload_radius)
    return occ.copy()


def _build_base_occupancy(frame, robot_xy, payload_xy=None, clear_payload_radius=0.0):
    """Everything non-sand is an obstacle, except what the robot may drive over."""
    occupied = frame_to_occupancy(frame)

    # The central hexagon is only painted on the floor (grey pillars next to it stay).
    clear_hexagon(occupied, pillar_mask(frame))

    # The three start pads are traversable locations, including the return pad.
    for start_xy in (
        (0.8969, 2.2616), (1.2192, 2.2616), (1.5415, 2.2616)
    ):
        clear_circle(occupied, start_xy, ROBOT_RADIUS + SAFETY_MARGIN + 0.02)

    # Clear R2's current camera silhouette; odometry gives its centre.
    clear_circle(occupied, robot_xy, ROBOT_RADIUS + SAFETY_MARGIN + CELL_SIZE)

    # The target payload's own pad (the crate itself is added back as a square).
    if payload_xy is not None and clear_payload_radius > 0.0:
        pillars = pillar_mask(frame)
        keep = np.zeros_like(occupied)
        add_circle(keep, payload_xy, PAYLOAD_RADIUS + 0.09)        # crate shell is grey too
        clear_circle(occupied, payload_xy, clear_payload_radius)
        occupied |= (pillars & ~keep)                              # real pillars stay
    # R2 itself is dark/grey in the camera picture, so the pillar pass above can put its body
    # back as an "obstacle" (it sticks out past the crate zone when docked). Clear it again.
    clear_circle(occupied, robot_xy, ROBOT_RADIUS + SAFETY_MARGIN + CELL_SIZE)
    return occupied


# -------------------------------- A* planner ---------------------------------

def to_cell(point):
    n = int(round(ARENA_SIZE / PLAN_CELL))
    x = min(max(int(point[0] / PLAN_CELL), 0), n - 1)
    y = min(max(int(point[1] / PLAN_CELL), 0), n - 1)
    return x, y


def to_world(cell):
    return ((cell[0] + 0.5) * PLAN_CELL,
            (cell[1] + 0.5) * PLAN_CELL)


def nearest_free(blocked, point, max_radius=0.30):
    cell = to_cell(point)
    if not blocked[cell]:
        return cell

    max_cells = int(max_radius / PLAN_CELL)
    x0, x1 = max(0, cell[0] - max_cells), min(blocked.shape[0], cell[0] + max_cells + 1)
    y0, y1 = max(0, cell[1] - max_cells), min(blocked.shape[1], cell[1] + max_cells + 1)
    free = np.argwhere(~blocked[x0:x1, y0:y1])        # row-major: the original visiting order
    best = None
    for fx, fy in free:
        candidate = (int(fx) + x0, int(fy) + y0)
        d = math.dist(to_world(candidate), point)
        if best is None or d < best[0]:               # first minimum wins, as min() did
            best = (d, candidate)
    return None if best is None else best[1]


def clearance_map(blocked):
    return cv2.distanceTransform(
        (~blocked).astype(np.uint8), cv2.DIST_L2, 5
    ) * PLAN_CELL


def astar(blocked, start, goal, clear=None):
    W, H = blocked.shape
    bl = blocked.tobytes()                  # byte lookups are far faster than numpy scalar indexing
    # Cells are packed as x*H + y, which sorts exactly like the (x, y) tuples (same tie-breaking).
    moves = [(dx, dy, dx * H + dy, math.hypot(dx, dy))
             for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))]
    s0, g0 = start[0] * H + start[1], goal[0] * H + goal[1]
    gx, gy = goal
    openq = [(0.0, 0.0, s0)]
    best = {s0: 0.0}
    parent = {s0: -1}
    closed = set()
    mult = {}                               # clearance penalty per cell, from the original expression
    inf = float("inf")
    push, pop = heapq.heappush, heapq.heappop

    while openq:
        _, cost, current = pop(openq)
        if current in closed:
            continue
        closed.add(current)

        if current == g0:
            path = []
            node = current
            while node != -1:
                path.append(divmod(node, H))
                node = parent[node]
            return path[::-1]

        cx, cy = divmod(current, H)
        for dx, dy, df, step in moves:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= W or ny < 0 or ny >= H:
                continue
            nxt = current + df
            if bl[nxt]:
                continue
            if dx and dy and (bl[current + dx * H] or bl[current + dy]):
                continue

            if clear is not None:
                m = mult.get(nxt)
                if m is None:
                    room = max(0.0, clear[nx, ny] - PLAN_CELL)
                    m = mult[nxt] = 1.0 + 2.0 * max(0.0, (0.04 - room) / 0.04)
                step *= m

            new_cost = cost + step
            if new_cost < best.get(nxt, inf):
                best[nxt] = new_cost
                parent[nxt] = current
                push(openq, (new_cost + math.hypot(gx - nx, gy - ny), new_cost, nxt))
    return None


def line_clear(blocked, a, b):
    distance = math.dist(a, b)
    steps = max(2, int(distance / (PLAN_CELL / 4.0)) + 1)
    for k in range(steps + 1):
        f = k / steps
        point = (
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f
        )
        if blocked[to_cell(point)]:
            return False
    return True


def _line_clear_list(bl, n, a, b):
    """line_clear() on a list-of-lists grid: same sample points and cell rounding as line_clear()/to_cell()."""
    distance = math.dist(a, b)
    steps = max(2, int(distance / (PLAN_CELL / 4.0)) + 1)
    hi = n - 1
    for k in range(steps + 1):
        f = k / steps
        cx = min(max(int((a[0] + (b[0] - a[0]) * f) / PLAN_CELL), 0), hi)
        cy = min(max(int((a[1] + (b[1] - a[1]) * f) / PLAN_CELL), 0), hi)
        if bl[cx][cy]:
            return False
    return True


def simplify(blocked, points):
    if len(points) <= 2:
        return points
    bl = blocked.tolist()
    n = int(round(ARENA_SIZE / PLAN_CELL))
    result = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not _line_clear_list(bl, n, points[i], points[j]):
            j -= 1
        result.append(points[j])
        i = j
    return result


def astar_route(blocked, start_xy, goal_xy, tol=GOAL_TOLERANCE, clear_map=None):
    """A* on `blocked`, then straightened. The route starts EXACTLY at start_xy and ends
    EXACTLY at goal_xy (not on the nearest free cell). None if there is no route, or the
    goal is more than `tol` from a free cell."""
    start_cell = nearest_free(blocked, start_xy)
    goal_cell = nearest_free(blocked, goal_xy)
    if start_cell is None or goal_cell is None:
        return None

    cells = astar(blocked, start_cell, goal_cell,
                  clearance_map(blocked) if clear_map is None else clear_map)
    if cells is None:
        return None

    points = simplify(blocked, [to_world(c) for c in cells])
    start_xy = (float(start_xy[0]), float(start_xy[1]))
    goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
    if math.dist(points[-1], goal_xy) > tol:
        return None
    # Start and end EXACTLY on the requested points. A cell centre that is only a hair
    # away (same cell) is replaced instead of kept, so there is no little zigzag.
    if len(points) > 1 and math.dist(points[0], start_xy) <= 0.025:
        points[0] = start_xy
    elif math.dist(points[0], start_xy) > 1e-9:
        points.insert(0, start_xy)
    if len(points) > 1 and math.dist(points[-1], goal_xy) <= 0.025:
        points[-1] = goal_xy
    elif math.dist(points[-1], goal_xy) > 1e-9:
        points.append(goal_xy)
    return points


# --------------------------------- The three legs ----------------------------

def blocked_debug(frame, blocked, start_xy, marks, name):
    """Camera picture: red = blocked for the robot's centre, green = reachable from the start,
    plus labelled points. Also returns a one-line text report."""
    n, labels = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=8)
    sc = nearest_free(blocked, start_xy)
    reach = (labels == labels[sc]) if sc is not None else np.zeros_like(blocked)
    img = crop_arena(frame).copy()
    size = (ARENA_PIXELS, ARENA_PIXELS)
    mb = cv2.resize(blocked.T.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    mr = cv2.resize(reach.T.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    img[mb] = (0.5 * img[mb] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    img[mr] = (0.6 * img[mr] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    ppm = ARENA_PIXELS / ARENA_SIZE
    parts = []
    for label, xy in marks:
        c = (int(xy[0] * ppm), int(xy[1] * ppm))
        cv2.circle(img, c, 6, (255, 0, 0), -1)
        cv2.putText(img, label, (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cell = to_cell(xy)
        parts.append("%s %s" % (label, "BLOCKED" if blocked[cell]
                                else ("reachable" if reach[cell] else "cut off")))
    cv2.imwrite(name, img)
    return "start %s | %s" % ("free" if sc is not None else "BLOCKED", ", ".join(parts))


def plan_approach_left(frame, robot_xy, payload, angle, log=print):
    """Dock on the crate's LEFT face (robot centre DOCK_DIST left of the crate centre, yaw 0).
    When the crate sits near the left wall that dock is a narrow channel (wall <-> crate),
    so the robot goes in through a lane:
      1. A* to a staging point beside the lane entry (crate = square obstacle).
      2. Slide left to the lane entry, STOP.
      3. Slide straight along the wall (up or down) to the dock's row, STOP.
      4. Hop sideways (+x) the last 1-2 cm into the dock at HOP_SPEED.
    Returns (points, speeds, pauses) or None."""
    pxy = payload["center"]
    dock = (pxy[0] - DOCK_DIST - DOCK_BACKOFF, pxy[1])
    dock_x, dock_y = dock

    # lane x: as far left of the dock as the wall allows (up to LANE_GAP)
    room = dock_x - (ROBOT_RADIUS + LANE_EDGE)
    hop = max(min(LANE_GAP, room), 0.0)
    # robot body (radius) must clear the crate's left face while sliding past it
    need = ROBOT_RADIUS - (DOCK_DIST + DOCK_BACKOFF - PAYLOAD_HALF_X) + 0.005
    if hop < need:
        log("approach: dock x=%.3f leaves no room for a lane (hop %.3f < %.3f)" % (dock_x, hop, need))
        return None
    lane_x = dock_x - hop
    lane_end = (lane_x, dock_y)

    occ = base_occupancy(frame, robot_xy, pxy, 0.22)
    occ_c = occ.copy()
    add_square(occ_c, pxy, PAYLOAD_HALF_X + 0.01)                 # the crate is a SQUARE box
    # Lane obstacles = grey PILLARS only (not station rings, pads or wall shading, which are
    # painted/shaded floor details and must not block the channel). The crate itself and a
    # thin band along the arena edge are ignored; the crate is handled analytically.
    keep = np.zeros_like(occ)
    add_circle(keep, pxy, PAYLOAD_RADIUS + 0.09)
    occ_lane = pillar_mask(frame) & ~keep
    e = int(math.ceil(0.04 / CELL_SIZE))
    occ_lane[:e, :] = False
    occ_lane[-e:, :] = False
    occ_lane[:, :e] = False
    occ_lane[:, -e:] = False
    lane_grid = planning_grid(occ_lane, ROBOT_RADIUS + 0.01, walls=False)
    why = []
    lo_y = ROBOT_RADIUS + 0.02
    hi_y = ARENA_SIZE - lo_y

    best = None
    plan_grids = {}                      # inflation -> (grid, clearance map), same for every entry
    for side in (-1.0, 1.0):
        for L in LANE_ENTRY_DISTS:
            ey = dock_y + side * L
            tag = "%s %.2f" % ("above" if side < 0 else "below", L)
            if not lo_y <= ey <= hi_y:
                why.append("%s: entry outside arena" % tag)
                continue
            entry = (lane_x, ey)
            stage = (lane_x + STAGE_DIST, ey)
            blocked_pts = [n for n, pt in (("entry", entry), ("stage", stage), ("lane end", lane_end))
                           if lane_grid[to_cell(pt)]]
            if blocked_pts:
                why.append("%s: %s blocked" % (tag, "/".join(blocked_pts)))
                continue
            if not line_clear(lane_grid, stage, entry):
                why.append("%s: stage->entry blocked" % tag)
                continue
            if not line_clear(lane_grid, entry, lane_end):
                why.append("%s: lane (entry->end) blocked" % tag)
                continue
            leg = None
            for inflation in APPROACH_INFLATIONS:
                if inflation not in plan_grids:
                    grid_i = planning_grid(occ_c, inflation)
                    plan_grids[inflation] = (grid_i, clearance_map(grid_i))
                blocked, cmap = plan_grids[inflation]
                leg = astar_route(blocked, robot_xy, stage, tol=0.03, clear_map=cmap)
                if leg is not None:
                    break
            if leg is None:
                why.append("%s: no A* route from the start to the staging point" % tag)
                continue
            points = leg + [entry, lane_end, dock]
            length = route_length(points)
            key = (-inflation, length)          # more clearance first, then shorter
            if best is None or key < best[0]:
                best = (key, leg, points, inflation, side, L)
    if best is None:
        for w in why:
            log("approach: lane rejected - " + w)
        try:
            log("approach: " + blocked_debug(
                frame, lane_grid, robot_xy,
                [("dock", dock), ("laneEnd", lane_end), ("crate", pxy)],
                "/tmp/task3a_lane_debug.png"))
        except Exception as exc:
            log("approach: lane debug image failed: %s" % exc)
        return None
    _, leg, points, inflation, side, L = best
    speeds = [0.0] + [PLAN_SPEED] * (len(leg) - 1) + [STAGE_SPEED, LANE_SPEED, HOP_SPEED]
    pauses = [0.0] * len(points)
    pauses[len(leg)] = LANE_PAUSE               # stop at the lane entry
    pauses[len(leg) + 1] = LANE_PAUSE           # stop at the lane end, then hop in
    log("approach: left dock OK, lane x=%.3f from %s, entry %.2f m, clearance %.3f m"
        % (lane_x, "above" if side < 0 else "below", L, inflation))
    return points, speeds, pauses


def plan_approach_diag(frame, robot_xy, payload, angle, log=print):
    """Start circle -> the dock on one triangle diagonal:
      1. A* to a staging point on the diagonal (crate = obstacle).   2. STOP, line up.
      3. Slow move straight in along the diagonal to a pause point.   4. STOP, settle.
      5. The last few centimetres at HOP_SPEED into the dock.
    Returns (points, speeds, pauses) or None."""
    pxy = payload["center"]
    u = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    def at(dist):
        return (pxy[0] + u[0] * dist, pxy[1] + u[1] * dist)
    dock = at(DOCK_DIST)
    near = at(DOCK_DIST + STAGE_NEAR)
    far = at(DOCK_DIST + STAGE_FAR)

    occ = base_occupancy(frame, robot_xy, pxy, 0.22)
    for inflation in APPROACH_INFLATIONS:
        free_ref = planning_grid(occ, inflation)                  # crate NOT an obstacle
        occ_c = occ.copy()
        add_square(occ_c, pxy, PAYLOAD_HALF_X + 0.01)             # the crate (square box)
        blocked = planning_grid(occ_c, inflation)
        # the straight run-in must be free of pillars / walls
        if free_ref[to_cell(far)] or free_ref[to_cell(dock)] or not line_clear(free_ref, far, dock):
            continue
        leg = astar_route(blocked, robot_xy, far, tol=0.03)
        if leg is None:
            continue
        points = leg + [near, dock]
        speeds = [0.0] + [PLAN_SPEED] * (len(leg) - 1) + [STAGE_SPEED, HOP_SPEED]
        pauses = [0.0] * len(points)
        pauses[len(leg) - 1] = LANE_PAUSE           # stop on the staging point
        pauses[len(leg)] = LANE_PAUSE               # stop on the pause point
        log("approach: diagonal %+.0f deg OK, robot clearance %.3f m" % (angle, inflation))
        return points, speeds, pauses
    return None


def plan_approach_one(frame, robot_xy, payload, angle, log=print):
    if abs(abs(angle) - 180.0) < 1e-6:
        return plan_approach_left(frame, robot_xy, payload, angle, log=log)
    return plan_approach_diag(frame, robot_xy, payload, angle, log=log)


def save_carry_debug(frame, robot_xy, payload_xy, off, log=print,
                     name="/tmp/task3a_carry_debug.png"):
    """Picture of why a carry fails: red = cells where the crate centre cannot be (robot + crate
    shape grown by the smallest margin), green = where the crate can reach from where it is."""
    try:
        occ = base_occupancy(frame, robot_xy, payload_xy, 0.25)
        yaw = _yaw_of_off(off)
        grid = carry_grid(occ, CARRY_MARGINS[-1], off, yaw)
        log("carry: " + blocked_debug(
            frame, grid, payload_xy,
            [("crate", payload_xy), ("hexagon", DESTINATION)], name))
    except Exception as exc:
        log("carry: debug image failed: %s" % exc)


def route_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def plan_approach(frame, robot_xy, payload, log=print):
    """Try the dock tiers in order (see DOCK_SIDE). Within a tier, prefer docks whose carry
    can stay at one heading; if none, accept docks whose carry needs turns. Returns
    (plan, angle) or None."""
    for tier in DOCK_TIERS:
        best = None
        turning = []                      # docks that can only be carried with turns
        for angle in tier:
            plan = plan_approach_one(frame, robot_xy, payload, angle, log=log)
            if plan is None:
                log("approach: dock %+.0f deg - no free run-in" % angle)
                continue
            off = dock_offset(angle)
            dock = plan[0][-1]
            crate_at_dock = (dock[0] - off[0], dock[1] - off[1])
            if plan_carry(frame, dock, crate_at_dock, off) is None:
                turning.append((angle, plan, dock, crate_at_dock))
                continue
            length = route_length(plan[0])
            log("approach: dock %+.0f deg OK, length %.2f m" % (angle, length))
            if best is None or length < best[0]:
                best = (length, plan, angle)
        if best is None:
            for angle, plan, dock, crate_at_dock in turning:
                if plan_carry_multi(frame, dock, crate_at_dock, dock_yaw(angle),
                                    log=lambda *_: None) is None:
                    log("approach: dock %+.0f deg - cannot be carried to the hexagon" % angle)
                    if abs(abs(angle) - 180.0) < 1e-6:
                        save_carry_debug(frame, dock, crate_at_dock, dock_offset(angle), log=log)
                    continue
                length = route_length(plan[0])
                log("approach: dock %+.0f deg OK (carry needs turns), length %.2f m" % (angle, length))
                if best is None or length < best[0]:
                    best = (length, plan, angle)
        if best is not None:
            log("approach: using dock %+.0f deg" % best[2])
            return best[1], best[2]
    log("approach: NO dock works (left and diagonals are all blocked or cannot be carried). "
        "If the crate is boxed in by pillars (every gap around it narrower than ~0.25 m) no "
        "route exists for this layout - relaunch the simulation to get a new random layout.")
    return None


def add_rotated_square(occupied, xy, half, yaw):
    """Mark the crate (a SQUARE of half-size `half` m, turned by `yaw`) as an obstacle."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [((xy[0] + dx * c - dy * s) / CELL_SIZE, (xy[1] + dx * s + dy * c) / CELL_SIZE)
           for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))]
    mask = np.zeros(occupied.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(pts)).astype(np.int32)], 1)
    occupied |= mask > 0


def exit_checker(occ):
    """Returns f(off) -> True when R2, standing beside the delivered crate (crate on the hexagon
    centre, robot at `off` from it) can still back away and reach the start circle. Without this
    the carry could end with the robot walled in between the crate and the pillars."""
    cache = {}

    def ok(off):
        key = (round(off[0], 3), round(off[1], 3))
        if key not in cache:
            o = occ.copy()
            add_rotated_square(o, DESTINATION, PAYLOAD_HALF_X + 0.01, _yaw_of_off(off))
            blocked = planning_grid(o, RETURN_INFLATIONS[-1])
            _, labels = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=8)
            goal = nearest_free(blocked, START_POSE[:2])
            d = math.hypot(*off)
            retreat = (DESTINATION[0] + off[0] + off[0] / d * RETREAT,
                       DESTINATION[1] + off[1] + off[1] / d * RETREAT)
            cell = nearest_free(blocked, retreat, max_radius=0.04)
            cache[key] = (goal is not None and cell is not None
                          and labels[cell] == labels[goal])
        return cache[key]
    return ok


def plan_carry(frame, robot_xy, payload_xy, off, need_exit=False):
    """Plan R2's centre while carrying payload_beta. The robot and the crate are ONE fixed
    shape (the robot keeps its heading), so the CRATE's centre is planned as a single
    point on a grid grown by that whole shape, then shifted to the robot's centre.
    The crate's centre must finish at DESTINATION."""
    occ = base_occupancy(frame, robot_xy, payload_xy, 0.25)
    for margin in CARRY_MARGINS:
        blocked = carry_grid(occ, margin, off)
        if blocked[to_cell(payload_xy)] or blocked[to_cell(DESTINATION)]:
            continue
        crate_route = astar_route(blocked, payload_xy, DESTINATION, tol=0.03)
        if crate_route is None:
            continue
        if need_exit and not exit_checker(occ)(off):
            return None                       # no point trying smaller margins: same exit
        route = [(x + off[0], y + off[1]) for x, y in crate_route]
        route[0] = (float(robot_xy[0]), float(robot_xy[1]))
        speeds = [0.0] + [CARRY_SPEED] * (len(route) - 1)
        return route, speeds, [0.0] * len(route)
    return None


CARRY_HEADINGS = 16           # robot may carry the crate at yaw = k * HEADING_STEP
HEADING_STEP = 360.0 / CARRY_HEADINGS   # degrees
ROT_COST = 0.40 * (HEADING_STEP / 45.0)   # search penalty (metres) per turn step while carrying
SWING_STEPS = 2              # the crate's swing is checked at this many angles per turn step
ROT_SETTLE = 0.0              # extra pause after a turn (the follower waits for the turn itself)


def heading_off(k):
    """Robot centre minus crate centre when the robot carries the crate at yaw k * 45 deg
    (the crate is DOCK_DIST straight ahead of the robot)."""
    th = math.radians(HEADING_STEP * k)
    return (-DOCK_DIST * math.cos(th), -DOCK_DIST * math.sin(th))


def disc_grid(occupied, radius):
    """blocked[x, y] for a disc of `radius` centred on (x, y); arena walls included."""
    r = int(math.ceil(radius / CELL_SIZE))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inflated = cv2.dilate(occupied.astype(np.uint8), kern) > 0
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centres = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centres / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T.copy()
    blocked[centres < radius, :] = True
    blocked[centres > ARENA_SIZE - radius, :] = True
    blocked[:, centres < radius] = True
    blocked[:, centres > ARENA_SIZE - radius] = True
    return blocked


def _search_carry(occ, robot_xy, k0, margin, exit_ok=None):
    """Dijkstra/A* over (crate cell, carry heading). Translating moves the crate with the
    robot glued to it at the current heading; turning keeps the ROBOT fixed (the crate swings
    round it). A turn is allowed when the robot's own disc is free and the crate square, at
    every little step of the swing from the old heading to the new one, is free. Only the
    sector the crate really sweeps is checked (not a full circle), so the robot can turn
    even when it stands in the channel beside the wall.
    (A search without an exit check is memoised: same occupancy and start -> same answer.)"""
    okey = _occ_key(occ)
    mkey = None
    if exit_ok is None:
        mkey = ("search", okey, (float(robot_xy[0]), float(robot_xy[1])), k0, margin)
        hit = _SEARCH_CACHE.get(mkey)
        if hit is not _MISS:
            return hit
    result = _search_carry_uncached(occ, okey, robot_xy, k0, margin, exit_ok)
    if mkey is not None:
        _SEARCH_CACHE.put(mkey, result)
    return result


def _search_carry_uncached(occ, okey, robot_xy, k0, margin, exit_ok):
    n = int(round(ARENA_SIZE / PLAN_CELL))
    K = CARRY_HEADINGS
    offs = [heading_off(k) for k in range(K)]
    step_deg = HEADING_STEP
    grids = [carry_grid(occ, margin, offs[k], math.radians(step_deg * k), _okey=okey)
             for k in range(K)]
    rgrid = robot_only_grid(occ, margin, _okey=okey)
    # Byte copies of the grids for fast lookups inside the search loop (index = x * n + y).
    gbytes = [g.tobytes() for g in grids]
    rbytes = rgrid.tobytes()
    swing_bytes = {}

    def swing_grid(sub):                   # sub = heading in units of step_deg / SWING_STEPS
        if sub not in swing_bytes:
            swing_bytes[sub] = crate_only_grid(
                occ, margin, math.radians(step_deg * sub / SWING_STEPS), _okey=okey).tobytes()
        return swing_bytes[sub]

    hi = n - 1
    swing_geo = {}                         # sub -> (DOCK_DIST*cos, DOCK_DIST*sin, grid bytes)

    def swing_info(sub):
        info = swing_geo.get(sub)
        if info is None:
            ang = math.radians(step_deg * sub / SWING_STEPS)
            info = swing_geo[sub] = (DOCK_DIST * math.cos(ang), DOCK_DIST * math.sin(ang), swing_grid(sub))
        return info

    crate0 = (robot_xy[0] - offs[k0][0], robot_xy[1] - offs[k0][1])
    start_cell = to_cell(crate0)
    goal_cell = to_cell(DESTINATION)
    gw = to_world(goal_cell)
    gw0, gw1 = gw
    goal_flat = goal_cell[0] * n + goal_cell[1]

    # State packed as (x*n + y)*K + k: sorts exactly like the ((x, y), k) tuples (same tie-breaking).
    def h_flat(cf):
        x, y = divmod(cf, n)
        return math.hypot(x * PLAN_CELL - gw0, y * PLAN_CELL - gw1)

    start_flat = start_cell[0] * n + start_cell[1]
    if gbytes[k0][start_flat]:
        return None
    start = start_flat * K + k0
    best = {start: 0.0}
    parent = {}
    hcache = {}
    h0 = h_flat(start_flat)
    hcache[start_flat] = h0
    heap = [(h0, 0.0, start)]
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    moves = [(dx, dy, dx * n + dy, c * PLAN_CELL) for dx, dy, c in moves]
    end = None
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        f, g, state = pop(heap)
        if g > best.get(state, 1e9) + 1e-9:
            continue
        cf, k = divmod(state, K)
        if cf == goal_flat and (exit_ok is None or exit_ok(offs[k])):
            end = state
            break
        gr = gbytes[k]
        cx, cy = divmod(cf, n)
        # translate
        for dx, dy, df, cost in moves:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= n or ny < 0 or ny >= n:
                continue
            nf = cf + df
            if gr[nf]:
                continue
            if dx and dy and (gr[cf + dx * n] or gr[cf + dy]):
                continue
            ng = g + cost
            ns = nf * K + k
            if ng < best.get(ns, 1e9) - 1e-9:
                best[ns] = ng
                parent[ns] = state
                h = hcache.get(nf)
                if h is None:
                    h = hcache[nf] = h_flat(nf)
                push(heap, (ng + h, ng, ns))
        # turn by +-HEADING_STEP about the robot
        rx = (cx + 0.5) * PLAN_CELL + offs[k][0]
        ry = (cy + 0.5) * PLAN_CELL + offs[k][1]
        robot_free = None                  # robot disc check, same for both turn directions
        for dk in (1, -1):
            k2 = (k + dk) % K
            ix = int((rx - offs[k2][0]) / PLAN_CELL)
            iy = int((ry - offs[k2][1]) / PLAN_CELL)
            ix = 0 if ix < 0 else (hi if ix > hi else ix)
            iy = 0 if iy < 0 else (hi if iy > hi else iy)
            c2 = ix * n + iy
            if gbytes[k2][c2]:
                continue
            # turn_ok: the robot's own disc, then the crate square at the in-between swing angles
            if robot_free is None:
                jx = int(rx / PLAN_CELL)
                jy = int(ry / PLAN_CELL)
                jx = 0 if jx < 0 else (hi if jx > hi else jx)
                jy = 0 if jy < 0 else (hi if jy > hi else jy)
                robot_free = not rbytes[jx * n + jy]
            if not robot_free:
                continue
            blocked_swing = False
            for j in range(1, SWING_STEPS):
                ox, oy, sb = swing_info(k * SWING_STEPS + dk * j)
                sx = int((rx + ox) / PLAN_CELL)
                sy = int((ry + oy) / PLAN_CELL)
                sx = 0 if sx < 0 else (hi if sx > hi else sx)
                sy = 0 if sy < 0 else (hi if sy > hi else sy)
                if sb[sx * n + sy]:
                    blocked_swing = True
                    break
            if blocked_swing:
                continue
            ng = g + ROT_COST
            ns = c2 * K + k2
            if ng < best.get(ns, 1e9) - 1e-9:
                best[ns] = ng
                parent[ns] = state
                h = hcache.get(c2)
                if h is None:
                    h = hcache[c2] = h_flat(c2)
                push(heap, (ng + h, ng, ns))
    if end is None:
        return None

    flat_states = [end]
    while flat_states[-1] in parent:
        flat_states.append(parent[flat_states[-1]])
    flat_states.reverse()
    states = []
    for st in flat_states:
        cf, k = divmod(st, K)
        states.append((divmod(cf, n), k))
    return states, grids, offs


def plan_carry_multi(frame, robot_xy, payload_xy, yaw0, log=print, need_exit=False):
    """Carry planner that may turn the robot (with the crate) while it goes round obstacles.
    Returns ((points, speeds, pauses, yaws), final_off, final_yaw) or None. A turn is a repeated
    point with a different yaw."""
    k0 = int(round(math.degrees(yaw0) / HEADING_STEP)) % CARRY_HEADINGS
    occ = base_occupancy(frame, robot_xy, payload_xy, 0.25)
    exit_ok = exit_checker(occ) if need_exit else None
    for margin in CARRY_MARGINS:
        found = _search_carry(occ, robot_xy, k0, margin, exit_ok)
        if found is None:
            continue
        states, grids, offs = found
        grid_lists = {}                      # heading -> list-of-lists copy of its grid
        n_cells = int(round(ARENA_SIZE / PLAN_CELL))

        # split into runs of equal heading
        runs = []
        for cell, k in states:
            if runs and runs[-1][0] == k:
                runs[-1][1].append(cell)
            else:
                runs.append((k, [cell]))

        points, yaws, speeds = [], [], []
        for ri, (k, cells) in enumerate(runs):
            world = [to_world(c) for c in cells]
            if k not in grid_lists:
                grid_lists[k] = grids[k].tolist()
            # line-of-sight shortcut inside the run
            keep = [world[0]]
            i = 0
            while i < len(world) - 1:
                j = len(world) - 1
                while j > i + 1 and not _line_clear_list(grid_lists[k], n_cells, world[i], world[j]):
                    j -= 1
                keep.append(world[j])
                i = j
            robot_pts = [(c[0] + offs[k][0], c[1] + offs[k][1]) for c in keep]
            yaw = wrap_angle(math.radians(HEADING_STEP * k))
            if ri == 0:
                robot_pts[0] = (float(robot_xy[0]), float(robot_xy[1]))
            else:
                robot_pts[0] = points[-1]            # turn on the spot: same xy, new yaw
            for q in robot_pts:
                points.append((float(q[0]), float(q[1])))
                yaws.append(yaw)
                speeds.append(CARRY_SPEED)
            speeds[len(speeds) - len(robot_pts)] = 0.0 if ri == 0 else CARRY_SPEED
        k_end = runs[-1][0]
        points[-1] = (DESTINATION[0] + offs[k_end][0], DESTINATION[1] + offs[k_end][1])
        turns = len(runs) - 1
        log("carry: found route with %d turn(s), margin %.3f" % (turns, margin))
        return ((points, speeds, [0.0] * len(points), yaws), offs[k_end],
                wrap_angle(math.radians(HEADING_STEP * k_end)))
    return None


def plan_carry_any(frame, robot_xy, payload_xy, off, yaw, log=print):
    """Best carry first: one that ends with R2 able to drive back out (see exit_checker) -
    straight at the docking heading when that works (proven path), otherwise one that may
    turn. If no such carry exists, a carry that only delivers the crate is still returned.
    Returns ((points, speeds, pauses, yaws), final_off, final_yaw)."""
    for need_exit in (True, False):
        single = plan_carry(frame, robot_xy, payload_xy, off, need_exit=need_exit)
        if single is not None:
            pts, spd, pau = single
            if not need_exit:
                log("carry: WARNING - after delivering the crate R2 may be boxed in (no exit found)")
            return (pts, spd, pau, [yaw] * len(pts)), off, yaw
        multi = plan_carry_multi(frame, robot_xy, payload_xy, yaw, log=log, need_exit=need_exit)
        if multi is not None:
            if not need_exit:
                log("carry: WARNING - after delivering the crate R2 may be boxed in (no exit found)")
            return multi
    return None


def plan_return(frame, robot_xy, off):
    """Back to the start circle. The crate now sits on the hexagon centre (an obstacle);
    the robot first backs straight away from it, then plans from there. The robot alone is
    narrower than robot + crate, so if the roomy plan fails the robot may squeeze closer to the
    pillars (the carry may already have gone through such a gap)."""
    d = math.hypot(*off)
    retreat = (robot_xy[0] + off[0] / d * RETREAT, robot_xy[1] + off[1] / d * RETREAT)
    occ = base_occupancy(frame, retreat)
    clear_circle(occ, robot_xy, ROBOT_RADIUS + SAFETY_MARGIN + CELL_SIZE)
    # the start circle is empty by design; this also lets an OLD camera frame (taken while R2
    # still stood there) be used to plan the return in advance
    clear_circle(occ, START_POSE[:2], ROBOT_RADIUS + SAFETY_MARGIN + CELL_SIZE)
    add_rotated_square(occ, DESTINATION, PAYLOAD_HALF_X + 0.01, _yaw_of_off(off))
    leg = None
    for inflation in RETURN_INFLATIONS:
        blocked = planning_grid(occ, inflation)
        leg = astar_route(blocked, retreat, START_POSE[:2])
        if leg is not None:
            break
    if leg is None:
        return None
    route = [(float(robot_xy[0]), float(robot_xy[1]))] + leg
    speeds = [0.0, 0.16] + [PLAN_SPEED] * (len(route) - 2)     # back off the crate at 0.12 m/s
    return route, speeds, [0.0] * len(route)


def save_route_debug(frame, route, name, marks=()):
    """Camera picture with the route drawn on it (red line, blue waypoints)."""
    img = crop_arena(frame).copy()
    ppm = ARENA_PIXELS / ARENA_SIZE
    pts = [(int(x * ppm), int(y * ppm)) for x, y in route]
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, (0, 0, 255), 2)
    for p in pts:
        cv2.circle(img, p, 4, (255, 0, 0), -1)
    for label, xy in marks:
        c = (int(xy[0] * ppm), int(xy[1] * ppm))
        cv2.circle(img, c, 6, (0, 200, 0), -1)
        cv2.putText(img, label, (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imwrite(name, img)


# -------------------------------- ROS node -----------------------------------

class PathPlanner(Node):
    def __init__(self):
        super().__init__("task_3a_path_planner")

        self.robot_xy = None
        self.robot_yaw = None
        self.state = "WAITING_FOR_ODOM"
        self.payload = None
        self.last_status = None
        self.pre_carry = None      # (planned dock xy, (plan, end_off, end_yaw))
        self.pre_return = None     # (planned robot end xy, plan)
        self.angle = None          # chosen dock diagonal
        self.off = None            # robot centre relative to crate centre
        self.yaw = None            # heading that points the arrow at the crate

        self.path_pub = self.create_publisher(
            Path, f"/{ROBOT}/plan", PATH_QOS
        )
        self.phase_pub = self.create_publisher(
            String, f"/{ROBOT}/task3a_phase", PATH_QOS
        )
        self.odom_sub = self.create_subscription(
            Odometry, f"/{ROBOT}/odom", self.odom_callback, 10
        )
        self.status_sub = self.create_subscription(
            String, f"/{ROBOT}/task3a_status", self.status_callback, 10
        )

        self.timer = self.create_timer(0.10, self.tick)
        self.get_logger().info(
            "Task 3A planner ready: detect -> approach -> carry -> return"
        )

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.robot_xy = (float(p.x), float(p.y))
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.robot_yaw = math.atan2(siny, cosy)

    def status_callback(self, msg):
        status = msg.data.strip().upper()
        self.last_status = status
        self.get_logger().info(f"Follower status: {status}")

        if status == "ATTACHED" and self.state == "WAIT_ATTACH":
            self.state = "PLAN_CARRY"
        elif status == "DETACHED" and self.state == "WAIT_DETACH":
            self.state = "PLAN_RETURN"
        elif status == "DONE" and self.state == "WAIT_RETURN":
            self.state = "DONE"
            self.get_logger().info("Task 3A complete: payload delivered; R2 returned")
        elif status in ("ATTACH_FAILED", "DETACH_FAILED", "FOLLOWER_ERROR"):
            self.state = "ERROR"
            self.get_logger().error(
                f"Follower reported {status}; planner will not advance"
            )

    @staticmethod
    def _yaw_quaternion(yaw):
        return math.sin(yaw / 2.0), math.cos(yaw / 2.0)

    def publish_route(self, plan, phase, hold_yaw, final_yaw):
        """plan = (points, speeds, pauses). speeds[i] is the speed used to reach points[i]
        from points[i-1]; pauses[i] is how long to stand still on points[i] (a repeated point
        with a later time, which the follower treats as a stop). The robot holds `hold_yaw`
        all the way and turns to `final_yaw` only on the last pose."""
        if not plan or not plan[0]:
            self.get_logger().error(f"{phase}: empty route; not publishing")
            return False
        points, speeds, pauses = plan[0], plan[1], plan[2]
        yaw_list = plan[3] if len(plan) > 3 else None

        timed = []                      # (t, x, y, yaw)
        t = 0.0
        for i, point in enumerate(points):
            yaw_i = yaw_list[i] if yaw_list else (final_yaw if i == len(points) - 1 else hold_yaw)
            if i > 0:
                t += math.dist(points[i - 1], point) / max(speeds[i], 1e-3)
            timed.append((t, point[0], point[1], yaw_i))
            if pauses[i] > 0.0:
                t += pauses[i]
                timed.append((t, point[0], point[1], yaw_i))

        path = Path()
        path.header.frame_id = "odom"
        start_time = self.get_clock().now() + Duration(seconds=START_DELAY)
        path.header.stamp = start_time.to_msg()

        for i, (tt, x, y, yaw) in enumerate(timed):
            pose = PoseStamped()
            pose.header.frame_id = "odom"
            pose.header.stamp = (
                start_time + Duration(seconds=float(tt))
            ).to_msg()
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = 0.0
            qz, qw = self._yaw_quaternion(yaw)
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            path.poses.append(pose)

        # Publish phase first so the follower knows what to do when it reaches
        # the endpoint of the path that follows.
        phase_msg = String()
        phase_msg.data = phase
        self.phase_pub.publish(phase_msg)
        self.path_pub.publish(path)

        length = sum(
            math.dist(a, b) for a, b in zip(points, points[1:])
        )
        turns = sum(1 for a, b in zip(timed, timed[1:])
                    if math.hypot(a[1] - b[1], a[2] - b[2]) < 1e-4
                    and abs(wrap_angle(a[3] - b[3])) > 0.05)
        self.get_logger().info(
            f"{phase}: published /{ROBOT}/plan with {len(path.poses)} poses, {turns} turn(s), "
            f"path length={length:.2f} m, duration={timed[-1][0]:.1f} s"
        )
        return True

    def precompute_next_plans(self, frame, approach_plan):
        """While R2 drives to the dock (several seconds) plan the carry and the return too, from
        the same camera frame, so they can be published the instant ATTACHED / DETACHED arrive.
        Anything that goes wrong here just falls back to planning live later."""
        self.pre_carry = None
        self.pre_return = None
        try:
            dock = approach_plan[0][-1]
            crate = (dock[0] - self.off[0], dock[1] - self.off[1])
            found = plan_carry_any(frame, dock, crate, self.off, self.yaw, log=lambda *a: None)
            if found is None:
                return
            self.pre_carry = (dock, found)
            save_route_debug(frame, found[0][0], "/tmp/task3a_route_carry.png",
                             [("hexagon", DESTINATION)])
            end_xy = found[0][0][-1]
            ret = plan_return(frame, end_xy, found[1])
            if ret is not None:
                self.pre_return = (end_xy, ret)
                save_route_debug(frame, ret[0], "/tmp/task3a_route_return.png",
                                 [("start", START_POSE[:2])])
            self.get_logger().info("Carry%s plan ready in advance"
                                   % (" and return" if ret is not None else ""))
        except Exception as exc:
            self.pre_carry = None
            self.pre_return = None
            self.get_logger().warning(f"Pre-planning skipped ({exc}); will plan live")

    def tick(self):
        if self.robot_xy is None:
            return

        try:
            if self.state == "WAITING_FOR_ODOM":
                self.state = "PLAN_APPROACH"

            if self.state == "PLAN_APPROACH":
                frame = read_frame()
                self.payload = find_payload(frame)
                if self.payload is None:
                    self.get_logger().warning(
                        "find_payload(): no unique teal hexagon detected; "
                        "waiting for next camera frame"
                    )
                    return

                self.get_logger().info(
                    "find_payload() -> pixel=%s, /odom=(%.3f, %.3f), "
                    "angle=%.1f deg, area=%.0f"
                    % (
                        self.payload["center_px"],
                        self.payload["center"][0],
                        self.payload["center"][1],
                        math.degrees(self.payload["angle"]),
                        self.payload["area"]
                    )
                )

                result = plan_approach(frame, self.robot_xy, self.payload,
                                       log=self.get_logger().info)
                plan = None
                if result is not None:
                    plan, self.angle = result
                    self.off = dock_offset(self.angle)
                    self.yaw = dock_yaw(self.angle)
                if plan is None:
                    self.get_logger().error(
                        "No collision-free route to the detected payload. "
                        "Check /tmp/task3a_payload_detection.png and occupancy."
                    )
                    return
                pxy = self.payload["center"]
                save_route_debug(
                    frame, plan[0], "/tmp/task3a_route_approach.png",
                    [("crate", pxy), ("dock", plan[0][-1])]
                )

                if self.publish_route(plan, "APPROACH", self.yaw, self.yaw):
                    self.state = "WAIT_ATTACH"
                    self.precompute_next_plans(frame, plan)

            elif self.state == "PLAN_CARRY":
                pre = self.pre_carry
                if pre is not None and math.dist(self.robot_xy, pre[0]) < 0.04:
                    # planned while the robot was still driving to the dock: publish at once
                    self.pre_carry = None
                    plan, end_off, end_yaw = pre[1]
                    if self.publish_route(plan, "CARRY", self.yaw, end_yaw):
                        self.off = end_off
                        self.yaw = end_yaw
                        self.state = "WAIT_DETACH"
                    return
                frame = read_frame()

                # Once welded, the top face may be partly hidden. Odometry and
                # the known docking offset provide the expected payload centre.
                expected_payload = (
                    self.robot_xy[0] - self.off[0],
                    self.robot_xy[1] - self.off[1]
                )
                detected = find_payload(frame)
                if detected is not None and math.dist(
                    detected["center"], expected_payload
                ) <= 0.30:
                    self.payload = detected
                else:
                    self.payload = dict(self.payload)
                    self.payload["center"] = expected_payload

                # The follower holds the heading, so the crate is exactly one dock
                # offset ahead of the robot: trust odometry for the start of the carry.
                found = plan_carry_any(frame, self.robot_xy, expected_payload,
                                       self.off, self.yaw, log=self.get_logger().info)
                if found is None:
                    self.get_logger().error(
                        "No collision-free carrying route to the central hexagon"
                    )
                    save_carry_debug(frame, self.robot_xy, expected_payload, self.off,
                                     log=self.get_logger().info)
                    return
                plan, end_off, end_yaw = found
                save_route_debug(frame, plan[0], "/tmp/task3a_route_carry.png",
                                 [("hexagon", DESTINATION)])

                if self.publish_route(plan, "CARRY", self.yaw, end_yaw):
                    self.off = end_off          # the return starts from the carry's final heading
                    self.yaw = end_yaw
                    self.state = "WAIT_DETACH"

            elif self.state == "PLAN_RETURN":
                pre = self.pre_return
                if pre is not None and math.dist(self.robot_xy, pre[0]) < 0.05:
                    self.pre_return = None
                    if self.publish_route(pre[1], "RETURN", self.yaw, START_POSE[2]):
                        self.state = "WAIT_RETURN"
                    return
                frame = read_frame()
                plan = plan_return(frame, self.robot_xy, self.off)
                if plan is None:
                    self.get_logger().error(
                        "No collision-free return route to R2's start circle"
                    )
                    return
                save_route_debug(frame, plan[0], "/tmp/task3a_route_return.png",
                                 [("start", START_POSE[:2])])

                if self.publish_route(plan, "RETURN", self.yaw, START_POSE[2]):
                    self.state = "WAIT_RETURN"

            elif self.state in ("WAIT_ATTACH", "WAIT_DETACH",
                                "WAIT_RETURN", "DONE", "ERROR"):
                return

        except Exception as exc:
            self.get_logger().error(f"Planner tick failed: {exc}")


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()