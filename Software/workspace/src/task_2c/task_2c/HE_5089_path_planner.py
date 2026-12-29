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
*  This script is to implement Task 2C of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          5089
# Author List:      Gauri banka
# Filename:         path_planner.py
# Functions:        _distance_map, _space_time_astar, _reserve, _cell_path_to_plan, _plan_joint, _dump_debug
# Global variables: HORIZON


############################ WHAT YOU HAVE TO DO ##############################
#
#  r1, r2 and r3 must each reach their goal without touching an obstacle or
#  each other. A wall with ONE gap crosses the arena and the goals cross
#  sides, so the robots must take the gap one at a time. This node plans all
#  three ONCE and publishes each on /rN/plan; path_follower.py drives them.
#
#    camera frame --frame_to_occupancy()--> grid       (given)
#                 --remove_drivable()-----> grid       (from Task 2B)
#                 --planning_grid()-------> blocked    (given)
#                 --plan_all()------------> plans      (YOURS)
#                 --to_path_msg()---------> /rN/plan   (from Task 2B)
#
#  A plan is [(t, x, y), ...]: be at (x, y) t seconds after setting off. All
#  three share one start time, so the TIMES are what keep the robots apart.
#
#  Frame (/rN/odom): origin at the arena's TOP-LEFT corner, x right, y DOWN.
#
#  Run:  ros2 launch hb_description task2c.launch.py
#        ros2 run task_2c path_planner
#        ros2 run task_2c path_follower
#
###############################################################################

import math

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path

################# ADD EXTRA IMPORTS / GLOBALS HERE ############
import heapq
from collections import deque

HORIZON = 600                        # time steps planned ahead (600 * 0.1667 s = 100 s)


def _distance_map(blocked, goal):
    """Steps from every free cell to `goal` (4-connected, static obstacles only).
    -1 = cannot reach the goal. Used as the A* heuristic."""
    n = blocked.shape[0]
    dist = np.full(blocked.shape, -1, dtype=int)
    dist[goal] = 0
    queue = deque([goal])
    while queue:
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and not blocked[a, b] and dist[a, b] < 0:
                dist[a, b] = dist[i, j] + 1
                queue.append((a, b))
    return dist


def _space_time_astar(blocked, start, goal, reserved):
    """A* over (cell, time step). A robot may move to a 4-neighbour OR wait, each
    taking one step. `reserved[t, i, j]` cells are off limits at step t. The goal
    counts only once nothing reserved will ever touch it again (so a robot never
    parks where another one still has to pass). Returns [cell at t=0, t=1, ...]."""
    n = blocked.shape[0]
    h = _distance_map(blocked, goal)
    if h[start] < 0 or reserved[0, start[0], start[1]]:
        return None
    booked = np.flatnonzero(reserved[:, goal[0], goal[1]])
    free_from = int(booked[-1]) + 1 if booked.size else 0

    parent = {(start[0], start[1], 0): None}
    heap = [(int(h[start]), 0, start[0], start[1])]            # f, t, i, j
    while heap:
        _, t, i, j = heapq.heappop(heap)
        if (i, j) == goal and t >= free_from:
            cells, key = [], (i, j, t)
            while key is not None:
                cells.append(key[:2])
                key = parent[key]
            return cells[::-1]
        if t >= HORIZON:
            continue
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):   # wait, or move
            a, b = i + di, j + dj
            if not (0 <= a < n and 0 <= b < n) or blocked[a, b] or h[a, b] < 0:
                continue
            if reserved[t + 1, a, b] or (a, b, t + 1) in parent:
                continue
            parent[(a, b, t + 1)] = (i, j, t)
            heapq.heappush(heap, (t + 1 + int(h[a, b]), t + 1, a, b))
    return None


def _reserve(reserved, offsets, cell, t0, t1):
    """Reserve every cell within ROBOT_CLEARANCE of `cell` for steps t0..t1."""
    n = reserved.shape[1]
    idx = offsets + np.array(cell)
    idx = idx[(idx[:, 0] >= 0) & (idx[:, 0] < n) & (idx[:, 1] >= 0) & (idx[:, 1] < n)]
    reserved[t0:t1 + 1, idx[:, 0], idx[:, 1]] = True


def _cell_path_to_plan(cells, start_xy, goal_xy):
    """[cell per step] -> [(t, x, y), ...]: exact start first, exact goal last."""
    dt = PLAN_CELL / PLAN_SPEED
    plan = [(0.0, start_xy[0], start_xy[1])]
    for k, c in enumerate(cells[1:], 1):
        plan.append((k * dt, *to_world(c)))
    d = math.dist(plan[-1][1:], goal_xy)
    if d > 1e-9:
        plan.append((plan[-1][0] + d / PLAN_SPEED, goal_xy[0], goal_xy[1]))
    else:
        plan[-1] = (plan[-1][0], goal_xy[0], goal_xy[1])
    return plan


def _plan_joint(blocked, starts, clearance):
    """Prioritised planning for all robots with the given clearance; None if it fails."""
    n = blocked.shape[0]
    r = int(math.ceil(clearance / PLAN_CELL))
    offsets = np.array([(di, dj) for di in range(-r, r + 1) for dj in range(-r, r + 1)
                        if math.hypot(di, dj) * PLAN_CELL <= clearance])
    # reserved[t, i, j]: cell (i, j) is taken at time step t. The clearance is
    # several cells wide, so two robots can never swap cells head-on either.
    reserved = np.zeros((HORIZON + 1, n, n), dtype=bool)
    plans = {}
    for robot in ROBOTS:
        s = nearest_free(blocked, starts[robot])
        g = nearest_free(blocked, GOALS[robot])
        if s is None or g is None:
            return None
        cells = _space_time_astar(blocked, s, g, reserved)
        if cells is None:
            return None
        for t, c in enumerate(cells):
            _reserve(reserved, offsets, c, t, t)
        _reserve(reserved, offsets, cells[-1], len(cells) - 1, HORIZON)   # parked on the goal
        plans[robot] = _cell_path_to_plan(cells, starts[robot], GOALS[robot])
    return plans


def _dump_debug(blocked, starts):
    """Planning failed: save the planning grid and print what each robot can reach."""
    try:
        img = np.where(blocked.T, 0, 255).astype(np.uint8)       # x right, y down; black = blocked
        cv2.imwrite("/tmp/blocked.png", cv2.resize(img, (488, 488), interpolation=cv2.INTER_NEAREST))
    except Exception:
        pass
    for robot in ROBOTS:
        s = nearest_free(blocked, starts[robot])
        g = nearest_free(blocked, GOALS[robot])
        if s is None or g is None:
            print("[planner debug] %s: start or goal has no free cell nearby" % robot, flush=True)
            continue
        ok = _distance_map(blocked, g)[s] >= 0
        print("[planner debug] %s: start cell %s, goal cell %s -> %s" % (
            robot, s, g, "reachable on its own" if ok else
            "NOT reachable (the gap or the way is blocked in the grid)"), flush=True)
    print("[planner debug] images: /tmp/occupancy.png and /tmp/blocked.png (black = obstacle)", flush=True)

###############################################################


# ----------------------------------------------------- arena (given, do not edit)
ROBOTS = ("r1", "r2", "r3")          # also the planning order
START_CIRCLES = [(0.8969, 2.2616), (1.2192, 2.2616), (1.5415, 2.2616)]
GOALS = {"r1": (1.9992, 0.7992),     # the goals cross sides
         "r2": (1.2192, 0.5392),
         "r3": (0.4392, 0.7992)}
ARENA_SIZE = 2.4384                  # m
ROBOT_RADIUS = 0.084                 # m
SAFETY_MARGIN = 0.030                # m, kept clear on top of the robot radius

# ----------------------------------------------------- camera (given)
CAMERA_URL = "http://127.0.0.1:8080/stream"
ARENA_LEFT, ARENA_TOP, ARENA_PIXELS = 304, 24, 671       # floor square in the image
GRID_CELLS = 244                     # occupancy grid is GRID_CELLS x GRID_CELLS
CELL_SIZE = ARENA_SIZE / GRID_CELLS  # m, about 1 cm
SAND_LOW, SAND_HIGH = (10, 40, 170), (30, 120, 255)      # sand colour, HSV

# ----------------------------------------------------- planning (tunable)
PLAN_CELL = 0.04                     # m, planning grid cell
PLAN_SPEED = 0.24                    # m/s, the speed the paths are timed at
ROBOT_CLEARANCE = 0.26               # m, keep two robots' plans this far apart
START_DELAY = 2.0                    # s, from publishing to setting off

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


######################### OCCUPANCY GRID ######################

def read_frame(url=CAMERA_URL):
    """Given. One BGR frame from the overhead camera."""
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("no frame from %s -- is task2c.launch.py running?" % url)
    return frame


def crop_arena(frame):
    """Given. The arena floor only, ARENA_PIXELS square."""
    return frame[ARENA_TOP:ARENA_TOP + ARENA_PIXELS, ARENA_LEFT:ARENA_LEFT + ARENA_PIXELS]


def frame_to_occupancy(frame):
    """Given. Frame -> grid[row, col] = grid[y, x], True = obstacle.
    Only sand is free. To view: cv2.imshow("g", np.where(grid, 0, 255).astype(np.uint8))"""
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    obstacles = cv2.bitwise_not(cv2.inRange(hsv, SAND_LOW, SAND_HIGH))
    # drop specks and thin painted lines, then fill the holes inside each obstacle
    obstacles = cv2.morphologyEx(obstacles, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(obstacles, contours, -1, 255, cv2.FILLED)
    # one pixel per cell; a cell is an obstacle if any part of it is
    small = cv2.resize(obstacles, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)
    return small > 0


def clear_circle(occupied, xy, radius):
    """Given. Free every cell within `radius` m of point xy (in place)."""
    rows, cols = np.indices(occupied.shape)
    x, y = (cols + 0.5) * CELL_SIZE, (rows + 0.5) * CELL_SIZE
    occupied[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius ** 2] = False


def remove_drivable(frame, occupied, robots, goals):
    """Free what a robot may drive over; return the grid.

    frame_to_occupancy() marks everything that is not sand as an obstacle --
    including the painted floor, the robots and the goal dots, which leaves
    NO path. Keep the wall and pillars (and each pad's payload)."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO: from Task 2B. Check it here: the gap, every start and every goal
    # must come out free.
    # The robots, the painted start circles and the goal dots are not sand, so
    # they were marked as obstacles. Free a disc around each (the goal disc must
    # exceed the painted goal pad plus the robot padding); the wall and the
    # pillars are far from all of them and stay.
    for xy in list(robots) + list(START_CIRCLES):
        clear_circle(occupied, xy, 0.12)
    for xy in goals:
        clear_circle(occupied, xy, 0.16)
    # centre hexagon is a platform robots may drive on
    c = ARENA_SIZE / 2
    R = 0.45
    pts = np.array([[(c + R * math.cos(math.radians(a))) / CELL_SIZE,
                     (c + R * math.sin(math.radians(a))) / CELL_SIZE]
                    for a in range(0, 360, 60)], dtype=np.int32)
    hexmask = np.zeros(occupied.shape, np.uint8)
    cv2.fillPoly(hexmask, [pts], 255)

    # grey rocks on the hexagon edge must stay obstacles
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    grey = cv2.inRange(hsv, (0, 0, 0), (180, 60, 170))
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    grey = cv2.resize(grey, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA) > 0

    occupied[(hexmask > 0) & ~grey] = False
    try:
        cv2.imwrite("/tmp/occupancy.png", np.where(occupied, 0, 255).astype(np.uint8))
    except Exception:
        pass
    return occupied
    ##################################################


######################### PLANNING GRID #######################

def planning_grid(occupied):
    """Given. Grid -> blocked[i, j] = blocked[x, y] (NOTE: x first) of PLAN_CELL
    cells. Obstacles grow by ROBOT_RADIUS + SAFETY_MARGIN, so plan the robot's
    centre as a point. The arena's edge is a wall."""
    pad = ROBOT_RADIUS + SAFETY_MARGIN
    k = int(math.ceil(pad / CELL_SIZE))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    inflated = cv2.dilate(occupied.astype(np.uint8), disc) > 0

    # a planning cell is blocked if the robot's centre, standing on the cell's
    # centre, would be too close to an obstacle
    n = int(round(ARENA_SIZE / PLAN_CELL))
    centre = (np.arange(n) + 0.5) * PLAN_CELL
    fine = np.minimum((centre / CELL_SIZE).astype(int), GRID_CELLS - 1)
    blocked = inflated[np.ix_(fine, fine)].T        # [row=y, col=x] -> [i=x, j=y]
    near_wall = (centre < pad) | (centre > ARENA_SIZE - pad)
    blocked[near_wall, :] = True
    blocked[:, near_wall] = True
    return blocked


def to_cell(p):
    """Given. Point (x, y) in m -> planning cell (i, j)."""
    n = int(round(ARENA_SIZE / PLAN_CELL))
    return (min(max(int(p[0] / PLAN_CELL), 0), n - 1), min(max(int(p[1] / PLAN_CELL), 0), n - 1))


def to_world(c):
    """Given. Planning cell (i, j) -> its centre (x, y) in m."""
    return ((c[0] + 0.5) * PLAN_CELL, (c[1] + 0.5) * PLAN_CELL)


def nearest_free(blocked, p, max_r=0.30):
    """Given. The free cell closest to point p, or None within max_r m."""
    c = to_cell(p)
    if not blocked[c]:
        return c
    free = [(i, j) for i in range(blocked.shape[0]) for j in range(blocked.shape[1])
            if not blocked[i, j] and abs(i - c[0]) * PLAN_CELL <= max_r
            and abs(j - c[1]) * PLAN_CELL <= max_r]
    return min(free, key=lambda q: math.dist(to_world(q), p)) if free else None


def plan_all(blocked, starts):
    """starts {robot: (x, y)} -> {robot: [(t, x, y), ...]}, every robot from
    (0.0, *starts[robot]) to exactly GOALS[robot], with no collisions; or None."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO (prioritised planning is a good start):
    #   1. search over (cell, time step); a robot may move OR wait. One step
    #      takes PLAN_CELL / PLAN_SPEED seconds
    #   2. plan robots in ROBOTS order. After each, reserve the cells within
    #      ROBOT_CLEARANCE of it at every step; later robots avoid them
    #   3. no head-on swaps, and a robot parked on its goal stays reserved
    for clearance in (ROBOT_CLEARANCE, 0.21, 0.19):    # shrink the clearance only if needed
        plans = _plan_joint(blocked, starts, clearance)
        if plans is not None:
            return plans
    _dump_debug(blocked, starts)
    return None
    ##################################################


######################### NODE ################################

class PathPlanner(Node):
    """Given, except to_path_msg(). Waits for every /rN/odom, plans once, and
    publishes each path on /rN/plan (latched) with one shared start time."""

    def __init__(self):
        super().__init__("task_2c_path_planner")
        self.pose, self.pubs = {}, {}
        for r in ROBOTS:
            self.create_subscription(Odometry, f"/{r}/odom", self._odom_cb(r), 10)
            self.pubs[r] = self.create_publisher(Path, f"/{r}/plan", LATCHED)
        self.planned = False
        self.create_timer(0.2, self.tick)
        self.get_logger().info("task 2C planner: goals %s" % GOALS)

    def _odom_cb(self, robot):
        def cb(msg):
            p = msg.pose.pose.position
            self.pose[robot] = (p.x, p.y)
        return cb

    def to_path_msg(self, plan, start):
        """[(t, x, y), ...] and start (rclpy Time) -> nav_msgs/Path."""
        ##############  ADD YOUR CODE HERE  ##############
        # TODO: from Task 2B
        msg = Path()
        msg.header.stamp = start.to_msg()
        msg.header.frame_id = "odom"
        for t, x, y in plan:
            ps = PoseStamped()
            ps.header.stamp = (start + Duration(seconds=float(t))).to_msg()
            ps.header.frame_id = msg.header.frame_id
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        return msg
        ##################################################

    def tick(self):
        if self.planned or len(self.pose) < len(ROBOTS):
            return                              # wait for every robot's odom
        self.planned = True

        frame = read_frame()
        occupied = remove_drivable(frame, frame_to_occupancy(frame),
                                   robots=list(self.pose.values()), goals=list(GOALS.values()))
        blocked = planning_grid(occupied)
        self.get_logger().info("occupancy grid: %.1f%% obstacle; planning grid %d x %d"
                               % (100.0 * occupied.mean(), *blocked.shape))

        plans = plan_all(blocked, self.pose)
        if plans is None:
            self.get_logger().error("no conflict-free joint plan. Starts and goals, as the planner saw them:")
            for r in ROBOTS:
                self.get_logger().error("  %s start %s %s -> goal %s %s" % (
                    r, self.pose[r], "BLOCKED" if blocked[to_cell(self.pose[r])] else "free",
                    GOALS[r], "BLOCKED" if blocked[to_cell(GOALS[r])] else "free"))
            return

        start = self.get_clock().now() + Duration(seconds=START_DELAY)   # shared by all three
        for r in ROBOTS:
            self.pubs[r].publish(self.to_path_msg(plans[r], start))
            length = sum(math.dist(a[1:], b[1:]) for a, b in zip(plans[r], plans[r][1:]))
            self.get_logger().info("%s: published /%s/plan, %d poses, %.2f m, arrives at t=%.1f s"
                                   % (r, r, len(plans[r]), length, plans[r][-1][0]))


def main():
    rclpy.init()
    node = PathPlanner()
    try:
        rclpy.spin(node)                        # keeps the latched paths available
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
