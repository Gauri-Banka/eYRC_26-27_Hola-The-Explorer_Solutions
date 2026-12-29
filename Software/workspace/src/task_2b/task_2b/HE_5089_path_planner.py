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
*  This script is to implement Task 2B of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          [ 5089 ]
# Author List:      [ Gauri Banka,Haripriya ]
# Filename:         path_planner.py
# Functions:        pillar_mask, clearance_map, narrow_penalty, astar, line_clear, simplify
# Global variables: PILLAR_S_MAX, PILLAR_V_MIN, PILLAR_V_MAX, EXTRA_PAD, CLEAR_WANT, CLEAR_COST


############################ WHAT YOU HAVE TO DO ##############################
#
#  r2 must visit the three GOALS in order without touching an obstacle. This
#  node plans its path ONCE and publishes it on /r2/plan; path_follower.py
#  drives it.
#
#    camera frame --frame_to_occupancy()--> grid       (given)
#                 --remove_drivable()-----> grid       (YOURS)
#                 --planning_grid()-------> blocked    (given)
#                 --plan_route()----------> plan       (YOURS)
#                 --to_path_msg()---------> /r2/plan   (YOURS)
#
#  A plan is [(t, x, y), ...]: be at (x, y) t seconds after setting off.
#  To stop on a goal, repeat its point with a later t.
#
#  Frame (/r2/odom): origin at the arena's TOP-LEFT corner, x right, y DOWN.
#
#  Run:  ros2 launch hb_description task2b.launch.py
#        ros2 run task_2b path_planner
#        ros2 run task_2b path_follower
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

# Pillars are GREY: very low colour saturation, medium brightness (HSV).
# If the planner says the grid is empty or too full, tune these three numbers.
PILLAR_S_MAX = 60
PILLAR_V_MIN = 0        # 0 so BLACK obstacles are caught too
PILLAR_V_MAX = 215
EXTRA_PAD = 0.0         # m, extra fixed room round obstacles (0 = off; it can close narrow gaps)
CLEAR_WANT = 0.04       # m, the route tries to stay this far from obstacles (beyond the safety pad)
CLEAR_COST = 2.0        # how strongly narrow gaps are avoided when a wider way round exists
###############################################################


# ----------------------------------------------------- arena (given, do not edit)
ROBOTS = ("r2",)
START_CIRCLES = [(0.8969, 2.2616), (1.2192, 2.2616), (1.5415, 2.2616)]
GOALS = [(1.2192, 0.4992),           # visited in this order
         (0.3592, 1.5592),
         (2.0792, 0.6992)]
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
PLAN_CELL = 0.02                     # m, planning grid cell (finer = centres better in narrow gaps)
PLAN_SPEED = 0.25                    # m/s, the speed the path is timed at
GOAL_STOP = 2.0                      # s, stop this long on each goal
START_DELAY = 10.0                   # s, from publishing to setting off. Start the follower within
                                     # this time. (If both nodes are launched together, 2.0 is enough.)

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


######################### OCCUPANCY GRID ######################

def read_frame(url=CAMERA_URL):
    """Given. One BGR frame from the overhead camera."""
    cap = cv2.VideoCapture(url)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("no frame from %s -- is task2b.launch.py running?" % url)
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


def pillar_mask(frame):
    """Grey things only (pillars), as a GRID_CELLS x GRID_CELLS bool grid."""
    hsv = cv2.cvtColor(cv2.medianBlur(crop_arena(frame), 5), cv2.COLOR_BGR2HSV)
    grey = cv2.inRange(hsv, (0, 0, PILLAR_V_MIN), (179, PILLAR_S_MAX, PILLAR_V_MAX))
    # drop thin grey lines / specks, keep solid blobs
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    small = cv2.resize(grey, (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)
    return small > 0


def remove_drivable(frame, occupied, robots, goals):
    """Free what a robot may drive over; return the grid.

    frame_to_occupancy() marks everything that is not sand as an obstacle --
    including the painted floor, the start circles, the robot and the goal
    dots, which leaves NO path. Keep the pillars (and each pad's payload)."""
    ##############  ADD YOUR CODE HERE  ##############
    # 1. painted floor is coloured, pillars are grey -> keep only grey obstacles
    before = occupied.copy()
    occupied = occupied & pillar_mask(frame)
    # DEBUG: look at these images, then delete these lines when it works
    cv2.imwrite("/tmp/dbg_1_camera_crop.png", crop_arena(frame))
    cv2.imwrite("/tmp/dbg_2_all_nonsand.png", np.where(before, 0, 255).astype(np.uint8))
    cv2.imwrite("/tmp/dbg_3_pillars_only.png", np.where(occupied, 0, 255).astype(np.uint8))
    print("DEBUG non-sand %.1f%%, pillars-only %.1f%%"
          % (100.0 * before.mean(), 100.0 * occupied.mean()))

    # 1b. grow every obstacle a bit more: the robot cuts corners and the camera
    #     sees the TOP of tall obstacles, not where they stand on the floor
    k = int(math.ceil(EXTRA_PAD / CELL_SIZE))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    occupied = cv2.dilate(occupied.astype(np.uint8), disc) > 0

    # 2. start circles and robots are drivable
    for c in START_CIRCLES:
        clear_circle(occupied, c, ROBOT_RADIUS + 0.02)
    for r in robots:
        # the robot's own spot needs the same room as a goal (the start sits close to the wall)
        clear_circle(occupied, r, ROBOT_RADIUS + SAFETY_MARGIN + EXTRA_PAD + PLAN_CELL)

    # 3. room round each goal for the whole robot (planning_grid grows
    #    obstacles by this pad, so clear a bit more than the pad)
    goal_room = ROBOT_RADIUS + SAFETY_MARGIN + EXTRA_PAD + PLAN_CELL
    for g in goals:
        clear_circle(occupied, g, goal_room)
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


def clearance_map(blocked):
    """Metres from each free planning cell's centre to the nearest blocked cell."""
    return cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5) * PLAN_CELL


def narrow_penalty(clear, cell):
    """0 when the cell has CLEAR_WANT or more room to spare, up to 1 when it touches blocked."""
    room = clear[cell] - PLAN_CELL            # free space between robot-centre cell and the wall
    return max(0.0, (CLEAR_WANT - room) / CLEAR_WANT)


def astar(blocked, s, g, clear=None):
    """8-connected A* between planning cells s and g. Returns list of cells or None.
    With `clear`, cells that squeeze close to obstacles cost more, so the route
    takes a wider way round when there is one (and still squeezes when not)."""
    n_i, n_j = blocked.shape
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    openq = [(0.0, 0.0, s)]
    best = {s: 0.0}
    parent = {s: None}
    done = set()
    while openq:
        _, cost, cur = heapq.heappop(openq)
        if cur in done:
            continue
        done.add(cur)
        if cur == g:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        for di, dj in moves:
            ni, nj = cur[0] + di, cur[1] + dj
            if not (0 <= ni < n_i and 0 <= nj < n_j) or blocked[ni, nj]:
                continue
            if di != 0 and dj != 0 and (blocked[cur[0] + di, cur[1]] or blocked[cur[0], cur[1] + dj]):
                continue                        # no cutting corners
            step = math.hypot(di, dj)
            if clear is not None:
                step *= 1.0 + CLEAR_COST * narrow_penalty(clear, (ni, nj))
            nc = cost + step
            nxt = (ni, nj)
            if nc < best.get(nxt, 1e18):
                best[nxt] = nc
                parent[nxt] = cur
                h = math.hypot(g[0] - ni, g[1] - nj)
                heapq.heappush(openq, (nc + h, nc, nxt))
    return None


def line_clear(blocked, a, b, clear=None):
    """True if the straight line a -> b (metres) never touches a blocked cell.
    With `clear`, the line must also keep as much room as CLEAR_WANT asks for
    (but never more than its two end points already have)."""
    need = 0.0
    if clear is not None:
        need = min(PLAN_CELL + CLEAR_WANT, clear[to_cell(a)], clear[to_cell(b)])
    d = math.dist(a, b)
    steps = max(2, int(d / (PLAN_CELL / 4.0)) + 1)
    for k in range(steps + 1):
        f = k / steps
        p = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        c = to_cell(p)
        if blocked[c]:
            return False
        if clear is not None and clear[c] < need - 1e-9:
            return False
    return True


def simplify(blocked, pts, clear=None):
    """Greedy shortcutting: jump to the farthest point we can see in a straight line."""
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not line_clear(blocked, pts[i], pts[j], clear):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def plan_route(blocked, start):
    """start -> GOALS[0] -> GOALS[1] -> GOALS[2] on `blocked`.
    Returns [(t, x, y), ...] starting with (0.0, *start), or None."""
    ##############  ADD YOUR CODE HERE  ##############
    plan = [(0.0, float(start[0]), float(start[1]))]
    t = 0.0
    here = (float(start[0]), float(start[1]))
    clear = clearance_map(blocked)

    for goal in GOALS:
        s_cell = nearest_free(blocked, here)
        g_cell = nearest_free(blocked, goal)
        if s_cell is None or g_cell is None:
            return None
        cells = astar(blocked, s_cell, g_cell, clear)
        if cells is None:
            print("DEBUG no A* path from %s to %s (cells %s -> %s)" % (here, goal, s_cell, g_cell))
            cv2.imwrite("/tmp/dbg_4_blocked.png",
                        cv2.resize(np.where(blocked.T, 0, 255).astype(np.uint8), (488, 488),
                                   interpolation=cv2.INTER_NEAREST))
            return None

        pts = [to_world(c) for c in cells]
        # use the true points when they sit in the very same cell
        if to_cell(here) == s_cell:
            pts[0] = here
        if to_cell(goal) == g_cell:
            pts[-1] = (float(goal[0]), float(goal[1]))
        pts = simplify(blocked, pts, clear)
        # always end exactly on the goal
        if math.dist(pts[-1], goal) > 1e-9:
            pts.append((float(goal[0]), float(goal[1])))
        # and start exactly where we are
        if math.dist(pts[0], here) > 1e-9:
            pts.insert(0, here)

        for a, b in zip(pts, pts[1:]):
            d = math.dist(a, b)
            if d < 1e-9:
                continue
            t += d / PLAN_SPEED
            plan.append((t, b[0], b[1]))

        # stop on the goal
        t += GOAL_STOP
        plan.append((t, float(goal[0]), float(goal[1])))
        here = (float(goal[0]), float(goal[1]))

    return plan
    ##################################################


######################### NODE ################################

class PathPlanner(Node):
    """Given, except to_path_msg(). Waits for /r2/odom, plans once, and
    publishes the path on /r2/plan (latched, so a late follower still gets it)."""

    def __init__(self):
        super().__init__("task_2b_path_planner")
        self.pose, self.pubs = {}, {}
        for r in ROBOTS:
            self.create_subscription(Odometry, f"/{r}/odom", self._odom_cb(r), 10)
            self.pubs[r] = self.create_publisher(Path, f"/{r}/plan", LATCHED)
        self.planned = False
        self.create_timer(0.2, self.tick)
        self.get_logger().info("task 2B planner: %s visits %s" % (ROBOTS[0], GOALS))

    def _odom_cb(self, robot):
        def cb(msg):
            p = msg.pose.pose.position
            self.pose[robot] = (p.x, p.y)
        return cb

    def to_path_msg(self, plan, start):
        """[(t, x, y), ...] and start (rclpy Time) -> nav_msgs/Path."""
        ##############  ADD YOUR CODE HERE  ##############
        path = Path()
        path.header.frame_id = "odom"
        path.header.stamp = start.to_msg()
        for t, x, y in plan:
            ps = PoseStamped()
            ps.header.frame_id = "odom"
            ps.header.stamp = (start + Duration(seconds=float(t))).to_msg()
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        return path
        ##################################################

    def tick(self):
        if self.planned or len(self.pose) < len(ROBOTS):
            return                              # wait for the robot's odom
        self.planned = True
        robot = ROBOTS[0]

        frame = read_frame()
        occupied = remove_drivable(frame, frame_to_occupancy(frame),
                                   robots=list(self.pose.values()), goals=GOALS)
        blocked = planning_grid(occupied)
        self.get_logger().info("occupancy grid: %.1f%% obstacle; planning grid %d x %d"
                               % (100.0 * occupied.mean(), *blocked.shape))

        route = plan_route(blocked, self.pose[robot])
        if route is None:
            self.get_logger().error("no route. Start and goals, as the planner saw them:")
            for name, p in [("start", self.pose[robot])] + [("goal %d" % (k + 1), g) for k, g in enumerate(GOALS)]:
                self.get_logger().error("  %s %s %s" % (name, p, "BLOCKED" if blocked[to_cell(p)] else "free"))
            return

        # DEBUG: draw the plan on the camera picture -> /tmp/dbg_5_route.png
        img = crop_arena(frame).copy()
        px = ARENA_PIXELS / ARENA_SIZE
        pts = [(int(r[1] * px), int(r[2] * px)) for r in route]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (0, 0, 255), 2)
        for p in pts:
            cv2.circle(img, p, 4, (255, 0, 0), -1)
        for k, g in enumerate(GOALS):
            cv2.putText(img, str(k + 1), (int(g[0] * px) + 8, int(g[1] * px) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imwrite("/tmp/dbg_5_route.png", img)

        start = self.get_clock().now() + Duration(seconds=START_DELAY)
        self.pubs[robot].publish(self.to_path_msg(route, start))
        length = sum(math.dist(a[1:], b[1:]) for a, b in zip(route, route[1:]))
        self.get_logger().info("%s: published /%s/plan, %d poses, %.2f m, finishes at t=%.1f s"
                               % (robot, robot, len(route), length, route[-1][0]))


def main():
    rclpy.init()
    node = PathPlanner()
    try:
        rclpy.spin(node)                        # keeps the latched path available
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
