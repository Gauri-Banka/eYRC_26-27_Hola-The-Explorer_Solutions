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
# Filename:         path_follower.py
# Functions:        [ read_frame, crop_arena, pixel_to_world, _hex_orientation, find_payload, frame_to_occupancy, clear_circle, pillar_mask, clear_hexagon, add_square, planning_grid, carry_kernel, carry_grid, clear_payload_footprint, base_occupancy, to_cell, to_world, nearest_free, clearance_map, astar, line_clear, simplify, astar_route, lane_x_for, carve_lane, blocked_debug, plan_approach, plan_carry, plan_return, save_route_debug, PathPlanner.init, PathPlanner.odom_callback, PathPlanner.status_callback, PathPlanner._yaw_quaternion, PathPlanner.publish_route, PathPlanner.tick, main. ]
# Global variables: [ ROBOT, PAYLOAD_NAME, ARENA_SIZE, ROBOT_RADIUS, SAFETY_MARGIN, CAMERA_URL, ARENA_LEFT, ARENA_TOP, ARENA_PIXELS, START_POSE, DESTINATION, DOCK_OFFSET, DOCK_YAW, PAYLOAD_HALF_X, PAYLOAD_HALF_Y, GRID_CELLS, CELL_SIZE, PLAN_CELL, PLAN_SPEED, CARRY_SPEED, START_DELAY, GOAL_TOLERANCE, SAND_LOW, SAND_HIGH, TEAL_LOW, TEAL_HIGH, PAYLOAD_MIN_AREA, PAYLOAD_MAX_AREA, PAYLOAD_MIN_SIDE, PAYLOAD_MAX_SIDE, HEX_RADIUS, PILLAR_S_MAX, PILLAR_V_MAX, ROBOT_TIP, ROBOT_TAIL, LANE_EDGE, LANE_GAP, LANE_LEN, STAGE_DIST, STAGE_SPEED, LANE_SPEED, HOP_SPEED, LANE_PAUSE, APPROACH_INFLATIONS, LANE_ENTRY_DISTS, RETREAT, CARRY_MARGINS, CARRY_WALL_GAP, PATH_QOS. ]

import math

import numpy as np

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from nav_msgs.msg import Odometry, Path
    from std_msgs.msg import Float64MultiArray, String
    from hb_description.srv import AttachPayload, DetachPayload
    HAVE_ROS = True
except ImportError:                      # lets the Tracker be tested without ROS
    HAVE_ROS = False
    Node = object


# -------------------------------- Configuration ------------------------------

ROBOT = "r2"
PAYLOAD_NAME = "payload_beta"

ARENA_SIZE = 2.4384
CONTROL_HZ = 30.0
WHEEL_RADIUS_M = 0.0255
CHASSIS_RADIUS_M = 0.06412
WHEEL_ANGLES_RAD = np.radians([150.0, 30.0, 270.0])  # [left, right, back]
BODY_TO_WHEEL = np.column_stack((
    np.cos(WHEEL_ANGLES_RAD),
    np.sin(WHEEL_ANGLES_RAD),
    np.full(3, CHASSIS_RADIUS_M)
)) / WHEEL_RADIUS_M
WHEEL_LIMIT = 30.0

MAX_LINEAR_SPEED = 0.45        # was 0.22; the wheels can do far more (limit is +-30 rad/s)
MAX_ANGULAR_SPEED = 1.2
POSITION_KP = 1.4
YAW_KP = 2.5
MIN_MOVE_SPEED = 0.02          # floor so slow lane moves never stall

WAYPOINT_TOLERANCE = 0.040     # normal (fast) segments
CARRY_WAYPOINT_TOLERANCE = 0.015   # while carrying the crate (tight corners)
SLOW_SPEED = 0.16              # segments planned at/below this are "lane" moves
SLOW_WAYPOINT_TOLERANCE = 0.010
LOOKAHEAD = 0.08
SLOW_LOOKAHEAD = 0.03
TURN_TOLERANCE = math.radians(3.0)   # turn in place before moving
YAW_SLOWDOWN = math.radians(15.0)    # translate slower when heading is off
STOP_TOLERANCE = 0.012               # tolerance for waypoints that are stops
# Speed-ups (the robot is round, so it can turn WHILE it drives; the old code stood still until
# the heading was within 15 deg, which cost ~4 s on the return and ~2 s at the start):
STOP_DECEL = {"APPROACH": 0.8, "CARRY": 0.5, "RETURN": 0.9}   # m/s^2 used to plan the brake
STOP_BRAKE_ZONE = 0.03               # below this distance only the gentle kp*d ramp is used
FINAL_KP = 2.0                       # stop ramp for CARRY / RETURN (APPROACH keeps POSITION_KP)
FAST_TURN_WINDOW = {"APPROACH": math.radians(150.0),
                    "CARRY": math.radians(25.0),
                    "RETURN": math.radians(200.0)}

# per-phase endpoint tolerances: (position m, yaw rad)
END_TOL = {
    "APPROACH": (0.010, math.radians(3.0)),
    "CARRY": (0.010, math.radians(5.0)),
    "RETURN": (0.012, math.radians(5.0)),
}
SETTLE_TICKS = 10
ATTACH_RETRY_WAIT = 0.9        # s between attach attempts
MAX_ATTACH_TRIES = 12
NUDGE = 0.004                  # m forward, only if the refusal says "not touching"

# Same wheel-command sign convention as the supplied follower.
WHEEL_COMMAND_SIGN = -1.0

# This robot turns the OPPOSITE way to a positive wz command (the old follower only worked
# because its auto-flip silently switched this to -1 after the first turn). Fixed at -1.
BODY_YAW_SIGN = -1.0


# -------------------------------- Math helpers --------------------------------

def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(w, x, y, z):
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def to_body(vx_arena, vy_arena, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * vx_arena + s * vy_arena, -s * vx_arena + c * vy_arena)


def body_to_wheels(vx, vy, wz):
    wheels = BODY_TO_WHEEL @ np.array([vx, -vy, wz], dtype=float)
    return np.clip(
        WHEEL_COMMAND_SIGN * wheels, -WHEEL_LIMIT, WHEEL_LIMIT
    ).tolist()


def frame_check(x, y):
    if not (0.0 <= x <= ARENA_SIZE and 0.0 <= y <= ARENA_SIZE):
        return (f"Odometry ({x:.3f}, {y:.3f}) is outside the specified "
                "top-left-origin /odom arena frame.")
    return None


# -------------------------------- Tracker (pure maths) ------------------------

class Tracker:
    """Turns a timestamped path into velocity commands.

    steps: list of dicts {x, y, yaw, speed, dwell}
        speed = planned speed of the segment that ARRIVES at this waypoint
        dwell = seconds to stand still on this waypoint (planner's stop)
    """

    def __init__(self, poses, phase):
        """poses = list of (t_seconds, x, y, yaw) exactly as published."""
        self.phase = phase
        self.end_pos_tol, self.end_yaw_tol = END_TOL.get(phase, END_TOL["RETURN"])
        # Carrying the crate: never spin the robot (the crate swings round on its arm), only
        # trim the heading gently while driving. Turn on the spot only if it is badly off.
        self.turn_start = math.radians(3.0) if phase == "APPROACH" else math.radians(20.0)
        self.max_wz = 0.5 if phase == "CARRY" else MAX_ANGULAR_SPEED
        self.kp = POSITION_KP if phase == "APPROACH" else FINAL_KP
        self.settle_ticks = SETTLE_TICKS if phase == "APPROACH" else 5
        self.fast_window = FAST_TURN_WINDOW.get(phase, YAW_SLOWDOWN)
        self._turn_checked = False
        self._turn_advance = False
        self.steps = []
        for i, (t, x, y, yaw) in enumerate(poses):
            if self.steps and math.hypot(x - self.steps[-1]["x"],
                                         y - self.steps[-1]["y"]) < 1e-4:
                if abs(wrap(yaw - self.steps[-1]["yaw"])) > 0.05:
                    # same point, different heading = turn on the spot to this yaw
                    self.steps[-1]["turn_to"] = yaw
                else:
                    # same point again with a later time = planner wants a stop here
                    self.steps[-1]["dwell"] += max(0.0, t - poses[i - 1][0])
                last_t = t
                continue
            speed = MAX_LINEAR_SPEED
            if self.steps:
                prev = self.steps[-1]
                dt = t - last_t
                dist = math.hypot(x - prev["x"], y - prev["y"])
                if dt > 1e-3:
                    speed = min(MAX_LINEAR_SPEED, dist / dt)
            self.steps.append(dict(x=x, y=y, yaw=yaw, speed=speed, dwell=0.0, turn_to=None))
            last_t = t
        # the planner's own last-pose yaw is the heading at the end
        self.final_yaw = poses[-1][3]
        self.hold_yaw = poses[0][3]
        self.idx = 1 if len(self.steps) > 1 else 0
        self.mode = "TURN"
        # A path that starts with a turn on the spot (e.g. the carry turning right at the dock,
        # beside the wall): do that turn first, then drive. (It used to be skipped.)
        if self.steps and self.steps[0].get("turn_to") is not None:
            self.hold_yaw = self.steps[0]["turn_to"]
            self._turn_checked = True
        # APPROACH starts with a long fast leg in open space: turn while driving, don't wait.
        elif (phase == "APPROACH" and len(self.steps) > 1
              and self.steps[1]["speed"] > SLOW_SPEED):
            self.mode = "MOVE"
            self._turn_checked = True
        self.dwell_left = 0.0
        self.settle = 0
        self.yaw_sign = BODY_YAW_SIGN
        self._turn_t = 0.0
        self._turn_err0 = None
        self.start_xy = None
        self._near_t = 0.0
        self._latched = False
        self.done = False

    # ---- helpers
    def _yaw_cmd(self, yaw, target_yaw):
        err = wrap(target_yaw - yaw)
        wz = max(-self.max_wz, min(self.max_wz, YAW_KP * err))   # scalar clip without numpy overhead
        return self.yaw_sign * wz, err

    def current(self):
        return self.steps[self.idx]

    def update(self, pose, dt):
        """Return (vx_arena, vy_arena, wz, event). event: None | 'END' """
        x, y, yaw = pose
        if self.start_xy is None:
            self.start_xy = (x, y)
        st = self.current()

        if self.mode == "TURN" and not self._turn_checked:
            self._turn_checked = True
            if abs(wrap(self.hold_yaw - yaw)) <= self.turn_start:
                self.mode = "MOVE"

        # ---------------- 1. turn in place to the planned heading
        if self.mode == "TURN":
            target_yaw = self.hold_yaw
            wz, err = self._yaw_cmd(yaw, target_yaw)
            if abs(err) <= TURN_TOLERANCE:
                self.mode = "MOVE"
                self._turn_t = 0.0
                if self._turn_advance:               # finished a planned turn mid-path
                    self._turn_advance = False
                    cur = self.current()
                    if cur["dwell"] > 0.0:
                        self.mode = "DWELL"
                        self.dwell_left = cur["dwell"]
                    elif self.idx < len(self.steps) - 1:
                        self.idx += 1
            return 0.0, 0.0, wz, None

        # ---------------- 2. stand still for a planner stop
        if self.mode == "DWELL":
            wz, _ = self._yaw_cmd(yaw, self.hold_yaw)
            self.dwell_left -= dt
            if self.dwell_left <= 0.0:
                self.mode = "MOVE"
                if self.idx < len(self.steps) - 1:
                    self.idx += 1
            return 0.0, 0.0, wz, None

        # ---------------- 3. move
        last = (self.idx == len(self.steps) - 1)
        prev = self.steps[self.idx - 1] if self.idx > 0 else dict(x=x, y=y)
        slow = st["speed"] <= SLOW_SPEED
        is_stop = last or st["dwell"] > 0.0 or st.get("turn_to") is not None

        if last:
            tol = self.end_pos_tol
        elif is_stop:
            tol = STOP_TOLERANCE
        elif slow:
            tol = SLOW_WAYPOINT_TOLERANCE
        else:
            # carrying the crate: cut corners by at most 1.5 cm (the planner only keeps a few
            # millimetres to a few cm from pillars)
            tol = CARRY_WAYPOINT_TOLERANCE if self.phase == "CARRY" else WAYPOINT_TOLERANCE

        ex, ey = st["x"] - x, st["y"] - y
        dist = math.hypot(ex, ey)

        # Final waypoint: if we hover within 1.5 cm for 3 s without ever getting inside the
        # tolerance (odometry noise, or the tip resting on the crate), accept it as reached.
        if last:
            self._near_t = self._near_t + dt if dist < 0.015 else 0.0
            if self._near_t > 3.0:
                tol = max(tol, 0.015)

        # Final waypoint: once inside the tolerance, STAY reached while the robot turns to its
        # final heading (turning on the spot drifts it a few mm; without this latch it would
        # leave the tolerance, drive back, turn again... the little "struggle" at the end).
        if last and dist <= tol:
            self._latched = True
        reached = dist <= tol or (last and self._latched and dist <= max(2.5 * tol, 0.05))

        # reached this waypoint?
        if reached:
            if last:
                target_yaw = self.final_yaw
                wz, yerr = self._yaw_cmd(yaw, target_yaw)
                if abs(yerr) <= self.end_yaw_tol:
                    self.settle += 1
                else:
                    self.settle = 0
                if self.settle >= self.settle_ticks:
                    self.done = True
                    return 0.0, 0.0, 0.0, "END"
                return 0.0, 0.0, wz, None
            if st.get("turn_to") is not None:
                self.hold_yaw = st["turn_to"]        # heading to keep from here on
                self.mode = "TURN"
                self._turn_advance = True
            elif st["dwell"] > 0.0:
                self.mode = "DWELL"
                self.dwell_left = st["dwell"]
            else:
                self.idx += 1
            return 0.0, 0.0, 0.0, None
        self.settle = 0

        # chase a point a little ahead on the segment -> pulls side drift back
        sx, sy = st["x"] - prev["x"], st["y"] - prev["y"]
        seg_len = math.hypot(sx, sy)
        if seg_len > 1e-6:
            ux, uy = sx / seg_len, sy / seg_len
            along = (x - prev["x"]) * ux + (y - prev["y"]) * uy
            along = min(max(along, 0.0), seg_len)
            look = SLOW_LOOKAHEAD if slow else LOOKAHEAD
            aim_along = min(seg_len, along + look)
            ax = prev["x"] + ux * aim_along
            ay = prev["y"] + uy * aim_along
        else:
            ax, ay = st["x"], st["y"]
        dx, dy = ax - x, ay - y
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return 0.0, 0.0, 0.0, None
        dx, dy = dx / d, dy / d

        # speed: planned speed, ramped down into a stop, floored so it never stalls
        cap = min(st["speed"], MAX_LINEAR_SPEED)
        if is_stop:
            brake = self.kp * dist + math.sqrt(
                2.0 * STOP_DECEL.get(self.phase, 0.5) * max(dist - STOP_BRAKE_ZONE, 0.0))
            cap = min(cap, max(brake, MIN_MOVE_SPEED))
        # heading error -> slow down (don't push sideways)
        target_yaw = self.hold_yaw if not last else self.final_yaw
        wz, yerr = self._yaw_cmd(yaw, target_yaw)
        # slow lane moves of the APPROACH keep the strict 15 deg rule; everything else may turn
        # while it drives
        window = YAW_SLOWDOWN if (slow and self.phase == "APPROACH") else self.fast_window
        scale = max(0.0, 1.0 - abs(yerr) / window)
        speed = cap * scale
        if scale > 0.0:
            speed = max(speed, min(MIN_MOVE_SPEED, cap) * scale)
        return dx * speed, dy * speed, wz, None


# -------------------------------- ROS node -------------------------------------

class RobotNode(Node):
    def __init__(self):
        super().__init__("task_3a_r2_path_follower")

        self.pose = None
        self.tracker = None
        self.phase = ""
        self.phase_for_path = ""
        self.endpoint_reached = False
        self.endpoint = None             # (x, y, yaw) to hold while talking to services
        self.request_pending = False
        self.finished = False
        self.attach_tries = 0
        self.next_try_time = 0.0
        self.nudges = 0
        self.nudge_step = 0.005
        self.last_nudge_dir = None
        self.last_t = None
        self.log_count = 0

        path_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.odom_sub = self.create_subscription(
            Odometry, f"/{ROBOT}/odom", self.odom_callback, 10)
        self.path_sub = self.create_subscription(
            Path, f"/{ROBOT}/plan", self.path_callback, path_qos)
        self.phase_sub = self.create_subscription(
            String, f"/{ROBOT}/task3a_phase", self.phase_callback, path_qos)

        self.wheel_pub = self.create_publisher(
            Float64MultiArray, f"/{ROBOT}/wheel_commands", 10)
        self.status_pub = self.create_publisher(
            String, f"/{ROBOT}/task3a_status", 10)

        self.attach_cli = self.create_client(
            AttachPayload, f"/{ROBOT}/attach_payload")
        self.detach_cli = self.create_client(
            DetachPayload, f"/{ROBOT}/detach_payload")

        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.tick)
        self.get_logger().info(
            "R2 path follower ready; waiting for /r2/plan and task phase")

    # ------------------------------ small helpers ------------------------------
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_status(self, value):
        msg = String()
        msg.data = value
        self.status_pub.publish(msg)
        self.get_logger().info(f"Published task status: {value}")

    def send_wheels(self, wheels):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in wheels]
        self.wheel_pub.publish(msg)

    def stop(self):
        self.send_wheels((0.0, 0.0, 0.0))

    def drive(self, vx_arena, vy_arena, wz):
        vx_b, vy_b = to_body(vx_arena, vy_arena, self.pose[2])
        self.send_wheels(body_to_wheels(vx_b, vy_b, wz))

    # ------------------------------ callbacks ---------------------------------
    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        x, y = float(p.x), float(p.y)
        yaw = wrap(yaw_from_quat(float(q.w), float(q.x), float(q.y), float(q.z)))
        self.pose = (x, y, yaw)
        if self.tracker is None:
            complaint = frame_check(x, y)
            if complaint:
                self.get_logger().error(complaint)

    def phase_callback(self, msg):
        phase = msg.data.strip().upper()
        if phase not in ("APPROACH", "CARRY", "RETURN"):
            self.get_logger().warning(f"Ignoring unknown phase: {phase}")
            return
        self.phase = phase
        self.get_logger().info(f"Received planner phase: {phase}")

    def path_callback(self, msg):
        if msg.header.frame_id and msg.header.frame_id != "odom":
            self.get_logger().error(
                f"Expected path frame 'odom', received '{msg.header.frame_id}'")
            return
        if not msg.poses:
            self.get_logger().error("Received an empty path")
            return

        def secs(stamp):
            return stamp.sec + stamp.nanosec * 1e-9

        t0 = secs(msg.poses[0].header.stamp)
        poses = []
        for ps in msg.poses:
            p = ps.pose.position
            q = ps.pose.orientation
            poses.append((secs(ps.header.stamp) - t0, float(p.x), float(p.y),
                          wrap(yaw_from_quat(q.w, q.x, q.y, q.z))))

        if self.pose is not None:
            self.get_logger().info(
                f"New path: robot yaw={math.degrees(self.pose[2]):.1f} deg, "
                f"planned yaw={math.degrees(poses[0][3]):.1f} deg")
        self.tracker = Tracker(poses, self.phase or "APPROACH")
        self.phase_for_path = self.phase
        self.endpoint_reached = False
        self.endpoint = None
        self.finished = False
        self.request_pending = False
        self.attach_tries = 0
        self.nudges = 0
        self.nudge_step = 0.005
        self.last_nudge_dir = None
        self.next_try_time = 0.0
        self.last_t = None
        steps = self.tracker.steps
        slow = sum(1 for s in steps if s["speed"] <= SLOW_SPEED)
        stops = sum(1 for s in steps if s["dwell"] > 0)
        self.get_logger().info(
            f"Received {len(poses)} poses -> {len(steps)} waypoints "
            f"({slow} slow lane moves, {stops} planned stops) for phase "
            f"{self.phase or 'pending'}")

    # ---------------------- asynchronous service calls ---------------------------
    def request_attach(self):
        if self.request_pending:
            return
        if not self.attach_cli.service_is_ready():
            self.get_logger().warning("Attach service not ready; holding at dock")
            return
        req = AttachPayload.Request()
        req.payload_name = PAYLOAD_NAME
        self.request_pending = True
        self.attach_tries += 1
        future = self.attach_cli.call_async(req)
        future.add_done_callback(self.on_attach_reply)
        self.get_logger().info(
            f"Sent attach request for {PAYLOAD_NAME} (try {self.attach_tries})")

    def on_attach_reply(self, future):
        self.request_pending = False
        try:
            reply = future.result()
        except Exception as exc:
            self.get_logger().error(f"Attach service call failed: {exc}")
            reply = None

        if reply is not None and reply.success:
            self.get_logger().info(
                f"Attachment succeeded: {PAYLOAD_NAME}; "
                f"measured distance={reply.distance:.3f} m")
            self.tracker = None
            self.endpoint_reached = False
            self.publish_status("ATTACHED")
            return

        reason = reply.message if reply is not None else "service returned no reply"
        self.get_logger().error(f"Attachment refused: {reason}")
        low = reason.lower()
        # Refusal wording decides the direction of the correction:
        #   "Too close ... Back off"        -> move AWAY from the crate
        #   "Not close enough ... Drive up" -> move TOWARD the crate
        #   anything about angle/facing     -> no translation (the heading is the problem)
        # Steps are measured from where the robot ACTUALLY is, and are halved whenever the
        # direction reverses, so it homes in on the narrow "just touching" window.
        too_close = ("too close" in low) or ("back off" in low)
        about_angle = any(k in low for k in ("angle", "facing", "heading", "yaw", "degree", "aligned", "orient"))
        if not about_angle and self.nudges < 12 and self.endpoint is not None and self.pose is not None:
            direction = -1.0 if too_close else 1.0
            if self.last_nudge_dir is not None and direction != self.last_nudge_dir:
                self.nudge_step = max(self.nudge_step * 0.5, 0.002)
            self.last_nudge_dir = direction
            self.nudges += 1
            x, y, _ = self.pose
            eyaw = self.endpoint[2]
            self.endpoint = (x + direction * self.nudge_step * math.cos(eyaw),
                             y + direction * self.nudge_step * math.sin(eyaw), eyaw)
            self.get_logger().info(
                f"Nudging dock target {self.nudge_step * 1000:.1f} mm "
                f"{'AWAY from' if too_close else 'toward'} the crate")
        if self.attach_tries >= MAX_ATTACH_TRIES:
            self.publish_status("ATTACH_FAILED")
            self.finished = True
        else:
            self.next_try_time = self.now_s() + ATTACH_RETRY_WAIT

    def request_detach(self):
        if self.request_pending:
            return
        if not self.detach_cli.service_is_ready():
            self.get_logger().warning("Detach service not ready; holding at goal")
            return
        req = DetachPayload.Request()
        req.payload_name = PAYLOAD_NAME
        self.request_pending = True
        future = self.detach_cli.call_async(req)
        future.add_done_callback(self.on_detach_reply)
        self.get_logger().info(f"Sent detach request for {PAYLOAD_NAME}")

    def on_detach_reply(self, future):
        self.request_pending = False
        try:
            reply = future.result()
        except Exception as exc:
            self.get_logger().error(f"Detach service call failed: {exc}")
            self.next_try_time = self.now_s() + ATTACH_RETRY_WAIT
            return
        if reply is not None and reply.success:
            released = reply.detached_name or PAYLOAD_NAME
            self.get_logger().info(f"Detachment succeeded: {released}")
            self.tracker = None
            self.endpoint_reached = False
            self.publish_status("DETACHED")
        else:
            reason = reply.message if reply is not None else "service returned no reply"
            self.get_logger().error(f"Detachment refused: {reason}")
            self.next_try_time = self.now_s() + ATTACH_RETRY_WAIT

    # -------------------------------- control loop --------------------------------
    def tick(self):
        if self.pose is None or self.finished:
            self.stop()
            return
        if self.tracker is None or not self.phase:
            self.stop()
            return

        now = self.now_s()
        dt = 1.0 / CONTROL_HZ if self.last_t is None else min(now - self.last_t, 0.2)
        self.last_t = now

        # ---- at the endpoint: hold the pose, talk to the services
        if self.endpoint_reached and self.phase == "RETURN":
            self.stop()
            if now >= self.next_try_time and not self.finished:
                self.finished = True
                self.publish_status("DONE")
            return

        if self.endpoint_reached:
            ex, ey, eyaw = self.endpoint
            x, y, yaw = self.pose
            dx, dy = ex - x, ey - y
            d = math.hypot(dx, dy)
            vx = vy = 0.0
            if d > 0.0015:                      # tiny deadband, holds the dock
                v = min(max(POSITION_KP * d, 0.012), 0.03)
                vx, vy = dx / d * v, dy / d * v
            wz = max(-0.5, min(0.5, YAW_KP * wrap(eyaw - yaw)))
            self.drive(vx, vy, self.tracker.yaw_sign * wz if self.tracker else wz)

            if self.request_pending or now < self.next_try_time:
                return
            if self.phase == "APPROACH":
                self.request_attach()
            elif self.phase == "CARRY":
                self.request_detach()
            elif self.phase == "RETURN":
                self.finished = True
                self.stop()
                self.publish_status("DONE")
            return

        wz_x, wz_y, wz, event = self.tracker.update(self.pose, dt)
        if event == "END":
            self.endpoint_reached = True
            self.endpoint = self.pose_target()
            # rest before talking to the attach service (it is picky); detach / DONE need less
            self.next_try_time = now + (0.35 if self.phase == "APPROACH" else 0.15)
            self.stop()
            x, y, yaw = self.pose
            self.get_logger().info(
                f"Reached {self.phase} endpoint at ({x:.3f}, {y:.3f}), "
                f"yaw={math.degrees(yaw):.1f} deg")
            return

        self.drive(wz_x, wz_y, wz)

        self.log_count += 1
        if self.log_count % 60 == 0:
            st = self.tracker.current()
            self.get_logger().info(
                f"phase={self.phase} mode={self.tracker.mode} "
                f"wp={self.tracker.idx + 1}/{len(self.tracker.steps)} "
                f"dist={math.dist(self.pose[:2], (st['x'], st['y'])):.3f} m "
                f"yaw={math.degrees(self.pose[2]):.1f} deg")

    def pose_target(self):
        st = self.tracker.steps[-1]
        return (st["x"], st["y"], self.tracker.final_yaw)


def main(args=None):
    rclpy.init(args=args)
    node = RobotNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.stop()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()