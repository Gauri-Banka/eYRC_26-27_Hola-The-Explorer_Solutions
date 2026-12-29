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

# Team ID:          [ 5089 ]
# Author List:      [Gauri Banka, Haripriya]
# Filename:         path_follower.py
# Functions:        [wrap(), yaw_from_quat(), to_body(), body_to_wheels(), path_to_traj(), position_at(), MotionController.__init__(), MotionController._calibration_step(), MotionController._finish_calibration(), MotionController.step(), SharedState.__init__(), SharedState.add(), RobotFollower.__init__(), RobotFollower._facing(), RobotFollower._dock_hold_xy(), RobotFollower.odom_cb(), RobotFollower.approach_cb(), RobotFollower.carry_cb(), RobotFollower.send(), RobotFollower.request_attach(), RobotFollower._attach_reply(), RobotFollower.request_detach(), RobotFollower._detach_reply(), RobotFollower._all(), RobotFollower._set_carry_start_if_ready(), RobotFollower.tick(), main() ]
# Global variables: [ ROBOTS, SLOTS, DOCK_YAWS, DESTINATION, CONTROL_HZ, DT, GOAL_TOL, HOLD_TOL, DOCK_GIVEUP_S, DOCK_TOL, YAW_TOL, LEAD, SETTLE_TICKS, CAL_SPEED, CAL_STEPS, LATCHED, WHEEL_RADIUS_M, CHASSIS_RADIUS_M, WHEEL_ANGLES_RAD, IK_MATRIX, CTRL_LIMIT ]
"""Task 3B follower: three robots dock, attach payload_gamma, carry, detach and retreat."""
import math
import threading
from bisect import bisect_left
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64MultiArray
from hb_description.srv import AttachPayload, DetachPayload

ROBOTS = ("r1", "r2", "r3")
SLOTS = {"r1": (0.0, -0.1827), "r2": (-0.1796, 0.0), "r3": (0.0, 0.1827)}
DOCK_YAWS = {"r1": math.pi / 2.0, "r2": 0.0, "r3": -math.pi / 2.0}
DESTINATION = (1.2192, 1.2192)

CONTROL_HZ = 50.0
DT = 1.0 / CONTROL_HZ
GOAL_TOL = 0.018
HOLD_TOL = 0.002          # controller dead-band; must be well below DOCK_TOL or the robot parks short
DOCK_GIVEUP_S = 4.0       # after the plan ends, accept GOAL_TOL-level docking so attach nudging can finish it
DOCK_TOL = 0.008          # solenoid must sit flush; approach uses a tighter stop
YAW_TOL = math.radians(5.0)
LEAD = 0.08
SETTLE_TICKS = 10
START_MARGIN_S = 0.3      # pause after the last robot finishes calibrating before the approach clock starts
SPEED_LIMIT = 0.25        # m/s cap on commanded body speed
CAL_SPEED = 0.035
CAL_STEPS = 20
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
WHEEL_RADIUS_M = 0.0255
CHASSIS_RADIUS_M = 0.06412
WHEEL_ANGLES_RAD = np.radians([90.0, 210.0, 330.0])
IK_MATRIX = np.array([[-math.sin(a), math.cos(a), CHASSIS_RADIUS_M]
                      for a in WHEEL_ANGLES_RAD]) / WHEEL_RADIUS_M
CTRL_LIMIT = 30.0


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(w, x, y, z):
    return math.atan2(2.0 * (w*z + x*y), 1.0 - 2.0*(y*y + z*z))


def to_body(vx, vy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c*vx + s*vy, -s*vx + c*vy


def body_to_wheels(vx, vy, wz):
    wheels = IK_MATRIX @ np.array([vx, vy, wz], dtype=float)
    peak = float(np.max(np.abs(wheels)))
    if peak > CTRL_LIMIT:
        wheels *= CTRL_LIMIT / peak
    return wheels.tolist()


class _Traj(list):
    """List of (t, x, y) samples that also keeps its time stamps, so position_at() can bisect."""
    __slots__ = ("times",)


def path_to_traj(msg):
    if not msg.poses:
        return []
    t0 = Time.from_msg(msg.header.stamp)
    out = _Traj()
    for pose in msg.poses:
        t = (Time.from_msg(pose.header.stamp) - t0).nanoseconds * 1e-9
        out.append((float(t), float(pose.pose.position.x), float(pose.pose.position.y)))
    out.times = [p[0] for p in out]
    return out


def position_at(traj, t):
    if not traj:
        return (0.0, 0.0)
    if t <= traj[0][0]:
        return traj[0][1], traj[0][2]
    times = getattr(traj, "times", None)
    if times is None:                       # plain list passed in
        times = [p[0] for p in traj]
    # First segment (k-1, k), k >= 1, whose end time is >= t: same segment the linear scan picked.
    k = bisect_left(times, t, 1)
    if k >= len(traj):
        return traj[-1][1], traj[-1][2]
    a, b = traj[k-1], traj[k]
    u = (t-a[0]) / max(1e-9, b[0]-a[0])
    return a[1] + u*(b[1]-a[1]), a[2] + u*(b[2]-a[2])


class MotionController:
    """Arena-frame PID with a short two-axis calibration for mirrored/rotated wheel conventions."""
    def __init__(self):
        self.q_inv = np.eye(2)
        self.cal_k = 0
        self.cal_mid = None
        self.cal_dirs = None
        self.cal_obs = []
        self.cal_done = False
        self.integral = np.zeros(2)
        self.prev_error = None
        self.i_yaw = 0.0
        self.prev_yaw = None

    def _calibration_step(self, pose, initial_xy, hold_yaw):
        x, y, yaw = pose
        if self.cal_dirs is None:
            e = np.array([initial_xy[0]-x, initial_xy[1]-y], dtype=float)
            d = e / np.linalg.norm(e) if np.linalg.norm(e) > 0.02 else np.array([0.0, -1.0])
            self.cal_dirs = [d, np.array([-d[1], d[0]])]
        probe, j = divmod(self.cal_k, CAL_STEPS)
        if j == CAL_STEPS // 2:
            self.cal_mid = np.array([x, y], dtype=float)
        if j == CAL_STEPS-1 and self.cal_mid is not None:
            # Estimate actual arena displacement during the latter half of each probe.
            self.cal_obs.append((np.array([x, y])-self.cal_mid) / ((CAL_STEPS-1-CAL_STEPS//2)*DT))
            self.cal_mid = None
        v = CAL_SPEED * self.cal_dirs[min(probe, 1)]
        vx, vy = to_body(float(v[0]), float(v[1]), yaw)
        eyaw = wrap(hold_yaw-yaw)
        wheels = body_to_wheels(vx, vy, max(-1.0, min(1.0, 2.0*eyaw)))
        self.cal_k += 1
        if self.cal_k >= 2*CAL_STEPS:
            self._finish_calibration()
            return [0.0, 0.0, 0.0], True
        return wheels, False

    def _finish_calibration(self):
        if len(self.cal_obs) == 2 and min(np.linalg.norm(v) for v in self.cal_obs) > 0.008:
            commanded = CAL_SPEED * np.column_stack(self.cal_dirs)
            observed = np.column_stack(self.cal_obs)
            u, _, vt = np.linalg.svd(observed @ np.linalg.pinv(commanded))
            q = u @ vt
            self.q_inv = q.T
            angle = math.degrees(math.atan2(q[1, 0], q[0, 0]))
            print(f"CALIBRATION: command-to-motion correction {angle:.1f} deg, mirrored={np.linalg.det(q)<0}", flush=True)
        else:
            print("CALIBRATION: insufficient movement; using identity correction", flush=True)
        self.cal_done = True
        self.integral[:] = 0.0
        self.prev_error = None
        self.i_yaw, self.prev_yaw = 0.0, None

    def step(self, pose, target, target_yaw, calibration_origin=None, tol=HOLD_TOL, ff=None):
        if not self.cal_done:
            return self._calibration_step(pose, calibration_origin or target, pose[2])[0]
        x, y, yaw = pose
        error = np.array([target[0]-x, target[1]-y], dtype=float)
        dist = float(np.linalg.norm(error))
        self.integral += error * DT
        self.integral = np.clip(self.integral, -0.15, 0.15)
        deriv = (error-self.prev_error)/DT if self.prev_error is not None else np.zeros(2)
        self.prev_error = error
        v = 2.6*error + 0.06*self.integral + 0.025*deriv
        if ff is not None:
            v = v + np.asarray(ff, dtype=float)
        if dist < tol and ff is None:
            v[:] = 0.0
            self.integral[:] = 0.0
        speed = float(np.linalg.norm(v))
        if speed > SPEED_LIMIT:
            v *= SPEED_LIMIT/speed
        v = self.q_inv @ v
        eyaw = wrap(target_yaw-yaw)
        self.i_yaw = max(-0.5, min(0.5, self.i_yaw + eyaw*DT))
        dyaw = (eyaw-self.prev_yaw)/DT if self.prev_yaw is not None else 0.0
        self.prev_yaw = eyaw
        wz = max(-1.8, min(1.8, 2.4*eyaw + 0.02*self.i_yaw + 0.025*dyaw))
        vx_b, vy_b = to_body(float(v[0]), float(v[1]), yaw)
        return body_to_wheels(vx_b, vy_b, wz)


class SharedState:
    def __init__(self):
        self.lock = threading.RLock()
        self.docked, self.attached, self.carry_arrived, self.detached, self.retreated = (
            set(), set(), set(), set(), set())
        self.carry_start = None
        self.calibrated = set()
        self.approach_start = None
        self.carry_started_log = False
        self.detached_log = False
        self.complete_log = False

    def add(self, collection, robot):
        with self.lock:
            collection.add(robot)


class RobotFollower(Node):
    def __init__(self, robot, shared):
        super().__init__(f"task_3b_{robot}")
        self.robot, self.shared = robot, shared
        self.pose = None
        self.approach = None
        self.approach_start = None
        self.carry = None
        self.controller = MotionController()
        self.phase = "APPROACH"
        self.settled = 0
        self.attach_pending = False
        self.detach_pending = False
        self.retry_at = 0.0
        self.back_target = (0.0, 0.0)
        self.dock_xy = (0.0, 0.0)
        self.attach_nudge = 0.0   # metres along facing; adjusted when attach is refused
        self.nudge_dir = 1.0
        self.sub_odom = self.create_subscription(Odometry, f"/{robot}/odom", self.odom_cb, 10)
        self.sub_plan = self.create_subscription(Path, f"/{robot}/plan", self.approach_cb, LATCHED)
        self.sub_carry = self.create_subscription(Path, "/carry_plan", self.carry_cb, LATCHED)
        self.pub = self.create_publisher(Float64MultiArray, f"/{robot}/wheel_commands", 10)
        self.attach_cli = self.create_client(AttachPayload, f"/{robot}/attach_payload")
        self.detach_cli = self.create_client(DetachPayload, f"/{robot}/detach_payload")
        self.timer = self.create_timer(DT, self.tick)
        self.get_logger().info(f"{robot} follower ready")

    def _facing(self):
        yaw = DOCK_YAWS[self.robot]
        return math.cos(yaw), math.sin(yaw)

    def _dock_hold_xy(self):
        fx, fy = self._facing()
        return (self.dock_xy[0] + self.attach_nudge * fx,
                self.dock_xy[1] + self.attach_nudge * fy)

    def odom_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (float(p.x), float(p.y), wrap(yaw_from_quat(q.w, q.x, q.y, q.z)))

    def approach_cb(self, msg):
        if self.approach is None and msg.poses:
            self.approach = path_to_traj(msg)
            self.approach_start = Time.from_msg(msg.header.stamp)
            self.get_logger().info(f"received approach plan ({len(self.approach)} samples)")

    def carry_cb(self, msg):
        if self.carry is None and msg.poses:
            self.carry = path_to_traj(msg)
            self.get_logger().info(f"received carry plan ({len(self.carry)} samples)")

    def send(self, wheels):
        self.pub.publish(Float64MultiArray(data=[float(v) for v in wheels]))

    def request_attach(self):
        if self.attach_pending or self.robot in self.shared.attached:
            return
        if not self.attach_cli.service_is_ready():
            return
        self.attach_pending = True
        req = AttachPayload.Request()
        req.payload_name = "payload_gamma"
        future = self.attach_cli.call_async(req)
        future.add_done_callback(self._attach_reply)

    def _attach_reply(self, future):
        self.attach_pending = False
        try:
            reply = future.result()
        except Exception as exc:
            self.get_logger().warning(f"attach service call failed: {exc}")
            self.retry_at = self.get_clock().now().nanoseconds * 1e-9 + 0.6
            return
        if reply is not None and reply.success:
            self.shared.add(self.shared.attached, self.robot)
            self.get_logger().info(f"attached payload_gamma ({reply.message})")
            return

        message = reply.message if reply is not None else "no reply"
        dist = float(getattr(reply, "distance", float("nan"))) if reply is not None else float("nan")
        self.get_logger().warning(f"attach refused: {message} (distance={dist:.4f})")

        # Micro-nudge along the red arrow so the solenoid tip lands flush.
        # NOTE: "Not close enough" means the robot is TOO FAR, so it must move FORWARD.
        # Only a message that says "too close"/"into"/"pushed" means back off.
        msg_l = (message or "").lower()
        step = 0.004
        if "not close enough" in msg_l or "drive up" in msg_l or "far" in msg_l or "reach" in msg_l:
            # Too far from the crate: move forward along the facing direction.
            self.attach_nudge += step
        elif "into" in msg_l or "pushed" in msg_l or "penetrat" in msg_l or "too close" in msg_l:
            # Pressed into the crate: back off.
            self.attach_nudge -= step
        else:
            self.attach_nudge += self.nudge_dir * step
            self.nudge_dir *= -1.0
        self.attach_nudge = max(-0.03, min(0.04, self.attach_nudge))
        self.retry_at = self.get_clock().now().nanoseconds * 1e-9 + 0.5

        # Debug line: shows whether the robot really follows the nudge.
        hold = self._dock_hold_xy()
        self.get_logger().info(
            f"{self.robot} nudge={self.attach_nudge*1000:.1f} mm, "
            f"pose=({self.pose[0]:.4f},{self.pose[1]:.4f}), "
            f"hold=({hold[0]:.4f},{hold[1]:.4f})")

    def request_detach(self):
        if self.detach_pending or self.robot in self.shared.detached:
            return
        if not self.detach_cli.service_is_ready():
            return
        self.detach_pending = True
        req = DetachPayload.Request()
        req.payload_name = "payload_gamma"
        future = self.detach_cli.call_async(req)
        future.add_done_callback(self._detach_reply)

    def _detach_reply(self, future):
        self.detach_pending = False
        try:
            reply = future.result()
        except Exception as exc:
            self.get_logger().warning(f"detach service call failed: {exc}")
            self.retry_at = self.get_clock().now().nanoseconds * 1e-9 + 1.0
            return
        if reply is not None and reply.success:
            self.shared.add(self.shared.detached, self.robot)
            self.get_logger().info(f"detached payload_gamma ({reply.detached_name})")
        else:
            message = reply.message if reply is not None else "no reply"
            self.get_logger().warning(f"detach refused: {message}")
            self.retry_at = self.get_clock().now().nanoseconds * 1e-9 + 1.0

    def _all(self, collection):
        with self.shared.lock:
            return len(collection) == len(ROBOTS)

    def _set_carry_start_if_ready(self):
        with self.shared.lock:
            if len(self.shared.attached) == 3 and self.shared.carry_start is None:
                self.shared.carry_start = self.get_clock().now()
            if len(self.shared.attached) == 3 and not self.shared.carry_started_log:
                self.get_logger().info("all three attached: carrying payload_gamma")
                self.shared.carry_started_log = True

    def tick(self):
        if self.pose is None:
            self.send((0.0, 0.0, 0.0)); return
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if self.phase == "APPROACH":
            if self.approach is None or self.approach_start is None:
                self.send((0.0, 0.0, 0.0)); return
            # Run calibration while the common approach start time is still in the future.
            if not self.controller.cal_done:
                wheels = self.controller.step(self.pose, self.approach[0][1:], self.pose[2],
                                              calibration_origin=self.approach[0][1:])
                self.send(wheels); return
            # Common approach clock: starts when the planner's start stamp has passed AND all three
            # robots are calibrated, so no fixed start delay has to be waited out.
            self.shared.add(self.shared.calibrated, self.robot)
            if not self._all(self.shared.calibrated):
                self.send((0.0, 0.0, 0.0)); return
            with self.shared.lock:
                if self.shared.approach_start is None:
                    ready = self.get_clock().now() + Duration(seconds=START_MARGIN_S)
                    self.shared.approach_start = ready if ready > self.approach_start else self.approach_start
                clock_start = self.shared.approach_start
            elapsed = (self.get_clock().now() - clock_start).nanoseconds * 1e-9
            if elapsed < 0:
                self.send((0.0, 0.0, 0.0)); return
            t_query = max(0.0, elapsed + LEAD)
            target = position_at(self.approach, t_query)
            final = (self.approach[-1][1], self.approach[-1][2])
            ff = None
            if elapsed < self.approach[-1][0]:
                nxt = position_at(self.approach, t_query + 0.1)
                ff = ((nxt[0] - target[0]) / 0.1, (nxt[1] - target[1]) / 0.1)
            # Turn into the specified docking orientation during the final approach.
            wheels = self.controller.step(self.pose, target, DOCK_YAWS[self.robot], ff=ff)
            self.send(wheels)
            dist = math.dist(self.pose[:2], final)
            yaw_err = abs(wrap(DOCK_YAWS[self.robot] - self.pose[2]))
            # Near the end of the timed path, insist on a flush dock pose.
            near_end = elapsed >= max(0.0, self.approach[-1][0] - 0.4)
            tol = DOCK_TOL if near_end else GOAL_TOL
            late = elapsed >= self.approach[-1][0] + DOCK_GIVEUP_S
            if elapsed >= self.approach[-1][0]:
                self.get_logger().info(
                    f"{self.robot} docking: dist={dist*1000:.1f} mm (need {tol*1000:.0f}), "
                    f"yaw_err={math.degrees(yaw_err):.1f} deg", throttle_duration_sec=2.0)
            if elapsed >= self.approach[-1][0] and (dist <= tol or (late and dist <= GOAL_TOL)) and yaw_err <= YAW_TOL:
                self.settled += 1
            else:
                self.settled = 0
            if self.settled >= SETTLE_TICKS:
                self.send((0.0, 0.0, 0.0))
                self.dock_xy = final
                self.attach_nudge = 0.0
                self.settled = 0
                self.shared.add(self.shared.docked, self.robot)
                self.phase = "WAIT_ATTACH"
                self.get_logger().info(f"{self.robot} docked at ({final[0]:.3f},{final[1]:.3f})")
            return

        if self.phase == "WAIT_ATTACH":
            # Hold / micro-correct the dock pose so the solenoid stays flush while
            # the other two finish docking; only attach once all three are ready.
            hold = self._dock_hold_xy()
            wheels = self.controller.step(self.pose, hold, DOCK_YAWS[self.robot])
            self.send(wheels)
            if not self._all(self.shared.docked):
                self.get_logger().info(f"{self.robot} waiting for the other robots to dock", throttle_duration_sec=3.0)
            elif not self.attach_cli.service_is_ready():
                self.get_logger().warning(f"{self.robot}: {self.attach_cli.srv_name} service not available", throttle_duration_sec=3.0)
            if self._all(self.shared.docked) and now_s >= self.retry_at:
                self.request_attach()
            if self.robot in self.shared.attached:
                self.settled = 0
                self.phase = "WAIT_CARRY"
            return

        if self.phase == "WAIT_CARRY":
            # Stay glued to the dock offset until the shared carry clock starts.
            hold = self._dock_hold_xy()
            wheels = self.controller.step(self.pose, hold, DOCK_YAWS[self.robot])
            self.send(wheels)
            self._set_carry_start_if_ready()
            if self.carry is not None and self.shared.carry_start is not None:
                self.settled = 0
                self.phase = "CARRY"
            return

        if self.phase == "CARRY":
            self._set_carry_start_if_ready()
            if self.carry is None or self.shared.carry_start is None:
                self.send((0.0, 0.0, 0.0)); return
            elapsed = (self.get_clock().now() - self.shared.carry_start).nanoseconds * 1e-9
            payload_target = position_at(self.carry, elapsed + LEAD)
            slot = SLOTS[self.robot]
            target = (payload_target[0] + slot[0], payload_target[1] + slot[1])
            nxt = position_at(self.carry, elapsed + LEAD + 0.1)
            ff = ((nxt[0] - payload_target[0]) / 0.1, (nxt[1] - payload_target[1]) / 0.1)
            wheels = self.controller.step(self.pose, target, DOCK_YAWS[self.robot], ff=ff)
            self.send(wheels)
            self.get_logger().info(
                f"{self.robot} carrying: t={elapsed:.1f}s err={math.dist(self.pose[:2], target)*1000:.0f} mm",
                throttle_duration_sec=2.0)
            payload_end = (self.carry[-1][1], self.carry[-1][2])
            final_robot = (payload_end[0] + slot[0], payload_end[1] + slot[1])
            if elapsed >= self.carry[-1][0] and math.dist(self.pose[:2], final_robot) <= GOAL_TOL:
                self.settled += 1
            else:
                self.settled = 0
            if self.settled >= SETTLE_TICKS:
                self.send((0.0, 0.0, 0.0))
                self.settled = 0
                self.shared.add(self.shared.carry_arrived, self.robot)
                self.phase = "WAIT_DETACH"
            return

        if self.phase == "WAIT_DETACH":
            self.send((0.0, 0.0, 0.0))
            # Keep the whole formation attached until every robot is settled at
            # the destination; otherwise an early detachment can drag the crate.
            if (self._all(self.shared.attached) and
                    self._all(self.shared.carry_arrived) and now_s >= self.retry_at):
                self.request_detach()
            if self.robot in self.shared.detached:
                self.settled = 0
                self.phase = "WAIT_RETREAT"
            return

        if self.phase == "WAIT_RETREAT":
            self.send((0.0, 0.0, 0.0))
            if self._all(self.shared.detached):
                with self.shared.lock:
                    if not self.shared.detached_log:
                        self.get_logger().info("all three let go of payload_gamma")
                        self.shared.detached_log = True
                slot = SLOTS[self.robot]
                self.back_target = (DESTINATION[0] + 1.75 * slot[0],
                                    DESTINATION[1] + 1.75 * slot[1])
                self.settled = 0
                self.phase = "RETREAT"
            return

        if self.phase == "RETREAT":
            wheels = self.controller.step(self.pose, self.back_target, DOCK_YAWS[self.robot])
            self.send(wheels)
            if math.dist(self.pose[:2], self.back_target) <= GOAL_TOL:
                self.settled += 1
            else:
                self.settled = 0
            if self.settled >= SETTLE_TICKS:
                self.send((0.0, 0.0, 0.0))
                self.settled = 0
                self.shared.add(self.shared.retreated, self.robot)
                self.phase = "DONE"
            return

        if self.phase == "DONE":
            self.send((0.0, 0.0, 0.0))
            if self._all(self.shared.retreated):
                with self.shared.lock:
                    if not self.shared.complete_log:
                        self.get_logger().info("task 3B complete")
                        self.shared.complete_log = True


def main():
    rclpy.init()
    shared = SharedState()
    nodes = [RobotFollower(robot, shared) for robot in ROBOTS]
    executor = MultiThreadedExecutor(num_threads=6)
    for node in nodes:
        executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for node in nodes:
            try:
                node.send((0.0, 0.0, 0.0))
            except Exception:
                pass
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()