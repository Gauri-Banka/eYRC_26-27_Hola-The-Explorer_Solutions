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

# Team ID:          [5089]
# Author List:      [ Gauri Banka,Haripriya ]
# Filename:         path_follower.py
# Functions:        body_velocity_to_wheel_speeds, body_to_wheels, yaw_from_quat, wrap,
#                   to_body, GoToPoint (with self-calibration), path_to_traj
# Global variables: CAL_SPEED, CAL_STEPS, CAL_OVERRIDE, CATCH_LOOK


############################ WHAT YOU HAVE TO DO ##############################
#
#  Drive r2 along the timed path on /r2/plan, stopping on each goal.
#
#   1. Paste in your Task 2A code      (the FROM TASK 2A section)
#   2. Write path_to_traj()            (the inverse of to_path_msg())
#
#  RobotNode is given: after the path's start time it aims your GoToPoint at
#  where the path says the robot should be, and holds it on each goal.
#
#  Run:  ros2 launch hb_description task2b.launch.py
#        ros2 run task_2b path_planner
#        ros2 run task_2b path_follower
#
###############################################################################

import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64MultiArray

################# ADD EXTRA IMPORTS / GLOBALS HERE ############

# The robot may move in a different direction than we command (rotated and/or
# mirrored, because the arena frame has y pointing DOWN). So at the very start
# GoToPoint pushes the robot gently in two directions, watches where it really
# goes, and corrects every later command. It prints one "CALIBRATION" line.
CAL_SPEED = 0.05        # m/s, gentle test push
CAL_STEPS = 25          # control steps per test push (25 steps = 0.5 s)

# After you have seen the CALIBRATION line once, you can skip the test push:
#   CAL_OVERRIDE = (angle_in_degrees, mirrored)    e.g. (180.0, False)
CAL_OVERRIDE = None

# While the test push runs the path keeps moving, so the robot starts behind it.
# To catch up WITHOUT cutting corners it follows the points the path passed
# (the "trail"), always aiming CATCH_LOOK metres ahead of itself along it.
CATCH_LOOK = 0.07       # m

###############################################################


# ----------------------------------------------------- follower (given)
ROBOTS = ("r2",)              # one node per robot
CONTROL_HZ = 50.0
GOAL_TOLERANCE = 0.020        # m, "on the goal"
LEAD = 0.12                   # s, aim this far ahead on the path
MIN_STOP = 0.5                # s, a pause this long in a path is a goal
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

# ----------------------------------------------------- robot (same as Task 1B)
WHEEL_RADIUS_M = 0.0255       # m
CHASSIS_RADIUS_M = 0.06412    # m, chassis centre to each wheel's axle
WHEEL_ANGLES_RAD = np.radians([90.0, 210.0, 330.0])   # from Task 2A
# wheel i: phi_dot_i = (-sin(a_i)*vx + cos(a_i)*vy + R*w) / r   (body frame)
IK_MATRIX = np.array([[-math.sin(a), math.cos(a), CHASSIS_RADIUS_M]
                      for a in WHEEL_ANGLES_RAD]) / WHEEL_RADIUS_M      # from Task 2A
_CTRL_LIMIT = 30.0            # rad/s, the wheels' ctrlrange in the robot's MJCF:
                              # faster commands are clamped by the simulation


######################### FROM TASK 2A ########################
## Paste your Task 2A functions and GoToPoint here, unchanged.##
###############################################################

##############  ADD YOUR CODE HERE  ##############

def body_velocity_to_wheel_speeds(vx, vy, w):
    """Body velocity (m/s, m/s, rad/s) -> three wheel speeds (rad/s)."""
    s = IK_MATRIX @ np.array([vx, vy, w], dtype=float)
    return tuple(float(v) for v in s)


def body_to_wheels(vx, vy, wz):
    """Same, but scaled down together if any wheel would exceed _CTRL_LIMIT."""
    s = np.array(body_velocity_to_wheel_speeds(vx, vy, wz))
    m = float(np.max(np.abs(s)))
    if m > _CTRL_LIMIT:
        s = s * (_CTRL_LIMIT / m)
    return tuple(float(v) for v in s)


def yaw_from_quat(w, x, y, z):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def to_body(vx_a, vy_a, yaw):
    """World-frame (arena) velocity -> body-frame velocity."""
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx_a + s * vy_a, -s * vx_a + c * vy_a


class GoToPoint:
    """From Task 2A. RobotNode creates it as
    GoToPoint(v_max=0.30, tol=0.012, dt=1.0 / CONTROL_HZ), so make your TUNED
    gains the defaults -- zero gains do nothing.

    Extra: a short self-calibration at the start learns how the robot's real
    motion is rotated / mirrored compared with the command, and undoes it."""

    def __init__(self, v_max=0.30, w_max=2.0, kp=8.0, ki=0.3, kd=0.15,
                 kyaw=3.0, kiyaw=0.0, kdyaw=0.1, tol=0.012, dt=0.02):
        self.v_max, self.w_max = v_max, w_max
        self.kp, self.ki, self.kd = kp, ki, kd
        self.kyaw, self.kiyaw, self.kdyaw = kyaw, kiyaw, kdyaw
        self.tol, self.dt = tol, dt
        self.i = np.zeros(2)            # position integral (m*s)
        self.prev = None                # last position error
        self.iyaw, self.prev_yaw = 0.0, None
        # calibration state
        self.q_inv = np.eye(2)          # undoes the robot's rotation / mirror
        self.cal_done = CAL_OVERRIDE is not None
        if CAL_OVERRIDE is not None:
            self.q_inv = self._q_from(*CAL_OVERRIDE).T
        self.cal_k = 0
        self.cal_d = None
        self.cal_mid = None
        self.cal_obs = []
        self.trail = []                 # path points passed during the test push
        self.catching = False

    @staticmethod
    def _q_from(angle_deg, mirrored):
        a = math.radians(angle_deg)
        r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return r @ np.diag([1.0, -1.0 if mirrored else 1.0])

    def _calibrate(self, pose, target, hold_yaw):
        """Two gentle pushes (toward the target, then sideways). Returns wheels."""
        x, y, yaw = pose
        p = np.array([x, y], dtype=float)
        n = CAL_STEPS
        if self.cal_k == 0:
            e = np.array([target[0] - x, target[1] - y], dtype=float)
            dist = float(np.hypot(e[0], e[1]))
            d = e / dist if dist > 1e-3 else np.array([0.0, -1.0])
            self.cal_d = [d, np.array([-d[1], d[0]])]
        self.trail.append(np.array([target[0], target[1]], dtype=float))
        probe, j = divmod(self.cal_k, n)
        if j == n // 2:
            self.cal_mid = p.copy()
        if j == n - 1 and self.cal_mid is not None:
            # speed measured over the second half of the push (robot is up to speed)
            self.cal_obs.append((p - self.cal_mid) / ((n - 1 - n // 2) * self.dt))

        v = CAL_SPEED * self.cal_d[min(probe, 1)]
        eyaw = wrap(hold_yaw - yaw)
        w = max(-self.w_max, min(self.w_max, self.kyaw * eyaw))
        vx, vy = to_body(float(v[0]), float(v[1]), yaw)
        wheels = body_to_wheels(vx, vy, w)

        self.cal_k += 1
        if self.cal_k >= 2 * n:
            self._finish_calibration()
            return body_to_wheels(0.0, 0.0, 0.0)
        return wheels

    def _finish_calibration(self):
        q = np.eye(2)
        ok = len(self.cal_obs) == 2
        if ok:
            speeds = [float(np.hypot(o[0], o[1])) for o in self.cal_obs]
            ok = min(speeds) > 0.015
        if ok:
            c = CAL_SPEED * np.column_stack(self.cal_d)       # what we commanded
            o = np.column_stack(self.cal_obs)                  # what really happened
            m = o @ np.linalg.inv(c)
            u, _, vt = np.linalg.svd(m)
            q = u @ vt                                         # keep only rotation / mirror
            angle = math.degrees(math.atan2(q[1, 0], q[0, 0]))
            mirrored = bool(np.linalg.det(q) < 0)
            print("CALIBRATION: robot moves %.0f deg away from the command, mirrored=%s "
                  "-> to skip the test push set CAL_OVERRIDE = (%.0f, %s)"
                  % (angle, mirrored, round(angle), mirrored), flush=True)
        else:
            print("CALIBRATION: robot barely moved, using no correction "
                  "(is the follower running late or the sim paused?)", flush=True)
        self.q_inv = q.T
        self.cal_done = True
        self.catching = len(self.trail) > 1
        # forget what the PID saw during the test pushes
        self.i[:] = 0.0
        self.prev = None
        self.iyaw, self.prev_yaw = 0.0, None

    def step(self, pose, target, hold_yaw):
        """pose=(x, y, yaw), target=(x, y) -> (wheel speeds, within tol?)."""
        if not self.cal_done:
            return self._calibrate(pose, target, hold_yaw), False

        x, y, yaw = pose

        # still behind the path after the test push? follow the trail, not a shortcut
        if self.catching:
            live = np.array([target[0], target[1]], dtype=float)
            self.trail.append(live)
            here = np.array([x, y], dtype=float)
            while len(self.trail) > 1 and float(np.hypot(*(self.trail[0] - here))) < CATCH_LOOK:
                self.trail.pop(0)
            if len(self.trail) <= 1 or float(np.hypot(*(self.trail[0] - live))) < CATCH_LOOK:
                self.catching, self.trail = False, []          # caught up
            else:
                target = (float(self.trail[0][0]), float(self.trail[0][1]))

        e = np.array([target[0] - x, target[1] - y], dtype=float)
        dist = float(np.hypot(e[0], e[1]))

        # position PID, in the arena frame
        self.i += e * self.dt
        if self.ki > 0:
            lim = 0.1 / self.ki         # integral term never contributes more than 0.1 m/s
            self.i = np.clip(self.i, -lim, lim)
        de = (e - self.prev) / self.dt if self.prev is not None else np.zeros(2)
        self.prev = e
        v = self.kp * e + self.ki * self.i + self.kd * de
        if dist < self.tol:             # on target: stop translating, drop the integral
            v = np.zeros(2)
            self.i[:] = 0.0
        speed = float(np.hypot(v[0], v[1]))
        if speed > self.v_max:
            v = v * (self.v_max / speed)

        # undo the robot's measured rotation / mirror so it really goes where v points
        v = self.q_inv @ v

        # heading PID: hold the starting yaw
        eyaw = wrap(hold_yaw - yaw)
        self.iyaw = max(-1.0, min(1.0, self.iyaw + eyaw * self.dt))
        dyaw = (eyaw - self.prev_yaw) / self.dt if self.prev_yaw is not None else 0.0
        self.prev_yaw = eyaw
        w = self.kyaw * eyaw + self.kiyaw * self.iyaw + self.kdyaw * dyaw
        w = max(-self.w_max, min(self.w_max, w))

        vx, vy = to_body(float(v[0]), float(v[1]), yaw)
        return body_to_wheels(vx, vy, w), dist < self.tol

##################################################


######################### PATH ################################

def path_to_traj(msg):
    """nav_msgs/Path -> [(t, x, y), ...], t = pose stamp - path stamp, in s."""
    ##############  ADD YOUR CODE HERE  ##############
    # TODO: Time.from_msg(stamp) gives a Time; (Time - Time).nanoseconds * 1e-9
    t0 = Time.from_msg(msg.header.stamp)
    return [((Time.from_msg(p.header.stamp) - t0).nanoseconds * 1e-9,
             p.pose.position.x, p.pose.position.y) for p in msg.poses]
    ##################################################


def stops_in(traj):
    """Given. Goals on a timed path: [(arrive, leave, x, y), ...], in s.
    A goal is a pause of at least MIN_STOP, or the end; the last is never left."""
    stops = [(t0, t1, x1, y1) for (t0, x0, y0), (t1, x1, y1) in zip(traj, traj[1:])
             if (x0, y0) == (x1, y1) and t1 - t0 >= MIN_STOP]
    if not stops or stops[-1][2:] != traj[-1][1:]:
        stops.append((traj[-1][0], traj[-1][0], *traj[-1][1:]))
    arrive, _, x, y = stops[-1]
    stops[-1] = (arrive, math.inf, x, y)
    return stops


def position_at(traj, t):
    """Given. Where the path says the robot should be at time t."""
    if t <= traj[0][0]:
        return traj[0][1:]
    for (t0, x0, y0), (t1, x1, y1) in zip(traj, traj[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
    return traj[-1][1:]


######################### NODE (given) ########################

class RobotNode(Node):
    """Drives one robot along its /rN/plan. Node: task_2b_r2."""

    def __init__(self, robot, on_arrival):
        super().__init__(f"task_2b_{robot}")
        self.robot, self.on_arrival = robot, on_arrival
        self.pose = self.hold_yaw = self.traj = self.start = None
        self.stops, self.reached, self.arrived = [], 0, False
        self.held = 0.0                         # s the path clock has been held on a goal
        self.create_subscription(Odometry, f"/{robot}/odom", self.on_odom, 10)
        self.create_subscription(Path, f"/{robot}/plan", self.on_path, LATCHED)
        self.pub = self.create_publisher(Float64MultiArray, f"/{robot}/wheel_commands", 10)
        self.ctl = GoToPoint(v_max=0.30, tol=0.012, dt=1.0 / CONTROL_HZ)
        self.create_timer(1.0 / CONTROL_HZ, self.tick)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose = (p.x, p.y, yaw_from_quat(q.w, q.x, q.y, q.z))
        if self.hold_yaw is None:
            self.hold_yaw = self.pose[2]        # keep the starting heading throughout

    def on_path(self, msg):
        if self.traj is None and msg.poses:
            self.traj = path_to_traj(msg)
            self.stops = stops_in(self.traj)
            self.start = Time.from_msg(msg.header.stamp)
            self.get_logger().info("got my path: %d poses, arrive at t=%.1f s"
                                   % (len(msg.poses), self.traj[-1][0]))

    def send(self, wheels):
        self.pub.publish(Float64MultiArray(data=[float(w) for w in wheels]))

    def tick(self):
        if self.traj is None or self.pose is None or self.arrived:
            self.send((0.0, 0.0, 0.0))
            return
        now = (self.get_clock().now() - self.start).nanoseconds * 1e-9
        if now < 0:                             # not the start time yet
            self.send((0.0, 0.0, 0.0))
            return
        t = now - self.held                     # where on the path the robot should be
        arrive, leave, *goal = self.stops[self.reached]
        to_go = math.dist(self.pose[:2], goal)
        which = "its goal" if len(self.stops) == 1 else "goal %d of %d" % (self.reached + 1, len(self.stops))
        if t >= arrive:                         # the path is waiting on this goal
            if to_go < GOAL_TOLERANCE:
                self.get_logger().info("%s reached %s (%.0f mm out) at t=%.1fs"
                                       % (self.robot, which, to_go * 1000, now))
                self.reached += 1
                if self.reached == len(self.stops):
                    self.arrived = True
                    self.send((0.0, 0.0, 0.0))
                    self.on_arrival(self.robot, now)
                    return
            elif t > leave:                     # the stop is over but the robot is not on
                self.held += t - leave          # the goal yet: hold the path clock until it is
                t = leave
        # on a stop, aim at the goal itself: LEAD would aim down the next leg
        target = goal if t >= arrive else position_at(self.traj, t + LEAD)
        wheels, _ = self.ctl.step(self.pose, target, self.hold_yaw)
        self.send(wheels)


def main():
    rclpy.init()
    arrived = {}

    def on_arrival(robot, t):
        arrived[robot] = t
        if len(arrived) == len(ROBOTS):
            nodes[0].get_logger().info("task 2B complete in %.1fs" % max(arrived.values()))

    nodes = [RobotNode(r, on_arrival) for r in ROBOTS]
    executor = MultiThreadedExecutor(num_threads=len(ROBOTS))
    for n in nodes:
        executor.add_node(n)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for n in nodes:
            try:
                n.send((0.0, 0.0, 0.0))          # leave nothing driving
            except Exception:
                pass
            n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
