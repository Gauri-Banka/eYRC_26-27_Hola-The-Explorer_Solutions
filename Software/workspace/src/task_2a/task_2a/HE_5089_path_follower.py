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
*  This script is to implement Task 2A of Hola The Explorer (HE) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

# Team ID:          [ 5089 ]
# Author List:      [ Haripriya , Gauri Banka ]
# Filename:         path_follower.py
# Functions:        [ Add every extra helper function you write to this list ]
# Global variables: [ Add every extra global variable you declare to this list ]


############################ WHAT YOU HAVE TO DO ##############################
#
#  Drive r1, r2 and r3 AT THE SAME TIME, each in a straight line to its goal
#  in GOALS, holding its starting heading, and park it there.
#
#   1. Paste in your Task 1B / 1C code   (body_velocity_to_wheel_speeds, ...)
#   2. Write wrap(), to_body() and the GoToPoint PID controller
#   3. Complete RobotNode                (main() runs one per robot)
#
#  Frame (/rN/odom): origin at the arena's TOP-LEFT corner, x right, y DOWN,
#  metres. Yaw 0 along +x, growing clockwise; the robots start at -pi/2.
#
#  Run:  ros2 launch hb_description task2a.launch.py
#        ros2 run task_2a path_follower
#
###############################################################################

import math
from turtle import distance

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray

################# ADD EXTRA IMPORTS / GLOBALS HERE ############

###############################################################


# ----------------------------------------------------- arena (given, do not edit)
ARENA_SIZE = 2.4384           # m, the floor is square
ROBOT_RADIUS = 0.084          # m

START = {"r1": (0.8969, 2.2616),
         "r2": (1.2192, 2.2616),
         "r3": (1.5415, 2.2616)}
GOALS = {"r1": (0.6692, 0.8692),
         "r2": (1.2192, 0.6692),
         "r3": (1.7692, 0.8692)}
ORDER = ("r1", "r2", "r3")    # one node per robot

# ----------------------------------------------------- yours to set
CONTROL_HZ = 30.0             # how often tick() runs
GOAL_TOLERANCE = 0.025        # m, how close counts as "at the goal"
SETTLE_TICKS = 8              # ticks in a row inside GOAL_TOLERANCE = arrived

# ----------------------------------------------------- robot (same as Task 1B)
WHEEL_RADIUS_M = 0.0255       # m
CHASSIS_RADIUS_M = 0.06412    # m, chassis centre to each wheel's axle
WHEEL_ANGLES_RAD = np.radians([150.0, 30.0, 270.0])  # [left, right, back]
IK_MATRIX = np.column_stack((np.cos(WHEEL_ANGLES_RAD),
                             np.sin(WHEEL_ANGLES_RAD),
                             np.full(3, CHASSIS_RADIUS_M))) / WHEEL_RADIUS_M
_BODY_TO_WHEEL = IK_MATRIX
_CTRL_LIMIT = 30.0            # rad/s, the wheels' ctrlrange in the robot's MJCF:
                              # faster commands are clamped by the simulation


##################### FROM TASK 1B / 1C #######################

def body_velocity_to_wheel_speeds(vx, vy, w):
    """Body twist (vx, vy, w) -> wheel speeds [left, right, back], rad/s."""
    ##############  ADD YOUR CODE HERE  ##############
    # v_drive_i = vx cos α_i + vy sin α_i + R w  (axle radial ⇒ rot term = +R w)
    body = np.array([vx, vy, w], dtype=float)
    ik = np.column_stack(
        (
            np.cos(WHEEL_ANGLES_RAD),
            np.sin(WHEEL_ANGLES_RAD),
            np.full(3, CHASSIS_RADIUS_M),
        )
    )
    return (ik @ body) / WHEEL_RADIUS_M
    ##################################################


def body_to_wheels(vx, vy, wz):
    """Like body_velocity_to_wheel_speeds(), but kept inside +/-_CTRL_LIMIT.
    Returns a list."""
    ##############  ADD YOUR CODE HERE  ##############
    """Body-frame (vx, vy, wz) -> wheel angular velocities [left, right, back]."""
    wheels = _BODY_TO_WHEEL @ np.array([vx, -vy, wz], dtype=float)
    return np.clip(wheels, -_CTRL_LIMIT, _CTRL_LIMIT).tolist()
    ##################################################


def yaw_from_quat(w, x, y, z):
    """Quaternion -> yaw, radians."""
    ##############  ADD YOUR CODE HERE  ##############
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)
    ##################################################


######################### NEW IN 2A ###########################

def wrap(a):
    """Angle -> the same angle in (-pi, pi]. 350 degrees becomes -10."""
    ##############  ADD YOUR CODE HERE  ##############
    wrapped = (a + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if math.isclose(wrapped, -math.pi) else wrapped
    ##################################################


def to_body(vx_a, vy_a, yaw):
    """Arena-frame velocity -> body-frame velocity (vx, vy).
    Check: at yaw = -pi/2 (facing up), arena (0, -v) must give body (v, 0)."""
    ##############  ADD YOUR CODE HERE  ##############
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx_a + s * vy_a, -s * vx_a + c * vy_a
    ##################################################


def frame_check(x, y, size=ARENA_SIZE):
    """Given. A complaint if (x, y) is not in the /odom frame, else None."""
    if not (0.0 <= x <= size and 0.0 <= y <= size):
        return ("odom pose (%.3f, %.3f) is outside 0..%.4f: this code works "
                "in the top-left-origin arena frame, not MuJoCo's "
                "centre-origin one" % (x, y, size))
    return None


class GoToPoint:
    """PID controller: drive one robot straight at a point, holding a fixed yaw.
    One instance per robot -- the PID terms keep state between steps."""

    def __init__(self, v_max=0.0, w_max=0.0, kp=0.0, ki=0.0, kd=0.0,
                 kyaw=0.0, kiyaw=0.0, kdyaw=0.0, tol=0.0, dt=0.0):
        self.v_max, self.w_max = v_max, w_max            # m/s, rad/s caps
        self.kp, self.ki, self.kd = kp, ki, kd           # position PID
        self.kyaw, self.kiyaw, self.kdyaw = kyaw, kiyaw, kdyaw   # yaw PID
        self.tol = tol                                   # m, stop inside this
        self.dt = dt                                     # s, 1 / CONTROL_HZ
        ##############  ADD YOUR CODE HERE  ##############
        self.int_x = 0.0
        self.int_y = 0.0
        self.int_yaw = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_yaw = 0.0
        self.max_integral = 0.5
        ##################################################

    def step(self, pose, target, hold_yaw):
        """pose (x, y, yaw), target (x, y), hold_yaw -> (wheels, distance)."""
        ##############  ADD YOUR CODE HERE  ##############
        x, y, yaw = pose
        tx, ty = target
        ex, ey = tx - x, ty - y
        distance = math.hypot(ex, ey)
        dt = max(self.dt, 1e-6)

        if distance <= self.tol:
            vx_a = vy_a = 0.0
            self.int_x = self.int_y = 0.0
        else:
            self.int_x = float(np.clip(self.int_x + ex * dt,
                                       -self.max_integral, self.max_integral))
            self.int_y = float(np.clip(self.int_y + ey * dt,
                                       -self.max_integral, self.max_integral))
            dex = (ex - self.prev_x) / dt
            dey = (ey - self.prev_y) / dt
            vx_a = self.kp * ex + self.ki * self.int_x + self.kd * dex
            vy_a = self.kp * ey + self.ki * self.int_y + self.kd * dey
            speed = math.hypot(vx_a, vy_a)
            if speed > self.v_max and speed > 0.0:
                scale = self.v_max / speed
                vx_a *= scale
                vy_a *= scale

        eyaw = wrap(hold_yaw - yaw)
        self.int_yaw = float(np.clip(self.int_yaw + eyaw * dt,
                                     -self.max_integral, self.max_integral))
        deyaw = wrap(eyaw - self.prev_yaw) / dt
        wz = 0.0#(self.kyaw * eyaw + self.kiyaw * self.int_yaw + self.kdyaw * deyaw)
        wz = float(np.clip(wz, -self.w_max, self.w_max))

        self.prev_x, self.prev_y, self.prev_yaw = ex, ey, eyaw
        vx_b, vy_b = to_body(vx_a, vy_a, yaw)
        wheels  = body_to_wheels(vx_b, vy_b, wz)
        self._debug_count = getattr(self, "_debug_count", 0) + 1
        if self._debug_count % 30 == 0:
            print(
                print(
                        f"{self._debug_count}: "
                        f"pose=({x:.3f},{y:.3f}), "
                        f"target=({tx:.3f},{ty:.3f}), "
                        f"yaw={yaw:.3f}, "
                        f"arena_v=({vx_a:.3f},{vy_a:.3f}), "
                        f"body_v=({vx_b:.3f},{vy_b:.3f}), "
                        f"wheels={[round(w, 2) for w in wheels]}"
)
            )

            
        return[-w for w in wheels], distance
    #     ##################################################

######################### ONE NODE PER ROBOT ##################

class RobotNode(Node):
    """Drives one robot to GOALS[robot]. Nodes: task_2a_r1, _r2, _r3.
    No robot moves until all three are in `ready`, so they start together."""

    def __init__(self, robot, ready, on_arrival):
        super().__init__(f"task_2a_{robot}")
        self.robot = robot
        self.ready = ready            # shared by the three nodes
        self.on_arrival = on_arrival  # call once: on_arrival(robot, seconds)

        self.pose = None              # (x, y, yaw) from /<robot>/odom
        self.hold_yaw = None          # yaw on the first odom message
        self.settled = 0
        self.arrived = False
        self.t_start = None
        ##############  ADD YOUR CODE HERE  ##############
        self.sub = self.create_subscription(
            Odometry, f"/{robot}/odom", self.odom_cb, 10)
        self.pub = self.create_publisher(
            Float64MultiArray, f"/{robot}/wheel_commands", 10)
        self.ctl = GoToPoint(
            v_max=0.22, w_max=1.5,
            kp=1.6, ki=0.02, kd=0.03,
            kyaw=2.0, kiyaw=0.01, kdyaw=0.04,
            tol=GOAL_TOLERANCE, dt=1.0 / CONTROL_HZ)
        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.tick)
        ##################################################

    def odom_cb(self, msg):
        ##############  ADD YOUR CODE HERE  ##############
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        x, y = float(p.x), float(p.y)
        yaw = wrap(yaw_from_quat(float(q.w), float(q.x), float(q.y), float(q.z)))
        self.pose = (x, y, yaw)
        if self.hold_yaw is None:
            self.hold_yaw = yaw
            complaint = frame_check(x, y)
            if complaint:
                self.get_logger().error(complaint)
            self.ready.add(self.robot)
        ##################################################

    def send(self, wheels):
        self.pub.publish(Float64MultiArray(data=[float(w) for w in wheels]))

    def tick(self):
        if len(self.ready) < len(ORDER):
            return                                   # wait for every robot's odom
        if self.t_start is None:
            self.t_start = self.get_clock().now()
        ##############  ADD YOUR CODE HERE  ##############
        if self.arrived:
            self.send((0.0, 0.0, 0.0))
            return

        wheels, distance = self.ctl.step(self.pose, GOALS[self.robot], self.hold_yaw)
        self.send(wheels)

        if distance <= GOAL_TOLERANCE:
            self.settled += 1
        else:
            self.settled = 0

        if self.settled >= SETTLE_TICKS:
            self.arrived = True

            elapsed = (self.get_clock().now() - self.t_start).nanoseconds / 1e9

            self.get_logger().info(f"{self.robot} reached its goal" f"({distance *1000.0:.1f} mm out)")

            self.send((0.0, 0.0, 0.0))
            self.on_arrival(self.robot, elapsed)

        ##################################################


def main():
    """Given. One RobotNode per robot; logs "task 2A complete" at the end."""
    rclpy.init()
    ready = set()
    arrived = {}

    def on_arrival(robot, t):
        arrived[robot] = t
        if len(arrived) == len(ORDER):
            nodes[0].get_logger().info("task 2A complete in %.1fs" % max(arrived.values()))

    nodes = [RobotNode(r, ready, on_arrival) for r in ORDER]
    executor = MultiThreadedExecutor(num_threads=len(ORDER))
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
            except Exception:                    # no publisher yet, or Ctrl+C took the context down
                pass
            n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
