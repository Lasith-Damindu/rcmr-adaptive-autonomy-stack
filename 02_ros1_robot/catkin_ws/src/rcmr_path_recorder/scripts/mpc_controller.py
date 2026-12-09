#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import numpy as np
import csv
import os
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from tf.transformations import euler_from_quaternion

# Configuration
DRIVE_TOPIC = '/cmd_vel'
ODOM_TOPIC = '/odom'
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
FILENAME = os.path.join(SCRIPT_DIR, 'raceline.csv')

DT = 0.1
# 10-step horizon gives a 1.0 second lookahead
HORIZON = 10

MAX_SPEED = 1.0
MAX_STEER = 0.6

class SimpleMPC:
    def __init__(self):
        rospy.init_node('simple_mpc')

        self.waypoints = self.load_waypoints(FILENAME)
        if self.waypoints is None:
            return

        self.state = np.zeros(4)  # [x, y, v, yaw]
        self.odom_received = False

        self.pub = rospy.Publisher(DRIVE_TOPIC, Twist, queue_size=1)
        rospy.Subscriber(ODOM_TOPIC, Odometry, self.odom_cb)

        rospy.Timer(rospy.Duration(DT), self.control_loop)

        rospy.loginfo("Simple MPC Started")

    def load_waypoints(self, path):
        try:
            pts = []
            with open(path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    pts.append([float(row['x']), float(row['y']), float(row['yaw'])])
            return np.array(pts)
        except Exception as e:
            rospy.logerr("CSV Error: %s" % str(e))
            return None

    def odom_cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        v = np.sqrt(msg.twist.twist.linear.x**2 + msg.twist.twist.linear.y**2)

        q = msg.pose.pose.orientation
        (_, _, yaw) = euler_from_quaternion([q.x, q.y, q.z, q.w])

        self.state = np.array([x, y, v, yaw])
        self.odom_received = True

    def simulate(self, state, v_cmd, w_cmd):
        x, y, v, yaw = state

        v = v_cmd
        yaw = yaw + w_cmd * DT

        # Normalize simulated yaw to [-pi, pi] to prevent math errors
        yaw = (yaw + np.pi) % (2 * np.pi) - np.pi

        x = x + v * np.cos(yaw) * DT
        y = y + v * np.sin(yaw) * DT

        return np.array([x, y, v, yaw])

    def compute_cost(self, traj, ref):
        cost = 0.0
        for i in range(len(traj)):
            dx = traj[i][0] - ref[i][0]
            dy = traj[i][1] - ref[i][1]

            # Normalize yaw difference to [-pi, pi]
            dyaw = traj[i][3] - ref[i][2]
            dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi

            # Calculate cost (weights can be adjusted if needed)
            cost += (dx * dx) + (dy * dy) + 0.5 * (dyaw * dyaw)

        return cost

    def control_loop(self, event):
        if not self.odom_received:
            return

        # Find nearest waypoint
        dists = np.linalg.norm(self.waypoints[:, :2] - self.state[:2], axis=1)
        nearest = np.argmin(dists)

        # Build reference horizon
        ref = []
        for i in range(HORIZON):
            idx = (nearest + i) % len(self.waypoints)
            ref.append(self.waypoints[idx])
        ref = np.array(ref)

        best_cost = float('inf')
        best_v = 0.0
        best_w = 0.0

        # Try different control samples
        for v in np.linspace(0.2, MAX_SPEED, 5):
            for w in np.linspace(-MAX_STEER, MAX_STEER, 7):

                temp_state = np.copy(self.state)
                traj = []

                for t in range(HORIZON):
                    temp_state = self.simulate(temp_state, v, w)
                    traj.append(temp_state)

                cost = self.compute_cost(traj, ref)

                if cost < best_cost:
                    best_cost = cost
                    best_v = v
                    best_w = w

        # Publish best command
        cmd = Twist()
        cmd.linear.x = best_v
        cmd.angular.z = best_w

        self.pub.publish(cmd)

if __name__ == '__main__':
    try:
        SimpleMPC()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
