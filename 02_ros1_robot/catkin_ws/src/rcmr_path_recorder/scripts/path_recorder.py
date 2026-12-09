#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import csv
import os
import math
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion

class PathRecorder:
    def __init__(self):
        rospy.init_node('path_recorder')

        self.file_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "raceline.csv"
        )

        self.file = open(self.file_path, 'w')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['x', 'y', 'yaw'])

        self.last_x = None
        self.last_y = None
        self.min_distance = 0.05  # 5 cm

        # Store the initial pose to offset everything to 0,0,0
        self.start_pose = None

        rospy.Subscriber('/odom', Odometry, self.odom_cb)

        rospy.loginfo("Path recording started...")
        rospy.loginfo("Saving to: %s" % self.file_path)

    def odom_cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        (_, _, yaw) = euler_from_quaternion([q.x, q.y, q.z, q.w])

        # If this is the very first point, set the origin
        if self.start_pose is None:
            self.start_pose = (x, y, yaw)
            self.save_point(0.0, 0.0, 0.0)
            return

        # Translate relative to start position
        dx = x - self.start_pose[0]
        dy = y - self.start_pose[1]

        # Rotate to align with start yaw
        local_x = dx * math.cos(-self.start_pose[2]) - dy * math.sin(-self.start_pose[2])
        local_y = dx * math.sin(-self.start_pose[2]) + dy * math.cos(-self.start_pose[2])

        # Calculate relative yaw and normalize to [-pi, pi]
        dyaw = yaw - self.start_pose[2]
        local_yaw = (dyaw + math.pi) % (2 * math.pi) - math.pi

        # Distance check based on local coordinates
        dist = math.sqrt((local_x - self.last_x)**2 + (local_y - self.last_y)**2)

        if dist > self.min_distance:
            self.save_point(local_x, local_y, local_yaw)

    def save_point(self, x, y, yaw):
        self.writer.writerow([x, y, yaw])
        self.last_x = x
        self.last_y = y
        rospy.loginfo("Saved: x=%.2f, y=%.2f, yaw=%.2f" % (x, y, yaw))

    def shutdown(self):
        # Force the final point to close the loop perfectly at 0,0,0
        rospy.loginfo("Closing the loop at 0,0,0...")
        self.writer.writerow([0.0, 0.0, 0.0])
        rospy.loginfo("Stopping recorder...")
        self.file.close()

if __name__ == '__main__':
    recorder = PathRecorder()
    rospy.on_shutdown(recorder.shutdown)
    rospy.spin()
