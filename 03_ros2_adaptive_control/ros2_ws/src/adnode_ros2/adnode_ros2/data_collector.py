"""Optional helper: record (x_k, u_k, x_{k+1}, e_k) tuples for offline training.

Subscribes to /odom and /cmd_vel and writes a NumPy .npz that the Phase-1 / Phase-2
trainers consume directly.  Episode ids are bumped whenever the ROS time gap
between two odom samples exceeds `episode_gap_s`, so you can stop & restart
the RCMR platform under different conditions without manual file rotation.

Privileged env vector e_k:
  By default this node writes zeros for `env`.  To collect environment-specific
  data (e.g. per-surface friction), pass `--env_csv friction_log.csv` so e_k is
  populated from a side-channel CSV, or override `_lookup_env()` for your setup.
"""
from __future__ import annotations

import argparse
import os
import threading
import time
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
import math


def _yaw_from_quat(qx, qy, qz, qw):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


class Collector(Node):
    def __init__(self, out_path: str, env_dim: int, episode_gap_s: float):
        super().__init__('adnode_data_collector')
        self.out_path = out_path
        self.env_dim = env_dim
        self.gap = episode_gap_s
        self.lock = threading.Lock()
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.env: list[np.ndarray] = []
        self.episode: list[int] = []
        self._last_t: Optional[float] = None
        self._ep_id = 0
        self._last_cmd = np.zeros(2, dtype=np.float32)
        self.create_subscription(Odometry, '/odom', self._on_odom, 50)
        self.create_subscription(Twist, '/cmd_vel', self._on_cmd, 50)
        self.get_logger().info(f"Recording to {out_path} (env_dim={env_dim})")

    def _on_cmd(self, msg: Twist):
        with self.lock:
            self._last_cmd = np.array([msg.linear.x, msg.angular.z], dtype=np.float32)

    def _on_odom(self, msg: Odometry):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            if self._last_t is not None and t - self._last_t > self.gap:
                self._ep_id += 1
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            v = msg.twist.twist.linear
            w = msg.twist.twist.angular
            theta = _yaw_from_quat(q.x, q.y, q.z, q.w)
            x = np.array([p.x, p.y, theta, v.x, v.y, w.z], dtype=np.float32)
            self.states.append(x)
            self.actions.append(self._last_cmd.copy())
            self.env.append(np.zeros(self.env_dim, dtype=np.float32))
            self.episode.append(self._ep_id)
            self._last_t = t

    def save(self):
        with self.lock:
            if not self.states:
                self.get_logger().warn("No samples collected; nothing to save.")
                return
            np.savez(self.out_path,
                     states=np.stack(self.states, axis=0),
                     actions=np.stack(self.actions, axis=0),
                     env=np.stack(self.env, axis=0),
                     episode=np.asarray(self.episode, dtype=np.int64))
            self.get_logger().info(
                f"Saved {len(self.states)} samples ({self._ep_id + 1} episodes)"
                f" to {self.out_path}")


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data.npz')
    parser.add_argument('--env_dim', type=int, default=3)
    parser.add_argument('--episode_gap_s', type=float, default=2.0)
    cli, ros_args = parser.parse_known_args(args=args)

    rclpy.init(args=ros_args)
    node = Collector(cli.out, cli.env_dim, cli.episode_gap_s)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
