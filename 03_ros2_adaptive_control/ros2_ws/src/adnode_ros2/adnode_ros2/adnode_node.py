"""ADNode ROS 2 node.

Pipeline (matches Fig. 2 of the AD-NODE paper, specialised for the RCMR platform):

    /odom (nav_msgs/Odometry)
        |
        v
    +---------------------+
    | State estimator     |   x_k = [x, y, theta, x_dot, y_dot, omega]
    +---------------------+
        |
        +-- HistoryBuffer (M-step sliding window of (x, u))
        |       |
        |       v
        |   +------------+
        |   | Adaptive h |  ->  z_tilde_k    (Phase-2 net)
        |   +------------+
        |       |
        |       v
        +-> +------------+      +-------------------+
            | StateNet f |  <-- | MPPIController    |  N samples, H horizon
            +------------+      +-------------------+
                                       |
                                       v
                                 /cmd_vel  (Twist)

    Replay buffer collects (x_k, u_k, x_{k+1}); a background OnlineLearner
    periodically updates the StateNet to adapt to drift / changed conditions.
"""
from __future__ import annotations

import csv
import math
import os
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import torch

from .buffers import HistoryBuffer, ReplayBuffer
from .dynamics import ADNodeDynamics, make_default_dynamics
from .models import ADNodeConfig, ADNodeModules
from .mppi import MPPIConfig, MPPIController
from .online_learner import OnlineLearner


def _euler_yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    """Yaw from a quaternion (no external tf2 dependency at runtime)."""
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


class ADNodeNode(Node):
    """rclpy node implementing AD-NODE + MPPI for differential-drive path tracking."""

    def __init__(self) -> None:
        super().__init__('adnode_controller')

        # ROS parameters
        # Topic / file
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('reference_csv',
                               os.path.expanduser('~/rcmr/raceline.csv'))
        self.declare_parameter('checkpoint_path', '')
        # Control loop
        self.declare_parameter('control_dt', 0.1)         # 10 Hz
        self.declare_parameter('lookahead', 15)           # waypoints to feed MPPI
        # AD-NODE / model
        self.declare_parameter('history_len', 20)         # M
        self.declare_parameter('latent_dim', 8)
        self.declare_parameter('env_dim', 3)
        self.declare_parameter('n_substeps', 4)           # Forward-Euler sub-steps per dt
        # MPPI
        self.declare_parameter('horizon', 15)             # H
        self.declare_parameter('num_samples', 256)        # N
        self.declare_parameter('lam', 1.0)
        self.declare_parameter('sigma_v', 0.25)
        self.declare_parameter('sigma_w', 0.5)
        self.declare_parameter('v_max', 1.0)
        self.declare_parameter('v_min', 0.0)
        self.declare_parameter('w_max', 1.5)
        self.declare_parameter('w_min', -1.5)
        self.declare_parameter('w_xy', 5.0)
        self.declare_parameter('w_yaw', 0.5)
        self.declare_parameter('w_v_pen', 0.05)
        self.declare_parameter('w_u_pen', 0.01)
        self.declare_parameter('w_terminal', 10.0)
        self.declare_parameter('v_ref', 0.4)
        self.declare_parameter('eps_explore', 0.0)
        # Online learning
        self.declare_parameter('online_learning', True)
        self.declare_parameter('online_lr', 1e-4)
        self.declare_parameter('online_batch', 64)
        self.declare_parameter('online_period_s', 0.5)
        self.declare_parameter('online_min_buffer', 256)
        self.declare_parameter('replay_capacity', 100_000)
        # Misc
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('publish_debug', True)

        device = str(self.get_parameter('device').value)

        # Reference path
        self.ref_path = self._load_reference_csv(
            str(self.get_parameter('reference_csv').value))
        if self.ref_path is None:
            self.get_logger().error("No reference path loaded; node will idle.")
        else:
            self.get_logger().info(
                f"Loaded reference path with {len(self.ref_path)} waypoints "
                f"from {self.get_parameter('reference_csv').value}")

        # Build AD-NODE
        cfg = ADNodeConfig(
            state_dim=6,
            ctrl_dim=2,
            env_dim=int(self.get_parameter('env_dim').value),
            latent_dim=int(self.get_parameter('latent_dim').value),
            history_len=int(self.get_parameter('history_len').value),
        )
        modules = ADNodeModules(cfg)
        ckpt = str(self.get_parameter('checkpoint_path').value)
        if ckpt and os.path.isfile(ckpt):
            try:
                state = torch.load(ckpt, map_location=device)
                modules.load_state_dict(state, strict=False)
                self.get_logger().info(f"Loaded AD-NODE weights from {ckpt}")
            except Exception as exc:
                self.get_logger().warn(
                    f"Failed to load checkpoint {ckpt}: {exc!r}.  Using random init.")
        else:
            self.get_logger().warn(
                "No checkpoint provided -- running with random weights.  "
                "Train Phase 1 + Phase 2 offline before relying on this in the real world.")

        self.dyn = ADNodeDynamics(
            modules,
            dt=float(self.get_parameter('control_dt').value),
            n_substeps=int(self.get_parameter('n_substeps').value),
            device=device,
        )

        # Buffers + online learner
        self.history = HistoryBuffer(cfg.history_len, cfg.state_dim, cfg.ctrl_dim)
        self.replay = ReplayBuffer(int(self.get_parameter('replay_capacity').value),
                                   cfg.state_dim, cfg.ctrl_dim)

        self.online: Optional[OnlineLearner] = None
        if bool(self.get_parameter('online_learning').value):
            self.online = OnlineLearner(
                self.dyn, self.replay,
                lr=float(self.get_parameter('online_lr').value),
                batch_size=int(self.get_parameter('online_batch').value),
                update_period_s=float(self.get_parameter('online_period_s').value),
                min_buffer_for_update=int(self.get_parameter('online_min_buffer').value),
                device=device,
            )
            self.online.start()
            self.get_logger().info("Online dynamics learner started.")

        # MPPI controller
        mcfg = MPPIConfig(
            horizon=int(self.get_parameter('horizon').value),
            num_samples=int(self.get_parameter('num_samples').value),
            lam=float(self.get_parameter('lam').value),
            sigma_v=float(self.get_parameter('sigma_v').value),
            sigma_w=float(self.get_parameter('sigma_w').value),
            v_max=float(self.get_parameter('v_max').value),
            v_min=float(self.get_parameter('v_min').value),
            w_max=float(self.get_parameter('w_max').value),
            w_min=float(self.get_parameter('w_min').value),
            w_xy=float(self.get_parameter('w_xy').value),
            w_yaw=float(self.get_parameter('w_yaw').value),
            w_v=float(self.get_parameter('w_v_pen').value),
            w_u=float(self.get_parameter('w_u_pen').value),
            w_terminal=float(self.get_parameter('w_terminal').value),
            v_ref=float(self.get_parameter('v_ref').value),
            eps_explore=float(self.get_parameter('eps_explore').value),
        )
        self.mppi = MPPIController(self.dyn, mcfg, device=device)

        # ROS I/O
        odom_topic = str(self.get_parameter('odom_topic').value)
        cmd_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 1)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        if bool(self.get_parameter('publish_debug').value):
            self.dbg_pub = self.create_publisher(Float32MultiArray,
                                                 '~/debug', 1)
        else:
            self.dbg_pub = None

        # State
        self.x: Optional[np.ndarray] = None
        self.last_x: Optional[np.ndarray] = None
        self.last_u = np.zeros(2, dtype=np.float32)
        self.received_odom = False

        # Control timer
        dt = float(self.get_parameter('control_dt').value)
        self.timer = self.create_timer(dt, self._control_step)
        self.get_logger().info(
            f"adnode_controller ready: dt={dt}s, horizon={mcfg.horizon}, "
            f"N={mcfg.num_samples}, M={cfg.history_len}.")

    # I/O
    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        theta = _euler_yaw_from_quat(q.x, q.y, q.z, q.w)
        self.x = np.array([p.x, p.y, theta, v.x, v.y, w.z], dtype=np.float32)
        self.received_odom = True

    @staticmethod
    def _load_reference_csv(path: str) -> Optional[np.ndarray]:
        if not path or not os.path.isfile(path):
            return None
        rows = []
        try:
            with open(path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows.append([float(r['x']), float(r['y']), float(r['yaw'])])
        except Exception:
            return None
        return np.asarray(rows, dtype=np.float32) if rows else None

    # Control loop
    def _control_step(self) -> None:
        if not self.received_odom or self.x is None or self.ref_path is None:
            return

        # 1. Push (last_x, last_u) into history buffer to update the rolling window.
        if self.last_x is not None:
            self.history.push(self.last_x, self.last_u)
            # Also push the transition into the replay buffer for online learning.
            self.replay.push(self.last_x, self.last_u, self.x)

        # 2. Update the cached latent z_tilde via the adaptive module.
        if self.history.is_full():
            hist = self.history.as_tensor(self.dyn.device)
            self.dyn.update_latent_from_history(hist)

        # 3. Build the local reference window.
        ref_window = self._reference_window()

        # 4. Run MPPI to get u_k^*.
        u_star = self.mppi(self.x, ref_window)
        u_star = np.clip(u_star,
                         [self.mppi.cfg.v_min, self.mppi.cfg.w_min],
                         [self.mppi.cfg.v_max, self.mppi.cfg.w_max]).astype(np.float32)

        # 5. Publish /cmd_vel  (linear.x = forward velocity, angular.z = turn rate).
        cmd = Twist()
        cmd.linear.x = float(u_star[0])
        cmd.angular.z = float(u_star[1])
        self.cmd_pub.publish(cmd)

        # 6. Bookkeeping for the next iteration.
        self.last_x = self.x.copy()
        self.last_u = u_star

        # 7. Optional debug telemetry.
        if self.dbg_pub is not None:
            dbg = Float32MultiArray()
            dbg.data = [float(u_star[0]), float(u_star[1])] \
                + self.dyn.latent.detach().cpu().numpy().astype(float).tolist() \
                + [float(self.online.last_loss) if (self.online and self.online.last_loss is not None) else 0.0,
                   float(self.online.update_count) if self.online else 0.0]
            self.dbg_pub.publish(dbg)

    def _reference_window(self) -> np.ndarray:
        """Pick the look-ahead window of waypoints starting from the nearest one."""
        H = int(self.get_parameter('lookahead').value)
        ds = np.linalg.norm(self.ref_path[:, 0:2] - self.x[0:2], axis=1)
        nearest = int(np.argmin(ds))
        idx = (nearest + np.arange(H)) % len(self.ref_path)
        return self.ref_path[idx]

    # Shutdown
    def destroy_node(self):
        try:
            if self.online is not None:
                self.online.stop()
            stop = Twist()
            self.cmd_pub.publish(stop)
        finally:
            super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ADNodeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
