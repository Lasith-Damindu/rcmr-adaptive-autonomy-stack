"""AD-NODE: Adaptive Dynamics Learning with Neural ODEs for Mobile Robots Control.

ROS 2 package implementing the algorithm of Tsao et al., "AD-NODE", arXiv:2510.05443,
specialised for a 2-D differential-drive robot (RCMR platform).

Modules
-------
models           - Encoder g(e), AdaptiveModule h(history), StateNet f_theta(x,u,z).
dynamics         - AD-NODE wrapper: composes g/h/f_theta with Forward-Euler NODE integration.
mppi             - Sampling-based MPPI controller that rolls out using AD-NODE.
buffers          - Sliding history window + experience-replay buffer for online learning.
online_learner   - Background thread that updates dynamics on the fly.
adnode_node      - The rclpy node: /odom -> AD-NODE+MPPI -> /cmd_vel.
train_phase1     - Offline Phase 1 trainer (encoder + state net, with privileged e_k).
train_phase2     - Offline Phase 2 trainer (adaptive module h, state net frozen).
data_collector   - Optional helper to record (x_k, u_k, x_{k+1}, e_k) tuples for training.
"""

__version__ = '0.1.0'
__paper__ = 'arXiv:2510.05443 - AD-NODE: Adaptive Dynamics Learning with Neural ODEs ' \
            'for Mobile Robots Control'
