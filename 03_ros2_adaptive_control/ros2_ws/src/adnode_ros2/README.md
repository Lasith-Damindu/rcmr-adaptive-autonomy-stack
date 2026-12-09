# adnode_ros2

ROS 2 (rclpy) implementation of **AD-NODE: Adaptive Dynamics Learning with
Neural ODEs for Mobile Robots Control** (Tsao et al., arXiv:2510.05443),
specialised for a 2-D differential-drive RCMR platform.

## What this package does

It replaces the RCMR platform's existing sampling-MPC with a **Neural-ODE-based
adaptive dynamics model + MPPI**:

```
/odom -> [ HistoryBuffer (M-step) ] -> [ AdaptiveModule h (1D CNN) ] -> z_tilde_k
                                                                          |
                                                                          v
                                                  [ StateNet f_theta (NODE RHS) ]
                                                                          ^
                                          [ MPPI: N rollouts, H horizon ] |
                                                  weighted-avg --> u_k* --|
                                                          |
                                                          v
                                                       /cmd_vel
```

Online, every transition `(x_k, u_k, x_{k+1})` is appended to an experience
replay buffer; a background thread periodically updates the StateNet weights to
adapt to environment drift (paper Sec. 4.2).

State / control conventions follow the paper Sec. 5.3 for the 2-D differential-wheel
robot:

```
x = [x, y, theta, x_dot, y_dot, omega]^T  (state_dim = 6)
u = [u_forward, u_turn]^T                 (ctrl_dim  = 2)
```

The MPPI control output is published as a `geometry_msgs/Twist`:
`linear.x = u_forward`, `angular.z = u_turn` -- identical to your existing
`drive_bot` / `simple_mpc` topic contract, so this node is a drop-in replacement.

## Build

```bash
cd ~/rcmr/ros2_ws
colcon build --packages-select adnode_ros2
source install/setup.bash
```

PyTorch must be installed in the same Python env that ROS 2 uses
(`pip install torch numpy`).

## Quickstart (sanity test, random weights)

```bash
ros2 launch adnode_ros2 adnode.launch.py \
    reference_csv:=$HOME/rcmr/catkin_ws/src/rcmr_path_recorder/scripts/raceline.csv
```

The node will warn that no checkpoint was provided and run with random
weights -- useful only to confirm the topic plumbing works.  Do **not** drive
the real robot in this state.

## Faithful pipeline (Phase 1 + Phase 2 + online)

1. **Collect data** under multiple environments
   ```bash
   ros2 run adnode_ros2 data_collector --out data.npz --env_dim 3
   # drive the bot under different surfaces / loadings; episode IDs
   # are bumped automatically when the topic stream gaps.
   ```
   Replace the `env` column in `data.npz` with your privileged factors
   (e.g. the friction triple `mu_sliding, mu_turning, mu_rolling`) before
   training.

2. **Phase 1** -- end-to-end with privileged `e_k` (NODE + Forward Euler):
   ```bash
   ros2 run adnode_ros2 train_phase1 -- \
       --data data.npz --out checkpoints/phase1.pt \
       --epochs 200 --lr 3e-4 --chunk_max 10
   ```

3. **Phase 2** -- freeze g & f, regress 1-D CNN h on histories
   (Eq. 3: `L = L2(z_k, z_tilde_k)`):
   ```bash
   ros2 run adnode_ros2 train_phase2 -- \
       --data data.npz --phase1 checkpoints/phase1.pt \
       --out checkpoints/phase2.pt --epochs 100
   ```

4. **Run the controller** with the trained weights (online learner enabled):
   ```bash
   ros2 launch adnode_ros2 adnode.launch.py \
       reference_csv:=/path/to/raceline.csv \
       checkpoint_path:=$PWD/checkpoints/phase2.pt
   ```

## Tunable params

All knobs are exposed as ROS parameters in `config/adnode_params.yaml`:
prediction horizon `H`, sample count `N`, MPPI temperature `lambda`,
sampling stds `sigma_v` / `sigma_w`, control box, cost weights, history
length `M`, latent dim, online learning rate, etc.

## What follows the paper exactly

* Equation 1 (NODE state evolution), Equation 2 (MPC formulation),
  Equation 3 (Phase-2 alignment loss).
* Two-phase training: **Phase 1** end-to-end with `e_k -> z_k`, **Phase 2**
  freezes state net and trains `h` on history (Eq. 3).
* MPPI weighting: `w^(i) = exp(-J^(i)/lambda) / Sigma_j exp(-J^(j)/lambda)`,
  optimal `u_k* = Sigma_i w^(i) u_k^(i)`.
* Forward Euler integration (paper Sec. 5.1).
* Adaptive module is a 1-D CNN (paper Sec. 4.3).
* Replay buffer for online dynamics fine-tuning + optional `eps`-greedy
  exploration (paper Sec. 4.2).
* Curriculum learning over rollout horizon (paper Sec. 4.3).

## What had to be filled in

The HTML version of the paper we could fetch did **not** include the appendix
hyperparameter tables (A.4.2, A.6.1, A.6.2, A.6.3).  The defaults below are
engineering choices; tune them on your hardware.

* Latent `z` dim `= 8`.
* StateNet MLP `[128, 128, 128]`, SiLU activations.
* Encoder MLP `[64, 64]`.
* Adaptive 1-D CNN: 3 layers x 32 channels, kernel 3.
* `M = 20`, `H = 15`, `N = 256`, `lambda = 1.0`, `dt = 0.1 s`, `n_substeps = 4`.
* Online learner updates **only the StateNet** (paper says "update the
  parameters in the dynamics model" without specifying which subset).

## Files

```
adnode_ros2/
  package.xml          ament_python manifest
  setup.py             entry points: adnode_node, train_phase1, train_phase2, data_collector
  config/adnode_params.yaml
  launch/adnode.launch.py
  adnode_ros2/
    models.py          EnvEncoder, AdaptiveModule (1D CNN), StateNet
    dynamics.py        Forward-Euler NODE wrapper, batched rollout
    mppi.py            MPPI controller (sample, propagate, weight, average)
    buffers.py         HistoryBuffer (M-window) + ReplayBuffer
    online_learner.py  Background thread that fine-tunes StateNet from replay
    adnode_node.py     The runtime ROS 2 node
    train_phase1.py    Offline Phase-1 trainer
    train_phase2.py    Offline Phase-2 trainer
    data_collector.py  Optional .npz recorder from /odom + /cmd_vel
  test/test_models.py  pytest smoke tests (no ROS required)
```

## Citation

```
@misc{adnode2025,
  title  = {AD-NODE: Adaptive Dynamics Learning with Neural ODEs for Mobile Robots Control},
  author = {Tsao et al.},
  year   = {2025},
  eprint = {2510.05443},
  archivePrefix = {arXiv},
}
```
