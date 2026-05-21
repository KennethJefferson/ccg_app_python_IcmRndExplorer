# Design Document: ICM-RND Sparse Reward Explorer

## 1. Objective
Design a comparative study of curiosity-driven exploration algorithms (ICM and RND) against a vanilla DQN baseline in a sparse-reward environment (Mountain Car). The system will be containerized, CLI-driven, and verified through rigorous testing.

## 2. Background & Motivation
In sparse-reward environments, traditional $\epsilon$-greedy exploration often fails because the agent rarely encounters the reward signal. Intrinsic motivation methods like **Intrinsic Curiosity Module (ICM)** and **Random Network Distillation (RND)** provide additional rewards based on state novelty, guiding the agent to explore effectively even without external feedback.

- **ICM** focuses on prediction error in a learned feature space.
- **RND** focuses on prediction error of a fixed random target network.

## 3. Architecture & Proposed Solution

### 3.1 Environment: Sparse Mountain Car
- **Base**: `gymnasium.make("MountainCar-v0")`
- **Wrapper**: `SparseRewardWrapper`
  - Overwrites the environment's reward.
  - Returns `0` for every step.
  - Returns `+1` only if `position >= 0.5` (goal reached).
  - This removes the default `-1` per step penalty, making the environment truly sparse.

### 3.2 Vanilla DQN Baseline
- **Observation**: 2-dim (position, velocity).
- **Actions**: 3 (left, idle, right).
- **Q-Network**: MLP with layers `[2, 128, 128, 3]` and ReLU activations.
- **Target Network**: Identical architecture, synchronized every 100 steps.
- **Hyperparameters**:
  - $\epsilon$-greedy: 1.0 $\to$ 0.05 over 100,000 steps.
  - Replay Buffer: 50,000 transitions.
  - Batch Size: 64.
  - $\gamma$: 0.99.
  - Learning Rate: 5e-4.
  - Optimizer: Adam.

### 3.3 DQN + ICM (Intrinsic Curiosity Module)
The ICM consists of three components:
1. **Feature Encoder ($\phi$):** Maps state $s$ to a 32-dim feature vector.
2. **Inverse Model ($f_{inv}$):** Predicts action $\hat{a}_t$ from $(\phi(s_t), \phi(s_{t+1}))$. Trained with `CrossEntropyLoss`.
3. **Forward Model ($f_{fwd}$):** Predicts $\hat{\phi}(s_{t+1})$ from $(\phi(s_t), a_t)$. Trained with `MSELoss`.

- **Intrinsic Reward:** $r^i_t = ||\hat{\phi}(s_{t+1}) - \phi(s_{t+1})||^2$.
- **Total Reward:** $r_{extrinsic} + \lambda \cdot r^i_t$ with $\lambda = 0.1$.
- **Combined Loss:** $L_{dqn} + L_{inverse} + \beta \cdot L_{forward}$ with $\beta = 0.2$.
- **Trick:** Detach $\phi(s_{t+1})$ when calculating $L_{forward}$ to prevent the encoder from collapsing to a trivial representation.

### 3.4 DQN + RND (Random Network Distillation)
1. **Target Network ($T$):** Randomly initialized MLP, frozen (no gradients).
2. **Predictor Network ($P$):** Same architecture, trained to minimize `MSE(P(s), T(s))`.
3. **Observation Normalization:** Observations are normalized by running mean/std before being fed to $T$ and $P$. Outliers clipped at $\pm 5$.

- **Intrinsic Reward:** $r^i_t = MSE(P(s_{t+1}), T(s_{t+1}))$.
- **Total Reward:** $r_{extrinsic} + coefficient\_int \cdot r^i_t$ with $coefficient\_int = 1.0$ and $\gamma_{int}=0.99$.

### 3.5 Training & CLI
- **Episodes:** 500 per method.
- **Seeds:** 42 (numpy, torch, gym).
- **CLI Interface:** `python -m explorer run --method [vanilla|icm|rnd|all]`.
- **Output:**
  - `metrics-{method}.json`: Per-episode `{episode_id, total_reward, intrinsic_reward, length, epsilon}`.
  - `summary.json`: Mean reward over the last 50 episodes for each method.
  - `comparison.png`: Matplotlib plot with 50-episode moving average, log-y scale.

## 4. Implementation Plan

### Phase 1: Environment & Baseline
1. Implement `SparseRewardWrapper`.
2. Implement `DQNAgent` with standard replay buffer and target network sync.
3. Add `vanilla` mode to the training loop.

### Phase 2: Intrinsic Motivation Modules
1. Implement `ICMModule` (encoder, inverse, forward models).
2. Implement `RNDModule` (predictor, target models + normalization).
3. Integrate modules into the training loop, ensuring intrinsic rewards are calculated and added to the extrinsic signal.

### Phase 3: CLI & Reporting
1. Build the `explorer` CLI using `argparse` or `click`.
2. Implement metric logging and JSON serialization.
3. Implement the `plotter` module for `comparison.png`.

### Phase 4: Containerization & Automation
1. Create `Dockerfile` (Python 3.12-slim, CPU torch).
2. Create `docker-compose.yml` and `.prod.yml`.
3. Implement `.bat` files (`dev.bat`, `prod.bat`, `clean.bat`, `teardown.bat`).

## 5. Verification & Testing

### 5.1 Determinism
- Verify that fixed seeds produce identical results for the first 10 episodes.

### 5.2 ICM/RND Integrity
- `test_icm_losses`: Assert forward and inverse losses are bounded and not NaN over 100 steps.
- `test_rnd_convergence`: Assert predictor MSE decreases when comparing the first 10 batches vs last 10 batches.

### 5.3 Performance Benchmarking
- `test_baseline_comparison`: Assert that ICM and RND outperform the vanilla baseline on mean reward over the last 50 episodes.
- Target: Vanilla reward near 0, ICM/RND reward > 0.5.

## 6. Citations (Vault)
- [[concepts\ICM rewards visiting states the forward predictor cannot reconstruct]]
- [[concepts\RND uses a frozen random net as a fixed novelty target for the predictor net]]
- [[troubleshooting\Agent gets only minus one reward forever — sparse rewards prevent learning under epsilon-greedy]]
- [[patterns\Filter-inverse-forward triplet for curiosity-driven exploration]]
- [[patterns\Predictor and frozen target networks for randomized distillation]]
- [[tricks\Detach filter outputs when training only the forward net branch]]
- [[best-practices\Always normalize observations before feeding the predictor and target nets in RND]]
- [[best-practices\Always wrap target-network forward passes in torch.no_grad]]
- [[tools\torch.nn.CrossEntropyLoss]]
- [[tools\torch.nn.MSELoss]]
